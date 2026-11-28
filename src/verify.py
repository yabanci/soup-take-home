import argparse
import json
import math
import re
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from safetensors import safe_open

ANSWER_RE = re.compile(r"####\s*\$?\s*(-?[\d,]*\.?\d+)")
NUMBER_RE = re.compile(r"-?[\d,]*\.?\d+")
MIN_NLL_GAIN_NATS = 0.02


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] {msg}", flush=True)


def resolve_dir(name_or_path: str) -> Path:
    path = Path(name_or_path)
    if path.is_dir():
        return path
    return Path(snapshot_download(name_or_path, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"]))


class TensorStore:
    def __init__(self, directory: Path):
        self.files = sorted(directory.glob("*.safetensors"))
        if not self.files:
            raise FileNotFoundError(f"no safetensors in {directory}")
        self.index = {}
        for file in self.files:
            with safe_open(str(file), framework="pt") as handle:
                for key in handle.keys():
                    self.index[key] = file

    def keys(self):
        return self.index.keys()

    def get(self, key: str) -> torch.Tensor:
        with safe_open(str(self.index[key]), framework="pt") as handle:
            return handle.get_tensor(key)


def lora_scale(cfg: dict, module: str) -> float:
    rank = cfg.get("rank_pattern", {}).get(module.split(".")[-1], cfg["r"])
    alpha = cfg.get("alpha_pattern", {}).get(module.split(".")[-1], cfg["lora_alpha"])
    if cfg.get("use_rslora"):
        return alpha / math.sqrt(rank)
    return alpha / rank


def adapter_deltas(adapter_dir: Path) -> tuple[dict, dict]:
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    store = TensorStore(adapter_dir)
    pairs = {}
    for key in store.keys():
        match = re.match(r"base_model\.model\.(.+)\.lora_([AB])(?:\.default)?\.weight$", key)
        if match:
            pairs.setdefault(match.group(1), {})[match.group(2)] = key
    deltas = {}
    for module, ab in pairs.items():
        a = store.get(ab["A"]).float()
        b = store.get(ab["B"]).float()
        deltas[f"{module}.weight"] = (b @ a) * lora_scale(cfg, module)
    return deltas, cfg


def cosine(x: torch.Tensor, y: torch.Tensor) -> float:
    denom = x.norm() * y.norm()
    return float((x.flatten() @ y.flatten()) / denom) if denom > 0 else 0.0


def weight_check(base_dir: Path, adapter_dir: Path, merged_dir: Path) -> dict:
    log("weight check: streaming base / adapter / merged tensors")
    deltas, cfg = adapter_deltas(adapter_dir)
    base = TensorStore(base_dir)
    merged = TensorStore(merged_dir)
    rows, nontarget_changed, missing, cast_changed = [], [], [], 0
    for key in sorted(merged.keys()):
        if key not in base.index:
            missing.append(key)
            continue
        w_m = merged.get(key)
        w_b = base.get(key)
        w_b_cast = w_b.to(w_m.dtype)
        cast_changed += int((w_b_cast.float() != w_b.float()).sum())
        if key not in deltas:
            if not torch.equal(w_b_cast, w_m):
                nontarget_changed.append(key)
            continue
        expected = deltas[key]
        actual = w_m.float() - w_b_cast.float()
        rows.append({
            "tensor": key,
            "rel_delta": float(actual.norm() / w_b.float().norm()),
            "expected_rel_delta": float(expected.norm() / w_b.float().norm()),
            "retention": float(actual.norm() / expected.norm()) if expected.norm() > 0 else 0.0,
            "cos_actual_expected": cosine(actual, expected),
            "frac_update_lost": float(((actual == 0) & (expected != 0)).float().mean()),
        })
    zero_b = sum(1 for d in deltas.values() if float(d.abs().max()) == 0.0)
    summary = {
        "lora_r": cfg["r"],
        "lora_alpha": cfg["lora_alpha"],
        "target_modules": cfg.get("target_modules"),
        "adapter_modules": len(deltas),
        "adapter_modules_all_zero": zero_b,
        "merged_target_tensors_found": len(rows),
        "nontarget_tensors_changed": nontarget_changed[:20],
        "nontarget_tensors_changed_count": len(nontarget_changed),
        "tensors_missing_in_base": missing[:20],
        "elements_changed_by_dtype_cast": cast_changed,
        "merged_dtype": str(merged.get(next(iter(merged.keys()))).dtype),
        "base_dtype": str(base.get(next(iter(base.keys()))).dtype),
    }
    for metric in ("rel_delta", "expected_rel_delta", "retention", "cos_actual_expected", "frac_update_lost"):
        values = [r[metric] for r in rows]
        if values:
            summary[f"median_{metric}"] = statistics.median(values)
            summary[f"min_{metric}"] = min(values)
            summary[f"max_{metric}"] = max(values)
    return {"summary": summary, "per_tensor_sample": rows[:: max(1, len(rows) // 14)]}


def quant_check(base_dir: Path, merged_dir: Path, q4_model) -> dict:
    import bitsandbytes as bnb
    import bitsandbytes.functional as bnbf

    log("quant check: dequantizing saved 4-bit weights vs merged and base")
    base = TensorStore(base_dir)
    merged = TensorStore(merged_dir)
    rows, unquantized = [], []
    for name, module in q4_model.named_modules():
        if isinstance(module, torch.nn.Linear) and not isinstance(module, bnb.nn.Linear4bit):
            unquantized.append(name)
        if not isinstance(module, bnb.nn.Linear4bit):
            continue
        key = f"{name}.weight"
        if key not in merged.index or key not in base.index:
            continue
        qs = module.weight.quant_state
        deq = bnbf.dequantize_4bit(module.weight.data, qs).float()
        w_m = merged.get(key).to(deq.device).float()
        w_b = base.get(key).to(deq.device).float()
        q_b, qs_b = bnbf.quantize_4bit(
            w_b.to(torch.float16), blocksize=qs.blocksize, quant_type=qs.quant_type,
            compress_statistics=qs.nested,
        )
        deq_b = bnbf.dequantize_4bit(q_b, qs_b).float()
        signal = w_m - w_b
        rows.append({
            "tensor": key,
            "quant_noise_rel": float((deq - w_m).norm() / w_m.norm()),
            "signal_rel": float(signal.norm() / w_m.norm()),
            "dist_to_merged_rel": float((deq - w_m).norm() / w_m.norm()),
            "dist_to_base_rel": float((deq - w_b).norm() / w_m.norm()),
            "signal_survival_cos": cosine(deq - deq_b, signal),
            "signal_survival_norm_ratio": float((deq - deq_b).norm() / signal.norm()) if signal.norm() > 0 else 0.0,
            "frac_codes_changed_vs_quantized_base": float((module.weight.data != q_b).float().mean()),
        })
    summary = {
        "linear4bit_tensors": len(rows),
        "unquantized_linear_modules": unquantized,
        "closer_to_merged_than_base": sum(r["dist_to_merged_rel"] < r["dist_to_base_rel"] for r in rows),
    }
    for metric in ("quant_noise_rel", "signal_rel", "signal_survival_cos", "signal_survival_norm_ratio",
                   "frac_codes_changed_vs_quantized_base"):
        values = [r[metric] for r in rows]
        if values:
            summary[f"median_{metric}"] = statistics.median(values)
            summary[f"min_{metric}"] = min(values)
    if rows:
        summary["median_signal_to_quant_noise"] = statistics.median(
            r["signal_rel"] / r["quant_noise_rel"] for r in rows if r["quant_noise_rel"] > 0
        )
    return {"summary": summary, "per_tensor_sample": rows[:: max(1, len(rows) // 14)]}


def load_models(base: str, merged: str, q4: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    q4_cfg = json.loads((Path(q4) / "config.json").read_text()).get("quantization_config", {})
    compute = getattr(torch, q4_cfg.get("bnb_4bit_compute_dtype", "float16"))
    base_q4_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=q4_cfg.get("bnb_4bit_quant_type", "nf4"),
        bnb_4bit_use_double_quant=q4_cfg.get("bnb_4bit_use_double_quant", True),
        bnb_4bit_compute_dtype=compute,
    )
    log(f"loading 4 models; q4 quantization_config={q4_cfg}")
    models = {
        "base": AutoModelForCausalLM.from_pretrained(base, dtype=torch.float16, device_map="cuda"),
        "merged": AutoModelForCausalLM.from_pretrained(merged, dtype=torch.float16, device_map="cuda"),
        "q4": AutoModelForCausalLM.from_pretrained(q4, device_map="cuda"),
        "base_q4": AutoModelForCausalLM.from_pretrained(base, quantization_config=base_q4_cfg, device_map="cuda"),
    }
    for model in models.values():
        model.eval()
    tokenizers = {
        "base": AutoTokenizer.from_pretrained(base),
        "merged": AutoTokenizer.from_pretrained(merged),
        "q4": AutoTokenizer.from_pretrained(q4),
    }
    log(f"cuda allocated after load: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
    return models, tokenizers


def tokenizer_check(tokenizers: dict) -> dict:
    ref = tokenizers["base"]
    out = {}
    for name, tok in tokenizers.items():
        out[name] = {
            "vocab": len(tok),
            "eos": tok.eos_token,
            "pad": tok.pad_token,
            "chat_template_same_as_base": tok.chat_template == ref.chat_template,
            "encodes_same_as_base": tok("Natalia sold 48/2 = 24 clips. #### 72")["input_ids"]
            == ref("Natalia sold 48/2 = 24 clips. #### 72")["input_ids"],
        }
    return out


def build_example(tok, row: dict) -> tuple[list, int]:
    msgs = [{"role": "system", "content": row["system"]}, {"role": "user", "content": row["question"]}]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(msgs + [{"role": "assistant", "content": row["answer"]}], tokenize=False)
    if not full.startswith(prompt):
        raise ValueError("chat template: prompt is not a prefix of the full conversation")
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    f_ids = tok(full, add_special_tokens=False)["input_ids"]
    if f_ids[: len(p_ids)] != p_ids:
        raise ValueError("tokenization of prompt is not a prefix of the full conversation")
    return f_ids, len(p_ids)


def bootstrap_ci(diffs: list, iters: int = 2000, seed: int = 0) -> list:
    gen = torch.Generator().manual_seed(seed)
    t = torch.tensor(diffs)
    idx = torch.randint(0, len(t), (iters, len(t)), generator=gen)
    means = t[idx].mean(dim=1).sort().values
    return [float(means[int(0.025 * iters)]), float(means[int(0.975 * iters)])]


@torch.no_grad()
def nll_and_kl(models: dict, tok, rows: list) -> dict:
    log(f"teacher-forced NLL + KL on {len(rows)} held-out examples")
    names = list(models)
    nll = {n: [] for n in names}
    kl_pairs = [("merged", "base"), ("q4", "merged"), ("base_q4", "base"), ("q4", "base_q4")]
    kl = {f"{a}||{b}": [] for a, b in kl_pairs}
    nonfinite = {n: 0 for n in names}
    for row in rows:
        ids, p_len = build_example(tok, row)
        x = torch.tensor([ids], device="cuda")
        target = x[0, p_len:]
        logp = {}
        for name in names:
            logits = models[name](x).logits[0, p_len - 1 : -1].float()
            nonfinite[name] += int((~torch.isfinite(logits)).sum())
            logp[name] = F.log_softmax(logits, dim=-1)
            nll[name].append(float(-logp[name].gather(1, target[:, None]).mean()))
        for a, b in kl_pairs:
            kl[f"{a}||{b}"].append(float((logp[a].exp() * (logp[a] - logp[b])).sum(-1).mean()))
    diffs = {
        "merged-base": [m - b for m, b in zip(nll["merged"], nll["base"])],
        "q4-base_q4": [m - b for m, b in zip(nll["q4"], nll["base_q4"])],
        "q4-merged": [m - b for m, b in zip(nll["q4"], nll["merged"])],
        "base_q4-base": [m - b for m, b in zip(nll["base_q4"], nll["base"])],
    }
    return {
        "n": len(rows),
        "mean_nll": {n: statistics.mean(v) for n, v in nll.items()},
        "paired_nll_diff": {
            k: {"mean": statistics.mean(v), "ci95": bootstrap_ci(v), "frac_improved": sum(d < 0 for d in v) / len(v)}
            for k, v in diffs.items()
        },
        "mean_kl": {k: statistics.mean(v) for k, v in kl.items()},
        "nonfinite_logits": nonfinite,
    }


def parse_number(text: str):
    try:
        return float(text.replace(",", "").rstrip("."))
    except ValueError:
        return None


def score_generation(text: str, gold: str) -> dict:
    gold_v = parse_number(gold)
    strict = ANSWER_RE.search(text)
    nums = NUMBER_RE.findall(text)
    strict_v = parse_number(strict.group(1)) if strict else None
    last_v = parse_number(nums[-1]) if nums else None
    return {
        "has_format": strict is not None,
        "correct_strict": strict_v is not None and gold_v is not None and abs(strict_v - gold_v) < 1e-6,
        "correct_lastnum": last_v is not None and gold_v is not None and abs(last_v - gold_v) < 1e-6,
    }


@torch.no_grad()
def generation_eval(models: dict, tok, rows: list, max_new_tokens: int, batch_size: int) -> dict:
    log(f"greedy generation on {len(rows)} held-out prompts, max_new_tokens={max_new_tokens}")
    tok.padding_side = "left"
    eos_ids = set(models["base"].generation_config.eos_token_id or [])
    if isinstance(models["base"].generation_config.eos_token_id, int):
        eos_ids = {models["base"].generation_config.eos_token_id}
    eos_ids.add(tok.eos_token_id)
    results, samples = {}, {}
    for name, model in models.items():
        start = time.time()
        recs, new_tokens = [], 0
        for i in range(0, len(rows), batch_size):
            chunk = rows[i : i + batch_size]
            prompts = [
                tok.apply_chat_template(
                    [{"role": "system", "content": r["system"]}, {"role": "user", "content": r["question"]}],
                    tokenize=False, add_generation_prompt=True,
                )
                for r in chunk
            ]
            enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                 temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
            for r, seq in zip(chunk, out[:, enc["input_ids"].shape[1]:]):
                ids = seq.tolist()
                stopped = any(t in eos_ids for t in ids)
                length = next((k for k, t in enumerate(ids) if t in eos_ids), len(ids))
                new_tokens += length
                text = tok.decode(ids[:length], skip_special_tokens=True)
                recs.append({**score_generation(text, r["final"]), "stopped": stopped, "len": length, "text": text})
        elapsed = time.time() - start
        n = len(recs)
        results[name] = {
            "format_rate": sum(r["has_format"] for r in recs) / n,
            "acc_strict": sum(r["correct_strict"] for r in recs) / n,
            "acc_lastnum": sum(r["correct_lastnum"] for r in recs) / n,
            "stop_rate": sum(r["stopped"] for r in recs) / n,
            "mean_len": sum(r["len"] for r in recs) / n,
            "gen_tok_per_s": new_tokens / elapsed,
            "seconds": elapsed,
        }
        results[name]["_correct"] = [r["correct_strict"] for r in recs]
        samples[name] = [r["text"] for r in recs[:3]]
        log(f"  {name}: {json.dumps({k: v for k, v in results[name].items() if not k.startswith('_')})}")
    for a, b in (("merged", "base"), ("q4", "base_q4"), ("q4", "merged")):
        ca, cb = results[a]["_correct"], results[b]["_correct"]
        results[f"discordant_{a}_vs_{b}"] = {
            "only_first_correct": sum(x and not y for x, y in zip(ca, cb)),
            "only_second_correct": sum(y and not x for x, y in zip(ca, cb)),
        }
    for name in models:
        results[name].pop("_correct")
    return {"metrics": results, "samples": samples}


def verdict(report: dict) -> dict:
    w = report["weights"]["summary"]
    q = report["quant"]["summary"]
    b = report["behavior"]["paired_nll_diff"]
    checks = {
        "adapter_nonzero": w["adapter_modules"] > 0 and w["adapter_modules_all_zero"] < w["adapter_modules"],
        "merge_contains_adapter_delta": w.get("median_cos_actual_expected", 0) > 0.9
        and w.get("median_retention", 0) > 0.8,
        "merge_touched_only_targets": w["nontarget_tensors_changed_count"] == 0,
        "merged_better_than_base_heldout": b["merged-base"]["ci95"][1] < -MIN_NLL_GAIN_NATS,
        "q4_closer_to_merged_than_base": q["closer_to_merged_than_base"] >= 0.9 * max(q["linear4bit_tensors"], 1),
        "q4_better_than_quantized_base_heldout": b["q4-base_q4"]["ci95"][1] < -MIN_NLL_GAIN_NATS,
        "q4_keeps_most_of_gain": b["merged-base"]["mean"] < 0
        and b["q4-base_q4"]["mean"] / b["merged-base"]["mean"] > 0.5,
        "quant_perturbation_smaller_than_training_shift": report["behavior"]["mean_kl"]["q4||merged"]
        < report["behavior"]["mean_kl"]["merged||base"],
    }
    merged_trained = all(checks[k] for k in ("adapter_nonzero", "merge_contains_adapter_delta",
                                             "merged_better_than_base_heldout"))
    q4_trained = merged_trained and all(checks[k] for k in ("q4_closer_to_merged_than_base",
                                                            "q4_better_than_quantized_base_heldout",
                                                            "q4_keeps_most_of_gain"))
    return {"checks": checks, "merged": "TRAINED" if merged_trained else "NOT TRAINED",
            "q4": "CARRIES TRAINING" if q4_trained else "DOES NOT CARRY TRAINING"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--merged", required=True)
    parser.add_argument("--q4", required=True)
    parser.add_argument("--eval", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--n-nll", type=int, default=200)
    parser.add_argument("--n-gen", type=int, default=100)
    parser.add_argument("--gen-batch", type=int, default=25)
    parser.add_argument("--max-new-tokens", type=int, default=400)
    args = parser.parse_args()

    rows = [json.loads(line) for line in Path(args.eval).read_text().splitlines() if line.strip()]
    base_dir = resolve_dir(args.base)
    report = {"args": vars(args), "errors": {}}

    def section(name, fn):
        try:
            report[name] = fn()
            log(f"{name}: " + json.dumps(report[name].get("summary", report[name]) if isinstance(report[name], dict) else report[name])[:4000])
        except Exception as exc:
            report["errors"][name] = f"{type(exc).__name__}: {exc}"
            log(f"SECTION FAILED {name}: {report['errors'][name]}")
        Path(args.out).write_text(json.dumps(report, indent=2, default=str))

    section("weights", lambda: weight_check(base_dir, Path(args.adapter), Path(args.merged)))
    models, tokenizers = load_models(str(base_dir), args.merged, args.q4)
    section("tokenizers", lambda: tokenizer_check(tokenizers))
    section("quant", lambda: quant_check(base_dir, Path(args.merged), models["q4"]))
    section("behavior", lambda: nll_and_kl(models, tokenizers["base"], rows[: args.n_nll]))
    section("generation", lambda: generation_eval(models, tokenizers["base"], rows[: args.n_gen],
                                                  args.max_new_tokens, args.gen_batch))
    report["peak_cuda_allocated_gb"] = torch.cuda.max_memory_allocated() / 1e9
    section("verdict", lambda: verdict(report))
    log("VERDICT " + json.dumps(report.get("verdict"), indent=2) + " errors=" + json.dumps(report["errors"]))
    return 1 if report["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
