import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler

from verify import (bootstrap_ci, build_example, cosine, log, resolve_dir, score_generation, verdict,
                    weight_check)


def load_arrays(directory: Path) -> dict:
    arrays = {}
    for file in sorted(directory.glob("*.safetensors")):
        arrays.update(mx.load(str(file)))
    return arrays


def quant_check(base_dir: Path, merged_dir: Path, q4_dir: Path) -> dict:
    import torch

    log("quant check: dequantizing saved MLX 4-bit weights vs merged and base")
    q4 = load_arrays(q4_dir)
    base = load_arrays(base_dir)
    merged = load_arrays(merged_dir)
    q_cfg = json.loads((q4_dir / "config.json").read_text())["quantization"]
    group, bits = q_cfg["group_size"], q_cfg["bits"]
    rows, unquantized, unchanged = [], [], []
    for key, packed in q4.items():
        if not key.endswith(".weight"):
            continue
        prefix = key[: -len(".weight")]
        if f"{prefix}.scales" not in q4:
            if packed.ndim == 2 and "norm" not in key:
                unquantized.append(key)
            continue
        if key not in merged or key not in base:
            continue
        deq = mx.dequantize(packed, q4[f"{prefix}.scales"], q4.get(f"{prefix}.biases"), group, bits)
        w_m = merged[key].astype(mx.float32)
        w_b = base[key].astype(merged[key].dtype).astype(mx.float32)
        qb, sb, bb = mx.quantize(base[key].astype(merged[key].dtype), group, bits)
        deq_b = mx.dequantize(qb, sb, bb, group, bits).astype(mx.float32)
        deq = deq.astype(mx.float32)
        t = {n: torch.from_numpy(__import__("numpy").array(v)) for n, v in
             (("deq", deq), ("w_m", w_m), ("w_b", w_b), ("deq_b", deq_b))}
        signal = t["w_m"] - t["w_b"]
        wn = t["w_m"].norm()
        if float(signal.abs().max()) == 0.0:
            unchanged.append(key)
            continue
        rows.append({
            "tensor": key,
            "quant_noise_rel": float((t["deq"] - t["w_m"]).norm() / wn),
            "signal_rel": float(signal.norm() / wn),
            "dist_to_merged_rel": float((t["deq"] - t["w_m"]).norm() / wn),
            "dist_to_base_rel": float((t["deq"] - t["w_b"]).norm() / wn),
            "signal_survival_cos": cosine(t["deq"] - t["deq_b"], signal),
            "signal_survival_norm_ratio": float((t["deq"] - t["deq_b"]).norm() / signal.norm())
            if signal.norm() > 0 else 0.0,
            "frac_codes_changed_vs_quantized_base": float(mx.mean((packed != qb).astype(mx.float32)).item()),
        })
    summary = {
        "quantizer": f"mlx affine int{bits}, group {group}",
        "linear4bit_tensors": len(rows),
        "unquantized_2d_weights": unquantized,
        "quantized_but_untouched_by_lora": unchanged,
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
            r["signal_rel"] / r["quant_noise_rel"] for r in rows if r["quant_noise_rel"] > 0)
    return {"summary": summary, "per_tensor_sample": rows[:: max(1, len(rows) // 14)]}


def log_softmax(logits: mx.array) -> mx.array:
    return logits - mx.logsumexp(logits, axis=-1, keepdims=True)


def nll_and_kl(models: dict, tok, rows: list) -> dict:
    log(f"teacher-forced NLL + KL on {len(rows)} held-out examples")
    names = list(models)
    nll = {n: [] for n in names}
    kl_pairs = [("merged", "base"), ("q4", "merged"), ("base_q4", "base"), ("q4", "base_q4")]
    kl = {f"{a}||{b}": [] for a, b in kl_pairs}
    nonfinite = {n: 0 for n in names}
    for row in rows:
        ids, p_len = build_example(tok, row)
        x = mx.array([ids])
        target = mx.array(ids[p_len:])
        logp = {}
        for name in names:
            logits = models[name](x)[0, p_len - 1: -1].astype(mx.float32)
            nonfinite[name] += int(mx.sum(~mx.isfinite(logits)).item())
            logp[name] = log_softmax(logits)
            picked = mx.take_along_axis(logp[name], target[:, None], axis=1)
            nll[name].append(float(-mx.mean(picked).item()))
        for a, b in kl_pairs:
            kl[f"{a}||{b}"].append(float(mx.mean(mx.sum(mx.exp(logp[a]) * (logp[a] - logp[b]), axis=-1)).item()))
        mx.clear_cache()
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


def generation_eval(models: dict, tok, rows: list, max_new_tokens: int) -> dict:
    log(f"greedy generation on {len(rows)} held-out prompts, max_new_tokens={max_new_tokens}")
    sampler = make_sampler(temp=0.0)
    results, samples = {}, {}
    for name, model in models.items():
        start, recs, new_tokens = time.time(), [], 0
        for r in rows:
            prompt = tok.apply_chat_template(
                [{"role": "system", "content": r["system"]}, {"role": "user", "content": r["question"]}],
                tokenize=False, add_generation_prompt=True)
            text, finish, n_tok = "", None, 0
            for resp in stream_generate(model, tok, prompt, max_tokens=max_new_tokens, sampler=sampler):
                text += resp.text
                finish, n_tok = resp.finish_reason, resp.generation_tokens
            new_tokens += n_tok
            recs.append({**score_generation(text, r["final"]), "stopped": finish == "stop", "len": n_tok,
                         "text": text})
        elapsed = time.time() - start
        n = len(recs)
        results[name] = {
            "format_rate": sum(x["has_format"] for x in recs) / n,
            "acc_strict": sum(x["correct_strict"] for x in recs) / n,
            "acc_lastnum": sum(x["correct_lastnum"] for x in recs) / n,
            "stop_rate": sum(x["stopped"] for x in recs) / n,
            "mean_len": sum(x["len"] for x in recs) / n,
            "gen_tok_per_s": new_tokens / elapsed,
            "seconds": elapsed,
            "_correct": [x["correct_strict"] for x in recs],
            "_correct_lastnum": [x["correct_lastnum"] for x in recs],
        }
        samples[name] = [x["text"] for x in recs[:3]]
        log(f"  {name}: {json.dumps({k: v for k, v in results[name].items() if not k.startswith('_')})}")
    for a, b in (("merged", "base"), ("q4", "base_q4"), ("q4", "merged")):
        for metric, key in (("strict", "_correct"), ("lastnum", "_correct_lastnum")):
            ca, cb = results[a][key], results[b][key]
            results[f"discordant_{metric}_{a}_vs_{b}"] = {
                "only_first_correct": sum(x and not y for x, y in zip(ca, cb)),
                "only_second_correct": sum(y and not x for x, y in zip(ca, cb)),
            }
    per_row = {name: {"strict": results[name].pop("_correct"), "lastnum": results[name].pop("_correct_lastnum")}
               for name in models}
    return {"metrics": results, "samples": samples, "per_row": per_row}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--base-q4", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--merged", required=True)
    parser.add_argument("--q4", required=True)
    parser.add_argument("--eval", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--n-nll", type=int, default=200)
    parser.add_argument("--n-gen", type=int, default=50)
    parser.add_argument("--max-new-tokens", type=int, default=400)
    args = parser.parse_args()

    rows = [json.loads(line) for line in Path(args.eval).read_text().splitlines() if line.strip()]
    base_dir = resolve_dir(args.base)
    report = {"args": vars(args), "errors": {}, "runtime": "mlx " + mx.__version__}

    def section(name, fn):
        try:
            report[name] = fn()
            shown = report[name].get("summary", report[name]) if isinstance(report[name], dict) else report[name]
            log(f"{name}: " + json.dumps(shown)[:4000])
        except Exception as exc:
            report["errors"][name] = f"{type(exc).__name__}: {exc}"
            log(f"SECTION FAILED {name}: {report['errors'][name]}")
        Path(args.out).write_text(json.dumps(report, indent=2, default=str))

    section("weights", lambda: weight_check(base_dir, Path(args.adapter), Path(args.merged)))
    section("quant", lambda: quant_check(base_dir, Path(args.merged), Path(args.q4)))
    models, tok = {}, None
    for name, path in (("base", str(base_dir)), ("merged", args.merged), ("q4", args.q4),
                       ("base_q4", args.base_q4)):
        models[name], loaded_tok = load(path)
        tok = tok or loaded_tok
    log(f"mlx active memory after loading 4 models: {mx.get_active_memory() / 1e9:.2f} GB")
    hf_tok = tok._tokenizer if hasattr(tok, "_tokenizer") else tok
    section("behavior", lambda: nll_and_kl(models, hf_tok, rows[: args.n_nll]))
    section("generation", lambda: generation_eval(models, tok, rows[: args.n_gen], args.max_new_tokens))
    report["peak_mlx_memory_gb"] = mx.get_peak_memory() / 1e9
    section("verdict", lambda: verdict(report))
    log("VERDICT " + json.dumps(report.get("verdict"), indent=2) + " errors=" + json.dumps(report["errors"]))
    return 1 if report["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
