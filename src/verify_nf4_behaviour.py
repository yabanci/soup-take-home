import argparse
import json
import statistics
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from verify import bootstrap_ci, build_example, score_generation


def nf4_config() -> BitsAndBytesConfig:
    return BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_storage=torch.uint8,
    )


def model_loaders(args) -> dict:
    return {
        "base_nf4": lambda: AutoModelForCausalLM.from_pretrained(
            args.base, quantization_config=nf4_config(), device_map="cpu").eval(),
        "merged_nf4_soup": lambda: AutoModelForCausalLM.from_pretrained(str(args.nf4), device_map="cpu").eval(),
    }


@torch.no_grad()
def answer_nll(model, ids: list, prompt_len: int) -> float:
    x = torch.tensor([ids])
    logits = model(x).logits[0, prompt_len - 1: -1].float()
    return torch.nn.functional.cross_entropy(logits, x[0, prompt_len:]).item()


@torch.no_grad()
def greedy_answer(model, tok, row: dict, max_new_tokens: int) -> dict:
    msgs = [{"role": "system", "content": row["system"]}, {"role": "user", "content": row["question"]}]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    x = tok(prompt, return_tensors="pt", add_special_tokens=False)
    out = model.generate(**x, max_new_tokens=max_new_tokens, do_sample=False,
                         eos_token_id=tok.convert_tokens_to_ids("<|im_end|>"), pad_token_id=tok.pad_token_id)
    new = out[0, x["input_ids"].shape[1]:]
    stopped = bool(len(new) and new[-1].item() == tok.convert_tokens_to_ids("<|im_end|>"))
    text = tok.decode(new, skip_special_tokens=True)
    return {**score_generation(text, row["final"]), "stopped": stopped, "len": len(new), "text": text}


def read_rows(path: Path) -> list:
    with path.open() as fh:
        return [json.loads(line) for line in fh if line.strip()]


def nll_section(models: dict, examples: list) -> dict:
    nll = {}
    for name, loader in models.items():
        start, model = time.time(), loader()
        nll[name] = [answer_nll(model, ids, p_len) for ids, p_len in examples]
        print(f"{name}: mean NLL {statistics.fmean(nll[name]):.4f} over {len(examples)} rows in {time.time() - start:.0f}s", flush=True)
        del model
    diffs = [m - b for m, b in zip(nll["merged_nf4_soup"], nll["base_nf4"])]
    return {
        "n": len(examples),
        "mean_nll": {k: statistics.fmean(v) for k, v in nll.items()},
        "paired_nll_diff_merged_nf4_minus_base_nf4": {
            "mean": statistics.fmean(diffs), "ci95": bootstrap_ci(diffs),
            "frac_improved": sum(d < 0 for d in diffs) / len(diffs),
        },
        "per_row": nll,
    }


def generation_section(models: dict, tok, rows: list, max_new_tokens: int) -> dict:
    metrics, correct = {}, {}
    for name, loader in models.items():
        start, model = time.time(), loader()
        recs = [greedy_answer(model, tok, r, max_new_tokens) for r in rows]
        n = len(recs)
        metrics[name] = {
            "n": n,
            "format_rate": sum(r["has_format"] for r in recs) / n,
            "acc_strict": sum(r["correct_strict"] for r in recs) / n,
            "acc_lastnum": sum(r["correct_lastnum"] for r in recs) / n,
            "stop_rate": sum(r["stopped"] for r in recs) / n,
            "mean_len": sum(r["len"] for r in recs) / n,
            "seconds": time.time() - start,
            "samples": [r["text"] for r in recs[:3]],
        }
        correct[name] = [r["correct_strict"] for r in recs]
        print(f"{name}: " + json.dumps({k: v for k, v in metrics[name].items() if k != "samples"}), flush=True)
        del model
    if {"merged_nf4_soup", "base_nf4"} <= correct.keys():
        a, b = correct["merged_nf4_soup"], correct["base_nf4"]
        metrics["discordant_merged_vs_base"] = {
            "only_merged_correct": sum(x and not y for x, y in zip(a, b)),
            "only_base_correct": sum(y and not x for x, y in zip(a, b)),
        }
    metrics["per_row_strict"] = correct
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--nf4", required=True, type=Path)
    parser.add_argument("--eval", required=True, type=Path)
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--n-gen", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=400)
    parser.add_argument("--models", nargs="+", default=["base_nf4", "merged_nf4_soup"])
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    tok = AutoTokenizer.from_pretrained(args.base)
    rows = read_rows(args.eval)
    models = {k: v for k, v in model_loaders(args).items() if k in args.models}
    report = {"args": {k: str(v) for k, v in vars(args).items()}}
    if args.n:
        report["behavior"] = nll_section(models, [build_example(tok, r) for r in rows[: args.n]])
    if args.n_gen:
        report["generation"] = generation_section(models, tok, rows[: args.n_gen], args.max_new_tokens)
    args.out.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "behavior"} | {
        "behavior": {k: v for k, v in report.get("behavior", {}).items() if k != "per_row"}}, indent=1, default=str))


if __name__ == "__main__":
    main()
