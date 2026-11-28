import argparse
import json
import time
from math import comb
from pathlib import Path

import mlx.core as mx
from mlx_lm import batch_generate, load

from verify import score_generation


def read_rows(path: Path, limit: int) -> list:
    with path.open() as fh:
        return [json.loads(line) for line in fh if line.strip()][:limit]


def mcnemar_p(only_first: int, only_second: int) -> float:
    n, k = only_first + only_second, min(only_first, only_second)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def evaluate(path: str, rows: list, batch_size: int, max_tokens: int) -> dict:
    model, tok = load(path)
    prompts = [tok.apply_chat_template([{"role": "system", "content": r["system"]}, {"role": "user", "content": r["question"]}],
                                       add_generation_prompt=True) for r in rows]
    start, scores, lengths = time.time(), [], []
    for i in range(0, len(prompts), batch_size):
        response = batch_generate(model, tok, prompts[i: i + batch_size], max_tokens=max_tokens, return_token_ids=True)
        scores += [score_generation(t, r["final"]) for t, r in zip(response.texts, rows[i: i + batch_size])]
        lengths += [len(ids) for ids in response.token_ids]
    n = len(rows)
    result = {
        "path": path,
        "format_rate": sum(s["has_format"] for s in scores) / n,
        "acc_strict": sum(s["correct_strict"] for s in scores) / n,
        "acc_lastnum": sum(s["correct_lastnum"] for s in scores) / n,
        "mean_len": sum(lengths) / n,
        "seconds": time.time() - start,
        "peak_memory_gb": mx.get_peak_memory() / 1e9,
        "per_row_lastnum": [s["correct_lastnum"] for s in scores],
        "per_row_strict": [s["correct_strict"] for s in scores],
    }
    del model
    mx.clear_cache()
    mx.reset_peak_memory()
    return result


def compare(results: dict, reference: str) -> dict:
    out = {}
    for name, res in results.items():
        if name == reference:
            continue
        for metric in ("lastnum", "strict"):
            a, b = res[f"per_row_{metric}"], results[reference][f"per_row_{metric}"]
            first = sum(x and not y for x, y in zip(a, b))
            second = sum(y and not x for x, y in zip(a, b))
            out[f"{name}_vs_{reference}_{metric}"] = {"only_first": first, "only_second": second, "p": mcnemar_p(first, second)}
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", required=True, help="name=path pairs")
    parser.add_argument("--reference", required=True)
    parser.add_argument("--eval", required=True, type=Path)
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-tokens", type=int, default=400)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    rows = read_rows(args.eval, args.n)
    partial = args.out.with_suffix(".partial.json")
    results = json.loads(partial.read_text()) if partial.exists() else {}
    for pair in args.models:
        name, path = pair.split("=", 1)
        if name in results:
            print(f"{name}: resumed from {partial.name}", flush=True)
            continue
        results[name] = evaluate(path, rows, args.batch_size, args.max_tokens)
        partial.write_text(json.dumps(results))
        summary = {k: v for k, v in results[name].items() if not k.startswith("per_row")}
        print(f"{name}: {json.dumps(summary)}", flush=True)
    report = {"n": len(rows), "results": results, "paired_vs_reference": compare(results, args.reference)}
    args.out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report["paired_vs_reference"], indent=1))


if __name__ == "__main__":
    main()
