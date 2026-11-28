import argparse
import json
import re
import time
from pathlib import Path

from mlx_lm import batch_generate, load

from verify import ANSWER_RE, parse_number, score_generation

TRAILING_ANSWER_RE = re.compile(r"\n*####.*$", re.DOTALL)


def read_rows(path: Path) -> list:
    with path.open() as fh:
        return [json.loads(line) for line in fh if line.strip()]


def split_messages(row: dict) -> tuple[str, str, str]:
    by_role = {m["role"]: m["content"] for m in row["messages"]}
    return by_role["system"], by_role["user"], by_role["assistant"]


def gold_answer(reference: str) -> str:
    match = ANSWER_RE.search(reference)
    if match is None:
        raise ValueError(f"reference answer has no '#### <n>': {reference[-80:]!r}")
    return match.group(1)


def normalise(text: str, gold: str) -> str:
    reasoning = TRAILING_ANSWER_RE.sub("", text).rstrip()
    return f"{reasoning}\n#### {gold}"


def generate_all(model, tok, prompts: list, batch_size: int, max_tokens: int) -> list:
    outputs = []
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start: start + batch_size]
        response = batch_generate(model, tok, chunk, max_tokens=max_tokens, return_token_ids=True)
        outputs.extend(zip(response.texts, (len(ids) for ids in response.token_ids)))
        print(f"{min(start + batch_size, len(prompts))}/{len(prompts)} generated", flush=True)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher", required=True)
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--stats", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-tokens", type=int, default=512)
    args = parser.parse_args()

    model, tok = load(args.teacher)
    rows = read_rows(args.train)
    parsed = [split_messages(r) for r in rows]
    prompts = [tok.apply_chat_template([{"role": "system", "content": s}, {"role": "user", "content": u}],
                                       add_generation_prompt=True) for s, u, _ in parsed]

    start = time.time()
    outputs = generate_all(model, tok, prompts, args.batch_size, args.max_tokens)
    seconds = time.time() - start

    kept, counts = [], {"total": len(rows), "truncated": 0, "wrong": 0, "kept_formatted": 0, "kept_reformatted": 0}
    for (system, user, reference), (text, n_tokens) in zip(parsed, outputs):
        gold = gold_answer(reference)
        if n_tokens >= args.max_tokens:
            counts["truncated"] += 1
            continue
        score = score_generation(text, gold)
        if not score["correct_lastnum"]:
            counts["wrong"] += 1
            continue
        counts["kept_formatted" if score["correct_strict"] else "kept_reformatted"] += 1
        kept.append({"messages": [{"role": "system", "content": system}, {"role": "user", "content": user},
                                  {"role": "assistant", "content": normalise(text, gold)}]})

    with args.out.open("w") as fh:
        for row in kept:
            fh.write(json.dumps(row) + "\n")
    stats = {**counts, "kept": len(kept), "keep_rate": len(kept) / len(rows), "generation_seconds": seconds,
             "teacher": args.teacher, "max_tokens": args.max_tokens}
    args.stats.write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
