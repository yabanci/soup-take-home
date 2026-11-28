import argparse
import json
import re
import time
from pathlib import Path

from mlx_lm import batch_generate, load
from mlx_lm.sample_utils import make_sampler

from distill_data import gold_answer, normalise, read_rows, split_messages
from verify import score_generation

WHITESPACE_RE = re.compile(r"\s+")


def dedupe_key(text: str) -> str:
    return WHITESPACE_RE.sub(" ", text).strip().lower()


def greedy_solutions(path: Path) -> dict:
    solutions = {}
    for row in read_rows(path):
        by_role = {m["role"]: m["content"] for m in row["messages"]}
        solutions[by_role["user"]] = by_role["assistant"]
    return solutions


def sample_all(model, tok, prompts: list, samples: int, temp: float, batch_size: int, max_tokens: int) -> list:
    sampler = make_sampler(temp=temp, top_p=0.95)
    expanded = [p for p in prompts for _ in range(samples)]
    outputs = []
    for start in range(0, len(expanded), batch_size):
        response = batch_generate(model, tok, expanded[start: start + batch_size], max_tokens=max_tokens,
                                  return_token_ids=True, sampler=sampler)
        outputs.extend(zip(response.texts, (len(ids) for ids in response.token_ids)))
        print(f"{min(start + batch_size, len(expanded))}/{len(expanded)} sampled", flush=True)
    return [outputs[i * samples:(i + 1) * samples] for i in range(len(prompts))]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher", required=True)
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--greedy", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--stats", required=True, type=Path)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--temp", type=float, default=0.7)
    parser.add_argument("--max-per-problem", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    import mlx.core as mx
    mx.random.seed(args.seed)
    model, tok = load(args.teacher)
    parsed = [split_messages(r) for r in read_rows(args.train)]
    greedy = greedy_solutions(args.greedy)
    prompts = [tok.apply_chat_template([{"role": "system", "content": s}, {"role": "user", "content": u}],
                                       add_generation_prompt=True) for s, u, _ in parsed]

    start = time.time()
    sampled = sample_all(model, tok, prompts, args.samples, args.temp, args.batch_size, args.max_tokens)
    seconds = time.time() - start

    rows, per_problem, rescued = [], [], 0
    for (system, user, reference), candidates in zip(parsed, sampled):
        gold = gold_answer(reference)
        chosen, seen = [], set()
        if user in greedy:
            chosen.append(greedy[user])
            seen.add(dedupe_key(greedy[user]))
        for text, n_tokens in candidates:
            if len(chosen) >= args.max_per_problem:
                break
            if n_tokens >= args.max_tokens or not score_generation(text, gold)["correct_lastnum"]:
                continue
            solution = normalise(text, gold)
            if dedupe_key(solution) in seen:
                continue
            seen.add(dedupe_key(solution))
            chosen.append(solution)
        if chosen and user not in greedy:
            rescued += 1
        per_problem.append(len(chosen))
        rows += [{"messages": [{"role": "system", "content": system}, {"role": "user", "content": user},
                               {"role": "assistant", "content": c}]} for c in chosen]

    with args.out.open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    stats = {
        "problems": len(parsed), "rows": len(rows), "problems_covered": sum(n > 0 for n in per_problem),
        "problems_rescued_by_sampling": rescued, "problems_with_two": sum(n >= 2 for n in per_problem),
        "samples": args.samples, "temp": args.temp, "generation_seconds": seconds,
    }
    args.stats.write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
