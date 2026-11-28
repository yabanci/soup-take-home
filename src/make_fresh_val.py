import argparse
import json
from pathlib import Path

from datasets import load_dataset

from prep_data import SYSTEM_PROMPT, clean_answer, final_number, norm, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--used-train", type=int, default=1500)
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    train = load_dataset("openai/gsm8k", "main")["train"].shuffle(seed=args.seed)
    used = {norm(q) for q in train.select(range(args.used_train))["question"]}
    fresh = train.select(range(args.used_train, args.used_train + args.n))
    overlap = sum(norm(q) in used for q in fresh["question"])
    if overlap:
        raise ValueError(f"{overlap} fresh questions also appear in the training subset")

    write_jsonl(args.out, [
        {"system": SYSTEM_PROMPT, "question": r["question"].strip(),
         "answer": clean_answer(r["answer"]), "final": final_number(r["answer"])}
        for r in fresh
    ])
    print(json.dumps({"fresh_rows": len(fresh), "overlap_with_training_subset": overlap,
                      "source": f"gsm8k train, shuffled seed {args.seed}, rows {args.used_train}..{args.used_train + args.n - 1}"}))


if __name__ == "__main__":
    main()
