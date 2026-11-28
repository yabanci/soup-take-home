import argparse
import hashlib
import json
import re
from pathlib import Path

from datasets import load_dataset

CALC_ANNOTATION = re.compile(r"<<[^>]*>>")
SYSTEM_PROMPT = "You are a careful math tutor. Solve step by step and end with '#### <number>'."


def clean_answer(answer: str) -> str:
    return CALC_ANNOTATION.sub("", answer).strip()


def final_number(answer: str) -> str:
    return answer.split("####")[-1].strip().replace(",", "")


def to_chat(question: str, answer: str) -> dict:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question.strip()},
            {"role": "assistant", "content": clean_answer(answer)},
        ]
    }


def norm(text: str) -> str:
    return hashlib.sha1(re.sub(r"\s+", " ", text.lower()).strip().encode()).hexdigest()


def write_jsonl(path: Path, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data")
    parser.add_argument("--n-train", type=int, default=1500)
    parser.add_argument("--n-eval", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    ds = load_dataset("openai/gsm8k", "main")
    train = ds["train"].shuffle(seed=args.seed).select(range(args.n_train))
    test = ds["test"].shuffle(seed=args.seed).select(range(args.n_eval))

    train_keys = {norm(q) for q in train["question"]}
    leaked = [q for q in test["question"] if norm(q) in train_keys]

    out = Path(args.out)
    write_jsonl(out / "train.jsonl", [to_chat(r["question"], r["answer"]) for r in train])
    write_jsonl(
        out / "eval.jsonl",
        [
            {
                "system": SYSTEM_PROMPT,
                "question": r["question"].strip(),
                "answer": clean_answer(r["answer"]),
                "final": final_number(r["answer"]),
            }
            for r in test
        ],
    )
    write_jsonl(
        out / "ship_tasks.jsonl",
        [
            {
                "prompt": r["question"].strip(),
                "expected": rf"####\s*{re.escape(final_number(r['answer']))}\b",
                "scoring": "regex",
            }
            for r in test.select(range(50))
        ],
    )
    print(json.dumps({
        "train_rows": len(train),
        "eval_rows": len(test),
        "train_eval_exact_overlap": len(leaked),
        "train_with_calc_annotations": sum(bool(CALC_ANNOTATION.search(a)) for a in train["answer"]),
    }))


if __name__ == "__main__":
    main()
