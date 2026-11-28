import argparse
import csv
import json
from datetime import datetime
from pathlib import Path


def parse_ts(value: str) -> datetime:
    return datetime.strptime(value.strip()[:19], "%Y/%m/%d %H:%M:%S")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nvsmi", required=True)
    parser.add_argument("--phases", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    samples = []
    with open(args.nvsmi) as fh:
        for row in csv.reader(fh):
            if not row or row[0].startswith("timestamp"):
                continue
            samples.append((parse_ts(row[0]), float(row[1].split()[0]), float(row[2].split()[0])))

    phases = [json.loads(line) for line in Path(args.phases).read_text().splitlines() if line.strip()]
    result = {}
    for phase in phases:
        start = datetime.strptime(phase["start"], "%Y-%m-%dT%H:%M:%S")
        end = datetime.strptime(phase["end"], "%Y-%m-%dT%H:%M:%S")
        window = [s for s in samples if start <= s[0] <= end]
        result[phase["name"]] = {
            "start": phase["start"], "end": phase["end"], "samples": len(window),
            "peak_mem_used_mib": max((s[1] for s in window), default=None),
            "mean_gpu_util_pct": round(sum(s[2] for s in window) / len(window), 1) if window else None,
        }
    Path(args.out).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
