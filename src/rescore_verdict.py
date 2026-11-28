import json
import sys
from pathlib import Path

from verify import MIN_NLL_GAIN_NATS, verdict


def rescore(path: Path) -> dict:
    report = json.loads(path.read_text())
    report.setdefault("verdict_v1", report["verdict"])
    report["verdict"] = {**verdict(report), "min_nll_gain_nats": MIN_NLL_GAIN_NATS}
    path.write_text(json.dumps(report, indent=2, default=str))
    return {"v1": {k: report["verdict_v1"][k] for k in ("merged", "q4")},
            "v2": {k: report["verdict"][k] for k in ("merged", "q4")}}


def main() -> None:
    for name in sys.argv[1:]:
        print(name, json.dumps(rescore(Path(name))))


if __name__ == "__main__":
    main()
