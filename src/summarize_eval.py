import json
import sys


def main() -> None:
    report = json.load(open(sys.argv[1]))
    print(f"n={report['n']}")
    for name, r in report["results"].items():
        print(f"{name:16s} format {r['format_rate']:.3f}  strict {r['acc_strict']:.3f}  "
              f"lastnum {r['acc_lastnum']:.3f}  len {r['mean_len']:.0f}  peak {r['peak_memory_gb']:.2f} GB")
    for key, cmp in report["paired_vs_reference"].items():
        print(f"{key:36s} {cmp['only_first']:4d} vs {cmp['only_second']:4d}  p={cmp['p']:.2g}")


if __name__ == "__main__":
    main()
