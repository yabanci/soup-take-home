import argparse
import json
import statistics
from pathlib import Path

import bitsandbytes.functional as bnbf
import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

QUANT_STATE_SUFFIX = ".quant_state.bitsandbytes__nf4"


def open_tensors(directory: Path) -> dict:
    handles = {}
    for file in sorted(directory.glob("*.safetensors")):
        handle = safe_open(str(file), "pt")
        for key in handle.keys():
            handles[key] = handle
    return handles


def read(handles: dict, key: str) -> torch.Tensor:
    return handles[key].get_tensor(key)


def quantized_prefixes(nf4: dict) -> list[str]:
    return sorted(k[: -len(QUANT_STATE_SUFFIX)] for k in nf4 if k.endswith(QUANT_STATE_SUFFIX))


def saved_dequantized(nf4: dict, prefix: str) -> tuple[torch.Tensor, int]:
    stats = {k[len(prefix) + 1:]: read(nf4, k) for k in nf4 if k.startswith(prefix + ".")}
    state = bnbf.QuantState.from_dict(stats, device=torch.device("cpu"))
    return bnbf.dequantize_4bit(read(nf4, prefix), state).float(), state.blocksize


def nf4_roundtrip(weight: torch.Tensor, blocksize: int) -> tuple[torch.Tensor, torch.Tensor]:
    packed, state = bnbf.quantize_4bit(
        weight.half(), blocksize=blocksize, compress_statistics=True,
        quant_type="nf4", quant_storage=torch.uint8,
    )
    return packed, bnbf.dequantize_4bit(packed, state).float()


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()


def compare_tensor(nf4: dict, merged: dict, base: dict, prefix: str) -> dict:
    deq_merged, blocksize = saved_dequantized(nf4, prefix)
    w_merged = read(merged, prefix).float()
    w_base = read(base, prefix).float()
    packed_mine, _ = nf4_roundtrip(w_merged, blocksize)
    _, deq_base = nf4_roundtrip(w_base, blocksize)
    delta = w_merged - w_base
    surviving = deq_merged - deq_base
    return {
        "tensor": prefix,
        "delta_norm": delta.norm().item(),
        "cos_surviving_vs_delta": cosine(surviving, delta),
        "surviving_norm_ratio": (surviving.norm() / delta.norm()).item(),
        "closer_to_merged_than_base": bool((deq_merged - w_merged).norm() < (deq_merged - w_base).norm()),
        "matches_requantized_merged": bool(torch.equal(packed_mine.flatten(), read(nf4, prefix).flatten())),
    }


def compare_unquantized(nf4: dict, merged: dict, prefixes: set[str]) -> dict:
    owned = {k for k in nf4 if any(k == p or k.startswith(p + ".") for p in prefixes)}
    plain = sorted(set(nf4) - owned)
    mismatched = [k for k in plain if not torch.equal(read(nf4, k).float(), read(merged, k).float())]
    return {"count": len(plain), "differs_from_merged": mismatched}


def summarise(rows: list[dict]) -> dict:
    changed = [r for r in rows if r["delta_norm"] > 0]
    cosines = [r["cos_surviving_vs_delta"] for r in changed]
    ratios = [r["surviving_norm_ratio"] for r in changed]
    return {
        "quantized_tensors": len(rows),
        "tensors_changed_by_training": len(changed),
        "cos_surviving_vs_delta_mean": statistics.fmean(cosines) if cosines else None,
        "cos_surviving_vs_delta_min": min(cosines) if cosines else None,
        "surviving_norm_ratio_median": statistics.median(ratios) if ratios else None,
        "fraction_closer_to_merged": sum(r["closer_to_merged_than_base"] for r in changed) / max(len(changed), 1),
        "fraction_bit_identical_to_requantized_merged": sum(r["matches_requantized_merged"] for r in rows) / len(rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--merged", required=True, type=Path)
    parser.add_argument("--nf4", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    base = open_tensors(Path(snapshot_download(args.base, local_files_only=True)))
    merged = open_tensors(args.merged)
    nf4 = open_tensors(args.nf4)
    prefixes = quantized_prefixes(nf4)

    rows = []
    for index, prefix in enumerate(prefixes, 1):
        rows.append(compare_tensor(nf4, merged, base, prefix))
        if index % 28 == 0:
            print(f"{index}/{len(prefixes)} tensors compared", flush=True)

    report = {
        "summary": summarise(rows),
        "unquantized_tensors": compare_unquantized(nf4, merged, set(prefixes)),
        "per_tensor": rows,
    }
    args.out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report["summary"], indent=1))
    print("unquantized:", report["unquantized_tensors"]["count"],
          "differ:", len(report["unquantized_tensors"]["differs_from_merged"]))


if __name__ == "__main__":
    main()
