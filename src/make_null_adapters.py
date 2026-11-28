import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def write_variant(src: Path, dst: Path, tensors: dict) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    save_file(tensors, str(dst / "adapter_model.safetensors"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--zero-out", required=True)
    parser.add_argument("--noise-out", required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    src = Path(args.adapter)
    tensors = load_file(str(src / "adapter_model.safetensors"))
    gen = torch.Generator().manual_seed(args.seed)
    zero, noise, b_norms = {}, {}, {}
    for key, value in tensors.items():
        if "lora_B" in key:
            zero[key] = torch.zeros_like(value)
            rand = torch.randn(value.shape, generator=gen, dtype=torch.float32)
            noise[key] = (rand * value.float().norm() / rand.norm()).to(value.dtype)
            b_norms[key] = float(value.float().norm())
        else:
            zero[key] = value
            noise[key] = value
    write_variant(src, Path(args.zero_out), zero)
    write_variant(src, Path(args.noise_out), noise)
    print(json.dumps({"lora_B_tensors": len(b_norms),
                      "median_trained_B_norm": sorted(b_norms.values())[len(b_norms) // 2]}))


if __name__ == "__main__":
    main()
