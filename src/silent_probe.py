import argparse
import json
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer


def mixed_precision_probe() -> dict:
    from transformers.utils import is_torch_bf16_gpu_available

    from soup_cli.utils.gpu import get_compute_dtype

    major, minor = torch.cuda.get_device_capability()
    return {
        "gpu": torch.cuda.get_device_name(),
        "compute_capability": f"{major}.{minor}",
        "torch_is_bf16_supported_default": torch.cuda.is_bf16_supported(),
        "torch_is_bf16_supported_native_only": torch.cuda.is_bf16_supported(including_emulation=False),
        "transformers_is_torch_bf16_gpu_available": is_torch_bf16_gpu_available(),
        "soup_get_compute_dtype": str(get_compute_dtype()),
        "soup_default_trainer_flags_when_auto_mixed_precision_false": {"bf16": True, "fp16": False},
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }


def bf16_matmul_speed() -> dict:
    out = {}
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        a = torch.randn(4096, 4096, device="cuda", dtype=dtype)
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(20):
            a @ a
        end.record()
        torch.cuda.synchronize()
        out[str(dtype)] = round(20 * 2 * 4096**3 / (start.elapsed_time(end) / 1000) / 1e12, 2)
    return {"matmul_tflops": out}


def soup_load_probe(model_id: str) -> dict:
    model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=False, device_map="auto")
    result = {
        "dtype_when_loaded_like_soup_sft": str(next(model.parameters()).dtype),
        "device": str(next(model.parameters()).device),
        "cuda_allocated_gb": round(torch.cuda.memory_allocated() / 1e9, 3) if torch.cuda.is_available() else None,
        "param_count": sum(p.numel() for p in model.parameters()),
        "tie_word_embeddings": model.config.tie_word_embeddings,
        "config_torch_dtype": str(model.config.torch_dtype),
    }
    del model
    return result


def soup_preflight_estimate(args) -> dict:
    from soup_cli.utils.hardware_fit import HardwareFitInput, estimate_peak_vram_gb

    est = estimate_peak_vram_gb(HardwareFitInput(
        params_b=1.5, seq_len=args.max_length, batch_size=args.batch_size, optimizer="adamw_torch",
        quant="none", peft="lora", gradient_checkpointing=True,
    ))
    return {k: round(getattr(est, k), 3) for k in
            ("weights_gb", "optimizer_gb", "gradients_gb", "activations_gb", "overhead_gb")} | {
        "total_gb": round(est.weights_gb + est.optimizer_gb + est.gradients_gb + est.activations_gb
                          + est.overhead_gb, 3)}


def tokenizer_probe(model_id: str) -> dict:
    tok = AutoTokenizer.from_pretrained(model_id)
    no_system = tok.apply_chat_template([{"role": "user", "content": "hi"}], tokenize=False,
                                        add_generation_prompt=True)
    return {
        "eos": [tok.eos_token, tok.eos_token_id],
        "pad": [tok.pad_token, tok.pad_token_id],
        "bos": [tok.bos_token, tok.bos_token_id],
        "pad_equals_eos": tok.pad_token_id == tok.eos_token_id,
        "template_injects_default_system_prompt": "You are Qwen" in no_system,
        "rendered_no_system": no_system,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    report = {
        "mixed_precision": mixed_precision_probe() if torch.cuda.is_available() else {"cuda": False},
        "speed": bf16_matmul_speed() if torch.cuda.is_available() else {"cuda": False},
        "tokenizer": tokenizer_probe(args.model),
        "soup_preflight_estimate": soup_preflight_estimate(args),
        "soup_style_load": soup_load_probe(args.model),
    }
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
