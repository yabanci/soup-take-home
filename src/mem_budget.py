import argparse
import json
import statistics
from pathlib import Path

from transformers import AutoConfig, AutoTokenizer

GB = 1e9
LINEAR_SHAPES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def linear_shapes(cfg) -> dict:
    h, i = cfg.hidden_size, cfg.intermediate_size
    kv = cfg.num_key_value_heads * (h // cfg.num_attention_heads)
    return {
        "q_proj": (h, h), "k_proj": (h, kv), "v_proj": (h, kv), "o_proj": (h, h),
        "gate_proj": (h, i), "up_proj": (h, i), "down_proj": (i, h),
    }


def param_count(cfg) -> dict:
    shapes = linear_shapes(cfg)
    per_layer_linear = sum(a * b for a, b in shapes.values())
    per_layer_bias = 2 * cfg.hidden_size // cfg.num_attention_heads * cfg.num_key_value_heads + cfg.hidden_size
    per_layer_norm = 2 * cfg.hidden_size
    embed = cfg.vocab_size * cfg.hidden_size
    lm_head = 0 if cfg.tie_word_embeddings else embed
    linear = cfg.num_hidden_layers * per_layer_linear
    total = linear + cfg.num_hidden_layers * (per_layer_bias + per_layer_norm) + embed + lm_head + cfg.hidden_size
    return {"total": total, "linear": linear, "embed": embed, "lm_head": lm_head}


def lora_params(cfg, r: int, targets: list) -> int:
    shapes = linear_shapes(cfg)
    return cfg.num_hidden_layers * sum(r * (shapes[t][0] + shapes[t][1]) for t in targets)


def token_lengths(tokenizer, train_path: Path) -> list:
    lengths = []
    for line in train_path.read_text().splitlines():
        msgs = json.loads(line)["messages"]
        lengths.append(len(tokenizer.apply_chat_template(msgs, tokenize=True)))
    return sorted(lengths)


def training_budget(cfg, p: dict, args, seq: int) -> dict:
    b, h, L, v = args.batch_size, cfg.hidden_size, cfg.num_hidden_layers, cfg.vocab_size
    n_lora = lora_params(cfg, args.lora_r, args.targets)
    tokens = b * seq
    i = cfg.intermediate_size
    one_layer_recompute = tokens * (6 * h + 4 * i) * 2 + tokens * args.lora_r * 7 * 2
    budget = {
        "weights": p["total"] * args.weight_bytes,
        "lora_weights_fp32": n_lora * 4,
        "lora_grads_fp32": n_lora * 4,
        "adamw_states_fp32": n_lora * 8,
        "checkpointed_layer_inputs": L * tokens * h * args.residual_bytes,
        "one_layer_recompute": one_layer_recompute,
        "logits_fp16": tokens * v * 2,
        "logits_fp32_upcast": tokens * v * 4,
        "log_softmax_fp32": tokens * v * 4,
        "logits_grad_fp32": tokens * v * 4,
        "cuda_context_and_kernels": args.cuda_context_gb * GB,
    }
    budget["total"] = sum(budget.values())
    return {"seq_len": seq, "tokens_per_step": tokens, "lora_params": n_lora,
            "bytes": budget, "gb": {k: round(val / GB, 3) for k, val in budget.items()}}


def export_budget(cfg, p: dict, args) -> dict:
    fp16 = p["total"] * 2
    quantized_linear = p["linear"] * 0.5 + p["linear"] / 64 * (1 + 4 / 256)
    largest_tensor_fp16 = max(cfg.vocab_size * cfg.hidden_size, cfg.hidden_size * cfg.intermediate_size) * 2
    return {
        "merge_soup_cpu_ram_gb": round((fp16 + fp16) / GB, 2),
        "merge_soup_gpu_gb": 0.0,
        "merge_if_on_gpu_fp16_gb": round((fp16 + largest_tensor_fp16 + args.cuda_context_gb * GB) / GB, 2),
        "q4_resident_gb": round((quantized_linear + p["embed"] * 2) / GB, 2),
        "q4_load_peak_gpu_gb": round((quantized_linear + p["embed"] * 2 + largest_tensor_fp16 * 2
                                      + args.cuda_context_gb * GB) / GB, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--train", required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--targets", nargs="+", default=list(LINEAR_SHAPES))
    parser.add_argument("--weight-bytes", type=float, default=4.0)
    parser.add_argument("--residual-bytes", type=float, default=4.0)
    parser.add_argument("--cuda-context-gb", type=float, default=0.45)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    cfg = AutoConfig.from_pretrained(args.model)
    tok = AutoTokenizer.from_pretrained(args.model)
    p = param_count(cfg)
    lengths = token_lengths(tok, Path(args.train))
    max_seq = min(max(lengths), args.max_length)
    report = {
        "model": args.model,
        "params": p,
        "token_lengths": {"min": lengths[0], "median": statistics.median(lengths),
                          "p95": lengths[int(0.95 * len(lengths))], "max": lengths[-1],
                          "over_max_length": sum(x > args.max_length for x in lengths)},
        "train_worst_case": training_budget(cfg, p, args, max_seq),
        "train_typical": training_budget(cfg, p, args, int(lengths[int(0.95 * len(lengths))])),
        "export": export_budget(cfg, p, args),
    }
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
