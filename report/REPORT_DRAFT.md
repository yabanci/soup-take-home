# Soup take-home: AI Engineer, Arsen Ozhetov

**Setup.**
- **Model and data.** Qwen2.5-1.5B-Instruct, trained on GSM8K: 1,500 train rows, plus 200 held-out rows from the *test* split (0 overlap with train). I can check every answer myself, and the `#### <n>` format gives a hard automatic metric. The base model also gets that format instruction in the system prompt.
- **Stack.** Soup 0.72.4: `data doctor`, `train` (transformers backend, PEFT LoRA r=16, α=32, all 7 linear layers, lr 2e-4, 1 epoch, 4×4 batch, gradient checkpointing) and `merge`.
- **Hardware: not a T4.** I couldn't get a Colab GPU session in time, so everything ran on a MacBook Air M4 (24 GB unified memory, MPS). The Colab/T4 notebook with the same pipeline is attached but was **not run**.
- **Consequences of the Mac run.**
  - There is no `nvidia-smi`. I attach a 1 Hz unified-memory log instead (`logs/memory_samples.csv`).
  - Soup's 4-bit export uses bitsandbytes, which needs CUDA. So the 4-bit artifact is MLX affine int4 (group size 64, 4.5 bits/weight), the format that is actually shipped for Apple devices.
  - All comparisons use the same runtime for the base, merged and 4-bit models.

## 1. Memory budget (made before training) vs. measured
{{MEM_TABLE}}

## 2. Did the model actually train?
A falling loss only shows that the optimizer reduced *training* loss on whatever tokens were left unmasked. It does not show:
- that the update is non-trivial;
- that it generalises;
- that it got into the merged weights;
- that it survived 4-bit quantization.

Soup's own loss here went {{LOSS}}. That number is consistent with every failure listed above.

`verify_mlx.py` checks three independent layers. Each one is compared against a control, not an absolute threshold.
1. **Weights.**
   - Rebuild `scale·B·A` from the adapter.
   - `merged − base` must match it (cosine, norm retention, and the fraction of the update lost to fp16 rounding).
   - Every non-target tensor must be bit-identical to the base.
2. **Quantization survival.**
   - Dequantize the *saved* int4 tensors and check that each one is closer to merged than to base.
   - Quantize the base the same way and measure whether `deq(Q(merged)) − deq(Q(base))` still points along `merged − base`.
3. **Behaviour on held-out data.** Four models: base, merged, q4, and **base_q4**. base_q4 is the base quantized identically; it is the right control for q4, because comparing q4 against the fp16 base would mix "training effect" with "quantization damage". Metrics:
   - teacher-forced NLL of the gold answers, with paired bootstrap 95% CIs;
   - KL between the models;
   - greedy generation: accuracy, format compliance and stop rate.

**Controls built from the trained adapter (same A matrices, no new training):**
- **zero-B adapter:** a run that "finished" but changed nothing;
- **norm-matched random B:** the same update size per module as real training, but a random direction. The weights change while nothing is learned, which is the hard case for a weight-only check.

{{VERIFY_TABLE}}

**What the check does NOT detect:**
- Gains that live outside GSM8K-style answers, and damage outside them. It has no general-capability or safety suite, so forgetting is only partly measured, via base-vs-merged KL.
- Contamination already present in Qwen's pretraining data.
- Problems that only show up with sampling (temperature above 0), longer contexts, other prompts, or another runtime (vLLM/llama.cpp kernels, bnb NF4 on CUDA).
- A run that *learned the wrong thing* while still lowering NLL on GSM8K-style answers, for example shortcut formatting. Accuracy partly guards against this, but with n={{NGEN}} generations the confidence intervals are wide.

## 3. Silent failures (exit code 0, wrong result)
| Stage | What silently goes wrong | How I checked / evidence | Does Soup catch it? |
|---|---|---|---|
{{SILENT_ROWS}}

## 4. Verdict: {{VERDICT}}
{{VERDICT_BODY}}

## What surprised me / what still concerns me
{{SURPRISE}}

## How I used AI tools
{{AI_USAGE}}
