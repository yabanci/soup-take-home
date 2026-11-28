# Soup take-home: AI Engineer, Arsen Ozhetov

**Setup.** Qwen2.5-1.5B-Instruct on GSM8K. All accuracy numbers are on the **full GSM8K test set (1,319 problems; 0 overlap with training)**; `#### <n>` gives an automatic metric. Soup 0.72.4: `data doctor`, `train` (transformers backend, LoRA r16/α32 on all 7 linear layers, lr 2e-4, 1 epoch), `merge`, `ship`. Three training sets, same recipe:
- **v1:** GSM8K reference answers (1,425 rows).
- **v2:** the base model's *own* correct greedy solutions (1,254 of 1,500 problems).
- **v3:** v2 plus up to 2 distinct correct solutions per problem, sampled at T=0.7 (2,790 rows; 177 problems that greedy decoding got wrong were rescued).

**Hardware: not a T4.** I couldn't get a Colab GPU in time. Everything ran on an Apple M-series Mac mini (24 GB unified memory, MPS). There is no `nvidia-smi`; a 1 Hz memory log replaces it. The T4 notebook is attached but was not run. **4-bit:** Soup's NF4 (`soup merge --save-format 4bit`) plus MLX int4/int8, including learned 4-bit methods (DWQ, AWQ).

## 1. Memory budget vs. measured
| Phase | Soup pre-flight | My estimate | Measured |
|------------------|----------|-----------------|----------------------------------|
| v1 training, batch 4, ≤431 tokens | 4.15 GB | 9.7 GB typical / 11.0 GB worst | ≈18 GB system delta (5.3 → 23.6 GB, 3 GB swap); 13.4 s/step |
| v2 training, batch 4, ≤606 tokens | not run | 12.7 GB worst (logits scale with tokens) | 24 GB plus 4.7 GB swap: **135 s/step** (thrashing), stopped |
| v2/v3 training, batch 2 × accumulation 8 | — | 10.1 GB worst | 16.6–17.2 s/step, same effective batch |
| fp16 merge / NF4 re-quantize (CPU) | n/a | 6.2 GB | 5.5 / 5.6 GB RSS |
| inference fp16 / int8 / int4 (MLX, batch 32) | n/a | 3.1 / 1.7 / 0.9 GB weights | 4.1 / 2.7 / 2.0 GB peak |

Most of my estimate is two things. Weights are 6.2 GB because Soup loads the model in **fp32** (it passes no `dtype` when quantization is off), while pre-flight assumes 2 bytes/param. Then the logits: vocab 151,936 × tokens per step, kept as fp16 logits, an fp32 upcast, log-softmax and the gradient, which is about 3.6 GB at 1.7k tokens. Soup's activation formula (`seq·batch·hidden·4`) has no layer count and no logits term at all. LoRA weights, gradients and AdamW states are only 0.3 GB together. Measured runs higher still because the MPS caching allocator holds on to freed blocks, and the system number includes the OS. So pre-flight is 4–7× low, and my estimate gets the order right but not the last GB. v2 hit the consequence directly: longer answers pushed batch 4 into swap at 135 s/step, and batch 2 × 8 brought it back to 17 s.

## 2. Did the model actually train?
Loss fell in every run. That tells you the optimizer fit the training tokens and nothing else: not whether the update is real, generalises, made it into the merged weights or survives 4 bits. My check (`verify_mlx.py`, plus `verify_nf4*.py` for Soup's artifact) compares base, merged and 4-bit models against **controls built from the trained adapter**: *zero-B* (finished, changed nothing) and *norm-matched random B* (same update size, random direction, the hard case for weight-level checks). On v1, n=200:

| Check | Trained (v1) | Random-B control | Zero-B control |
|----------------------|----------------------|------------------|----------|
| merged − base matches scale·B·A (median cos); tensors outside LoRA changed | 0.9997; 0 | 0.9997; 0 | no update; 0 |
| held-out answer NLL, merged − base (95% CI) | **−0.175** [−0.189, −0.161], 200/200 rows better | −0.004 [−0.006, −0.003] | −0.000 |
| q4 − base_q4 (MLX) / Soup NF4 − base NF4 | **−0.208** / **−0.152** | −0.002 (CI includes 0) / — | −0.002 / — |
| verdict | TRAINED; 4-bit CARRIES TRAINING | NOT TRAINED | NOT TRAINED |

The random-B control passes every weight check, so weights alone can't tell training from noise. It also fooled my first verdict rule, since a 0.004-nat gain on 200 rows has a CI that excludes 0. I added a minimum effect of 0.02 nats and kept both verdicts in the JSON. 4-bit makes the weight evidence weak: Q(merged) − Q(base) is about 6.5× the real update and points along it at cos 0.15 (random would be ~0.001). Soup's NF4 file is bit-identical to my own NF4 quantization. What the check misses: anything outside GSM8K, contamination, sampling and runtime effects, and, the big one, **NLL is tied to the reference style**. v1 improved NLL and got worse. v2 is 0.40 nats *worse* against GSM8K's terse references and got better, so the check calls it "NOT TRAINED". For v2 and v3 I relied on behaviour instead: format 64% → 97–98%, about 400 vs 60 discordant problems.

## 3. Silent failures (exit code 0, wrong result)
| Stage | What went wrong silently | Evidence | Caught by Soup? |
|-----------|-------------------------------------------|------------------------|--------------------|
| Data | `val_split` removes 5% of rows, which are **never scored**: no `eval_strategy`, no `eval_loss` | trainer_state; `sft.py` | No |
| Template | Qwen injects its default system prompt when there is no system turn, so training and eval prompts drift apart | silent_probe | data doctor: MINOR |
| Pre-flight | 4.15 GB predicted vs 18–29 GB real (fp32 load, no logits term, no sequence-length scaling) | §1 | it *is* the check |
| Training | MLX backend: `mlx_sft.py` never applies LoRA, and `--dry-run` says "Config valid". CUDA: `bf16=True` everywhere, which on a T4 is emulated | wheel source | No |
| Merge | The bf16 → fp16 cast changes 251,985 elements outside the LoRA targets; 2–9% of each update is lost to rounding | verify `weights` | No |
| Quantize | `soup quantize` prints a command and exits 0; no file is created | `24_*.log` | No |
| Quantize | DWQ at group 64: the loss goes to **NaN**, the model is saved anyway, exit 0, and it outputs `!!!!` (0% accuracy, on v2 *and* v3) | `82_*`, `96_*.log` | n/a (mlx-lm) |
| Quantize | Dynamic quant at 4.5 bpw = plain 4-bit g64 (zero 5-bit layers; g64 already costs 4.5 bpw). My configuration, but no warning | config.json | n/a |
| Ship gate | Evaluates base + adapter in fp32, not the shipped artifact; a 64-token cap gives 0.00 vs 0.00 for every version | `50_*`, `68_*.log` | it *is* the gate |

## 4. Verdict: SHIP v3 + DWQ 4-bit (not the naive 4-bit)
Greedy decoding, n=1,319. The p-value is exact McNemar against the fp16 base, on final-number accuracy.

| Model | Format | Strict accuracy | Final-number accuracy | p vs base | Peak memory |
|----------------------|--------|----------|----------|--------|--------|
| base fp16 / int4 | 64% / 66% | 46.8% / 45.1% | **71.5%** / 64.8% | — / 3e-7 | 4.1 / 1.9 GB |
| v1 fp16 / int4 (Soup NF4: 36%, n=50) | 100% / 97% | 60.7% / 50.0% | 60.7% / **50.0%** | 2e-13 / 5e-41 | |
| v2 fp16 / int8 | 98% / 97% | 74.0% / 73.4% | **74.1%** / 73.6% | 0.02 (better) / 0.06 | 4.1 / 2.7 GB |
| v2 int4: plain / AWQ / DWQ g32 | 97% | 65.5–67.8% | 66.1% / 66.7% / 68.5% | 6e-5 / 2e-4 / 0.017 | 2.0 GB |
| v3 fp16 / int8 / plain int4 | 97% / 97% / 98% | 71.6% / 72.4% / 65.9% | 71.7% / 72.3% / 66.1% | 0.89 / 0.46 / 5e-5 | |
| **v3 DWQ int4 g32** | **97%** | **70.1%** | **70.5%** | **0.45** | **2.0 GB** |

v1 copied GSM8K's style. Answers got 2.3× shorter and accuracy dropped 10.8 points; its naive 4-bit file lands at 50%. Training on the model's own correct solutions fixed that: v2 beats the base (74.1%, p = 0.02) and is 27 points ahead on graded accuracy. Naive 4-bit still costs 5.6–10.7 points on every model. Learned quantization gets some of it back. v3 + DWQ 4-bit ends up 1.0 point under the fp16 base (119 vs 132 discordant, 95% CI ≈ [−3.3, +1.4]) with half the memory, 23 points over it on graded accuracy and 5.7 over the base's own int4. That passes my gate (4-bit not significantly below fp16). Caveats:
- I chose among 8 candidate 4-bit artifacts on the test set, then **confirmed the choice on 1,000 unused GSM8K train problems**. v3 DWQ scored 81.4% vs base 83.4% (p = 0.14), and v3 fp16 86.6% (p = 0.002, better). Absolute scores there are higher, probably because train-split problems appear in Qwen's pretraining, so only the paired gaps carry over.
- "Not significantly worse" isn't equivalence; the CI still allows −3.3 points.
- If memory allows, v2 int8 (73.6%, 2.7 GB) is the higher-quality choice.

**Still needed before rollout:** a real safety suite (n ≥ 200; `soup ship` saw no regression for v2), and the same eval on the CUDA kernel users will actually run.

## What surprised me / what still concerns me
v1 passed every check I'd built to prove training, by a wide margin, and it was worse at math. That one took me a while. NLL rewards sounding like the reference, and GSM8K's references are short, so a model that reasons less carefully scores better. Then v2, the model that actually got better, failed the same check. I only caught both because I scored the final number separately from the format. I also didn't expect more data to hurt: v3 is slightly worse than v2 at fp16 but holds up much better under 4-bit, and I can't fully explain why yet. And two things exited 0 with garbage: DWQ saving a NaN model, and my own verdict rule passing a random adapter. Concerns: (1) no T4 run, so the emulated-bf16 path and real `nvidia-smi` numbers are unverified; (2) Soup NF4 numbers are n=50 on a CPU kernel; (3) the teacher filter keeps answers whose final number is right, so a few may contain wrong reasoning; (4) the confirmation set comes from GSM8K's train split, which is likely contaminated, so a truly new math set would be a stronger check.

## How I used AI tools
Claude Code did a lot of the hands-on work here. It wrote most of the scripts (data prep, the verification and control adapters, the eval and quantization pipelines), ran them on my Mac mini and drafted this report. The direction was mine. I held v1 back once it turned out "trained" but worse, pushed for the self-distillation fix and then for learned 4-bit, asked for the confirmation run on unseen problems before trusting the 4-bit verdict, and decided to send this late instead of half-checked. My rule was that a number didn't count until it showed up in a log or results file. That rule caught the tool's mistakes: it claimed Soup's 4-bit merge needs CUDA (it runs fine on Apple Silicon), its first verdict rule passed a random adapter as "trained", and its "4.5-bit mixed" quant was plain 4-bit. All the logs and results are in the repo.
