# Soup take-home: should this 4-bit model ship?

My take-home for the [Soup](https://trysoup.dev) AI Engineer internship. The brief: LoRA-tune a model of 3B or smaller, merge it, quantize it to 4-bit, and make a SHIP / DON'T SHIP call. A falling loss doesn't count as evidence.

**The report is [`report/REPORT.pdf`](report/REPORT.pdf)** (2 pages). Everything below is supporting material.

## What happened, briefly

Qwen2.5-1.5B-Instruct on GSM8K, trained with Soup 0.72.4, all on an Apple Silicon Mac mini (no T4, so no `nvidia-smi`; a 1 Hz memory log is included instead). Accuracy is measured on the full GSM8K test set (1,319 problems) with exact McNemar tests against the base model.

| | Final answer correct | Memory |
|---|---|---|
| base | 71.5% (naive 4-bit: 64.8%) | 4.1 GB |
| v1: trained on GSM8K answers | 60.7%, worse (p = 2e-13) | |
| v2: trained on its own correct answers | 74.1%, better (p = 0.02) | 4.1 GB |
| v2 at 8-bit | 73.6% | 2.7 GB |
| **v3 + DWQ 4-bit** | **70.5%**, not significantly worse (p = 0.45) | **2.0 GB** |

- v1 trained fine, by every weight and NLL check, and still got worse: it learned GSM8K's short answer style.
- Training on the base model's own correct solutions fixed that.
- Naive 4-bit costs about 6–11 points; learned quantization (DWQ) gets most of it back.
- The 4-bit choice was confirmed on 1,000 unused GSM8K train problems (81.4% vs 83.4% base, p = 0.14).

The report also lists the silent failures I hit, where every step exits 0 but the result is wrong. Among them: Soup's validation split is never evaluated, pre-flight underestimates memory by 4–7×, `soup quantize` doesn't quantize, and DWQ at group size 64 saves a NaN model.

## Layout

```
report/            REPORT.pdf + REPORT.md (the report), build_pdf.sh
src/               everything that ran
  prep_data.py             GSM8K split (1,500 train / 1,319 test, 0 overlap)
  verify.py, verify_mlx.py part-2 check: weights, quantization survival, NLL vs controls
  verify_nf4*.py           the same for Soup's own NF4 artifact
  make_null_adapters.py    zero-B and norm-matched random-B control adapters
  distill_data.py          v2 data: base model's own correct greedy solutions
  rft_data.py              v3 data: plus sampled correct solutions
  quant_sweep_eval.py      batched eval + McNemar; resumable
  *.sh                     the pipelines, in the order they ran
configs/           Soup configs for v1 / v2 / v3 (copy next to the data before training)
submission/
  logs/            raw timestamped logs of every step, failed and killed runs included
  results/         JSON results with per-problem correctness
  data/            generated training sets and the fresh confirmation set
soup_take_home.ipynb   Colab T4 version of the v1 pipeline (written, not run)
```

Log files are numbered in pipeline order. Home-directory paths and the machine's username were replaced; nothing else in the logs was edited.

## Reproducing

Python 3.12, `pip install "soup-cli[train]==0.72.4" mlx-lm`, Apple Silicon with 24 GB. From a work directory next to `src/`:

```bash
python src/prep_data.py --out data
soup train --config soup_main_mps.yaml --yes   # v1
bash src/post_train.sh                         # merge, 4-bit, verification, controls
bash src/distill_pipeline.sh                   # v2
bash src/rft_pipeline.sh                       # v3
bash src/quant_v3.sh                           # learned 4-bit + full-test eval
```

Training takes about 20 minutes per version on an M-series Mac mini; a full-test eval of one model takes 5–8 minutes.
