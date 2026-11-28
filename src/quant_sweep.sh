#!/usr/bin/env bash
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
WORK="$ROOT/work"
PY="$ROOT/.venv312/bin/python"
BASE=Qwen/Qwen2.5-1.5B-Instruct
R="$PY $WORK/src/run_logged.py"
cd "$WORK"

$R 70_quantize_distill_q8 "$PY -m mlx_lm convert --hf-path ./merged_distill --mlx-path ./merged_distill-q8 -q --q-bits 8 --q-group-size 64" || exit 1
$R 71_quantize_distill_q4g32 "$PY -m mlx_lm convert --hf-path ./merged_distill --mlx-path ./merged_distill-q4g32 -q --q-bits 4 --q-group-size 32" || exit 1
$R 72_quant_sweep_eval "$PY $WORK/src/quant_sweep_eval.py --reference base --eval data/eval.jsonl --n 200 --out results/quant_sweep.json --models base=$BASE base_q4g64=./base_q4 v2_fp16=./merged_distill v2_q8=./merged_distill-q8 v2_q4g32=./merged_distill-q4g32 v2_q4g64=./merged_distill-q4"
echo QUANT_SWEEP_DONE
