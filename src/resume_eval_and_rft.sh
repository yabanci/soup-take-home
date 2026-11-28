#!/usr/bin/env bash
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
WORK="$ROOT/work"
PY="$ROOT/.venv312/bin/python"
BASE=Qwen/Qwen2.5-1.5B-Instruct
R="$PY $WORK/src/run_logged.py"
cd "$WORK"

MODELS="base=$BASE base_q4g64=./base_q4 v1_fp16=./merged v1_q4g64=./merged-q4 v2_fp16=./merged_distill v2_q8=./merged_distill-q8 v2_q4g64=./merged_distill-q4 v2_dwq_q4g32=./v2-dwq-q4g32 v2_awq_q4g64=./v2-awq-q4g64 v2_dyn_4p5=./v2-dyn-4p5"
$R 86_full_test_eval_resumable "$PY $WORK/src/quant_sweep_eval.py --reference base --eval data_full/eval.jsonl --n 1319 --out results/full_test_eval.json --models $MODELS"
bash "$WORK/src/rft_pipeline.sh"
