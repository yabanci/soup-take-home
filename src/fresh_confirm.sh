#!/usr/bin/env bash
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
WORK="$ROOT/work"
PY="$ROOT/.venv312/bin/python"
BASE=Qwen/Qwen2.5-1.5B-Instruct
R="$PY $WORK/src/run_logged.py"
cd "$WORK"

[ -s data/fresh_val.jsonl ] || $R 100_make_fresh_val "$PY $WORK/src/make_fresh_val.py --out data/fresh_val.jsonl" || exit 1
MODELS="base=$BASE base_q4g64=./base_q4 v2_fp16=./merged_distill v2_q8=./merged_distill-q8 v2_dwq_q4g32=./v2-dwq-q4g32 v3_fp16=./merged_rft v3_q8=./merged_rft-q8 v3_dwq_q4g32=./v3-dwq-q4g32"
$R 101_fresh_confirm_eval "$PY $WORK/src/quant_sweep_eval.py --reference base --eval data/fresh_val.jsonl --n 1000 --out results/fresh_confirm.json --models $MODELS"
echo FRESH_CONFIRM_DONE
