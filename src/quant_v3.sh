#!/usr/bin/env bash
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
WORK="$ROOT/work"
BIN="$ROOT/.venv312/bin"
PY="$BIN/python"
BASE=Qwen/Qwen2.5-1.5B-Instruct
R="$PY $WORK/src/run_logged.py"
cd "$WORK"

[ -s data_full/eval.jsonl ] || $R 80_prep_full_test "$PY $WORK/src/prep_data.py --out data_full --n-eval 1319" || exit 1
mkdir -p dwq_calib && cp data/train_distill.jsonl dwq_calib/train.jsonl

$R 81_dwq_q4g32 "$BIN/mlx_lm.dwq --model ./merged_distill --mlx-path ./v2-dwq-q4g32 --bits 4 --group-size 32 --data-path ./dwq_calib --num-samples 1024 --max-seq-length 640 --batch-size 4 --grad-checkpoint"
$R 82_dwq_q4g64 "$BIN/mlx_lm.dwq --model ./merged_distill --mlx-path ./v2-dwq-q4g64 --bits 4 --group-size 64 --data-path ./dwq_calib --num-samples 1024 --max-seq-length 640 --batch-size 4 --grad-checkpoint"
$R 83_awq_q4g64 "$BIN/mlx_lm.awq --model ./merged_distill --mlx-path ./v2-awq-q4g64 --bits 4 --group-size 64"
$R 84_dynamic_q4q5 "$BIN/mlx_lm.dynamic_quant --model ./merged_distill --mlx-path ./v2-dyn-4p5 --target-bpw 4.5"

MODELS="base=$BASE base_q4g64=./base_q4 v1_fp16=./merged v1_q4g64=./merged-q4 v2_fp16=./merged_distill v2_q8=./merged_distill-q8 v2_q4g64=./merged_distill-q4"
for candidate in v2-dwq-q4g32 v2-dwq-q4g64 v2-awq-q4g64 v2-dyn-4p5; do
  [ -f "$candidate/config.json" ] && MODELS="$MODELS ${candidate//-/_}=./$candidate"
done
$R 85_full_test_eval "$PY $WORK/src/quant_sweep_eval.py --reference base --eval data_full/eval.jsonl --n 1319 --out results/full_test_eval.json --models $MODELS"
echo QUANT_V3_DONE
