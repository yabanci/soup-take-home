#!/usr/bin/env bash
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
WORK="$ROOT/work"
BIN="$ROOT/.venv312/bin"
PY="$BIN/python"
SOUP="$BIN/soup"
BASE=Qwen/Qwen2.5-1.5B-Instruct
R="$PY $WORK/src/run_logged.py"
cd "$WORK"

while pgrep -f "src/quant_v3.sh" >/dev/null; do sleep 60; done

$R 90_rft_data "$PY $WORK/src/rft_data.py --teacher $BASE --train data/train.jsonl --greedy data/train_distill.jsonl --out data/train_rft.jsonl --stats results/rft_stats.json" || exit 1
$R 91_train_rft "$SOUP train --config soup_rft_mps.yaml --yes" || exit 1
cp "$(ls -d output_rft/checkpoint-* | sort -t- -k2 -n | tail -1)/trainer_state.json" results/trainer_state_rft.json
$R 92_merge_rft_fp16 "$SOUP merge --adapter ./output_rft --output ./merged_rft --dtype float16" || exit 1
$R 93_quantize_rft_q8 "$PY -m mlx_lm convert --hf-path ./merged_rft --mlx-path ./merged_rft-q8 -q --q-bits 8 --q-group-size 64"
$R 94_quantize_rft_q4g64 "$PY -m mlx_lm convert --hf-path ./merged_rft --mlx-path ./merged_rft-q4 -q --q-bits 4 --q-group-size 64"
mkdir -p dwq_calib_rft && cp data/train_rft.jsonl dwq_calib_rft/train.jsonl
$R 95_dwq_rft_q4g32 "$BIN/mlx_lm.dwq --model ./merged_rft --mlx-path ./v3-dwq-q4g32 --bits 4 --group-size 32 --data-path ./dwq_calib_rft --num-samples 1024 --max-seq-length 640 --batch-size 4 --grad-checkpoint"
$R 96_dwq_rft_q4g64 "$BIN/mlx_lm.dwq --model ./merged_rft --mlx-path ./v3-dwq-q4g64 --bits 4 --group-size 64 --data-path ./dwq_calib_rft --num-samples 1024 --max-seq-length 640 --batch-size 4 --grad-checkpoint"

MODELS="base=$BASE v2_fp16=./merged_distill v3_fp16=./merged_rft v3_q8=./merged_rft-q8 v3_q4g64=./merged_rft-q4"
for candidate in v3-dwq-q4g32 v3-dwq-q4g64; do
  [ -f "$candidate/config.json" ] && MODELS="$MODELS ${candidate//-/_}=./$candidate"
done
$R 97_full_test_eval_v3 "$PY $WORK/src/quant_sweep_eval.py --reference base --eval data_full/eval.jsonl --n 1319 --out results/full_test_eval_v3.json --models $MODELS"
echo RFT_PIPELINE_DONE
