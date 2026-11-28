#!/usr/bin/env bash
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
WORK="$ROOT/work"
PY="$ROOT/.venv312/bin/python"
SOUP="$ROOT/.venv312/bin/soup"
BASE=Qwen/Qwen2.5-1.5B-Instruct
R="$PY $WORK/src/run_logged.py"
cd "$WORK"

[ -s data/train_distill.jsonl ] || $R 60_distill_data "$PY $WORK/src/distill_data.py --teacher $BASE --train data/train.jsonl --out data/train_distill.jsonl --stats results/distill_stats.json" || exit 1
[ -s logs/61_data_doctor_distill.log ] || $R 61_data_doctor_distill "$SOUP data doctor data/train_distill.jsonl --model $BASE --max-length 768"
$R 62_train_distill "$SOUP train --config soup_distill_mps.yaml --yes" || exit 1
cp "$(ls -d output_distill/checkpoint-* | sort -t- -k2 -n | tail -1)/trainer_state.json" results/trainer_state_distill.json
$R 63_merge_distill_fp16 "$SOUP merge --adapter ./output_distill --output ./merged_distill --dtype float16" || exit 1
$R 64_merge_distill_4bit_soup "$SOUP merge --adapter ./output_distill --output ./merged_distill-4bit-soup --dtype float16 --save-format 4bit"
$R 65_quantize_distill_mlx_q4 "$PY -m mlx_lm convert --hf-path ./merged_distill --mlx-path ./merged_distill-q4 -q --q-bits 4 --q-group-size 64"
$R 66_verify_distill "$PY $WORK/src/verify_mlx.py --base $BASE --base-q4 ./base_q4 --adapter ./output_distill --merged ./merged_distill --q4 ./merged_distill-q4 --eval data/eval.jsonl --out results/verify_distill_gen200.json --n-nll 200 --n-gen 200"
$R 67_verify_nf4_distill "$PY $WORK/src/verify_nf4.py --base $BASE --merged ./merged_distill --nf4 ./merged_distill-4bit-soup --out results/verify_nf4_distill.json"
$R 68_ship_distill "$SOUP ship --base $BASE --adapter ./output_distill --task-eval data/ship_tasks.jsonl --output results/ship_distill.json"
$R 69_generate_nf4_distill "$PY $WORK/src/verify_nf4_behaviour.py --base $BASE --nf4 ./merged_distill-4bit-soup --eval data/eval.jsonl --n 0 --n-gen 50 --models merged_nf4_soup --out results/verify_nf4_distill_generation.json"
echo DISTILL_PIPELINE_DONE
