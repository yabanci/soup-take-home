#!/usr/bin/env bash
set -u
PY=../.venv312/bin/python
SOUP=../.venv312/bin/soup
BASE=Qwen/Qwen2.5-1.5B-Instruct
R="$PY src/run_logged.py"

RUN_ID=$(grep -o "run_[0-9_a-f]*" logs/10_train_main.log | head -1)
$R 11_soup_runs_show "$SOUP runs show $RUN_ID"
$PY -c "
import sqlite3, json, os
con = sqlite3.connect(os.path.expanduser('~/.soup/experiments.db'))
tables = [r[0] for r in con.execute(\"select name from sqlite_master where type='table'\")]
out = {}
for t in tables:
    cols = [c[1] for c in con.execute(f'pragma table_info({t})')]
    if 'run_id' in cols:
        out[t] = [dict(zip(cols, r)) for r in con.execute(f'select * from {t} where run_id=?', ('$RUN_ID',))]
json.dump(out, open('results/soup_tracker_main.json', 'w'), indent=1, default=str)
print({k: len(v) for k, v in out.items()})
"
$R 20_merge_fp16 "$SOUP merge --adapter ./output --output ./merged --dtype float16"
$R 21_merge_4bit_soup "$SOUP merge --adapter ./output --output ./merged-4bit-soup --dtype float16 --save-format 4bit"
[ -d base_q4 ] || $R 15_base_q4_convert "$PY -m mlx_lm convert --hf-path $BASE --mlx-path base_q4 -q --q-bits 4 --q-group-size 64"
$R 22_quantize_mlx_q4 "$PY -m mlx_lm convert --hf-path ./merged --mlx-path ./merged-q4 -q --q-bits 4 --q-group-size 64"
$R 23_artifact_files "ls -la output merged merged-q4 base_q4; du -sh output merged merged-q4 base_q4; cat merged-q4/config.json | head -40"
$R 02_silent_probe "$PY src/silent_probe.py --model $BASE --batch-size 4 --max-length 512 --out results/silent_probe.json"
$R 30_verify_main "$PY src/verify_mlx.py --base $BASE --base-q4 ./base_q4 --adapter ./output --merged ./merged --q4 ./merged-q4 --eval data/eval.jsonl --out results/verify_main.json --n-nll 200 --n-gen 50"
$R 31_verify_nf4_soup "$PY src/verify_nf4.py --base $BASE --merged ./merged --nf4 ./merged-4bit-soup --out results/verify_nf4_soup.json"
$R 32_verify_nf4_behaviour "$PY src/verify_nf4_behaviour.py --base $BASE --nf4 ./merged-4bit-soup --eval data/eval.jsonl --n 200 --out results/verify_nf4_behaviour.json"
$R 33_generate_nf4 "$PY src/verify_nf4_behaviour.py --base $BASE --nf4 ./merged-4bit-soup --eval data/eval.jsonl --n 0 --n-gen 50 --out results/verify_nf4_generation.json"
$R 34_verify_main_gen200 "$PY src/verify_mlx.py --base $BASE --base-q4 ./base_q4 --adapter ./output --merged ./merged --q4 ./merged-q4 --eval data/eval.jsonl --out results/verify_main_gen200.json --n-nll 200 --n-gen 200"
$R 40_make_null_adapters "$PY src/make_null_adapters.py --adapter ./output --zero-out ./ctrl_zero --noise-out ./ctrl_noise"
for C in zero noise; do
  $R 41_merge_ctrl_$C "$SOUP merge --adapter ./ctrl_$C --output ./merged_ctrl_$C --dtype float16"
  $R 42_q4_ctrl_$C "$PY -m mlx_lm convert --hf-path ./merged_ctrl_$C --mlx-path ./merged_ctrl_$C-q4 -q --q-bits 4 --q-group-size 64"
  $R 43_verify_ctrl_$C "$PY src/verify_mlx.py --base $BASE --base-q4 ./base_q4 --adapter ./ctrl_$C --merged ./merged_ctrl_$C --q4 ./merged_ctrl_$C-q4 --eval data/eval.jsonl --out results/verify_ctrl_$C.json --n-nll 100 --n-gen 20"
done
$R 44_rescore_verdict "$PY src/rescore_verdict.py results/verify_main.json results/verify_ctrl_zero.json results/verify_ctrl_noise.json"
$R 50_ship_adapter "$SOUP ship --base $BASE --adapter ./output --task-eval data/ship_tasks.jsonl --output results/ship_adapter.json"
$PY -m pip freeze > results/pip_freeze.txt 2>/dev/null || ../.venv312/bin/python -c "import importlib.metadata as m;print('\n'.join(f'{d.name}=={d.version}' for d in m.distributions()))" > results/pip_freeze.txt
cp "$(ls -d output/checkpoint-* | sort -t- -k2 -n | tail -1)/trainer_state.json" results/trainer_state_main.json
echo POST_TRAIN_DONE
