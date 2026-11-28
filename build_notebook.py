import json
from pathlib import Path

ROOT = Path(__file__).parent
SCRIPTS = ["prep_data.py", "mem_budget.py", "silent_probe.py", "verify.py", "phase_peaks.py"]

SETUP = r'''
!nvidia-smi
!pip -q install "soup-cli[train]==0.72.4" "bitsandbytes>=0.45" 2>&1 | tail -3
!soup --version
'''

RUNNER = r'''
import json, os, subprocess, time, datetime
os.makedirs("logs", exist_ok=True); os.makedirs("results", exist_ok=True); os.makedirs("src", exist_ok=True)
BASE = "Qwen/Qwen2.5-1.5B-Instruct"

if not os.path.exists("logs/nvidia_smi.pid"):
    p = subprocess.Popen("nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu,memory.total "
                         "--format=csv,nounits -l 1 > logs/nvidia_smi.csv", shell=True)
    open("logs/nvidia_smi.pid", "w").write(str(p.pid))

def now():
    return datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%S")

def run(name, cmd):
    start = now()
    with open(f"logs/{name}.log", "w") as fh:
        fh.write(f"[{start}] $ {cmd}\n")
        proc = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, text=True, bufsize=1, executable="/bin/bash")
        for line in proc.stdout:
            stamped = f"[{now()}] {line.rstrip()}"
            fh.write(stamped + "\n"); fh.flush(); print(stamped)
        code = proc.wait()
        fh.write(f"[{now()}] exit_code={code}\n")
    end = now()
    with open("logs/phases.jsonl", "a") as ph:
        ph.write(json.dumps({"name": name, "start": start, "end": end, "exit_code": code}) + "\n")
    with open("logs/nvidia_smi_snapshots.txt", "a") as snap:
        snap.write(f"\n===== after {name} ({end} UTC, exit {code}) =====\n")
        snap.write(subprocess.run("nvidia-smi", shell=True, capture_output=True, text=True).stdout)
    print(f"--> {name}: exit {code}, {start} .. {end}")
    return code
'''

PREP = r'''
run("00_prep_data", "python src/prep_data.py --out data --n-train 1500 --n-eval 200")
run("01_data_doctor", f"soup data doctor data/train.jsonl --model {BASE} --max-length 512 --show-mask 1 --output results/data_doctor.json")
run("02_silent_probe", f"python src/silent_probe.py --model {BASE} --batch-size 4 --max-length 512 --out results/silent_probe.json")
run("03_mem_budget", f"python src/mem_budget.py --model {BASE} --train data/train.jsonl --batch-size 4 --max-length 512 --lora-r 16 --out results/mem_budget.json")
'''

CONFIG_MAIN = r'''
MAIN_YAML = """
base: Qwen/Qwen2.5-1.5B-Instruct
task: sft
data:
  train: ./data/train.jsonl
  format: chatml
  val_split: 0.05
  max_length: 512
training:
  epochs: 2
  lr: 2.0e-4
  batch_size: 4
  gradient_accumulation_steps: 4
  warmup_ratio: 0.05
  lora:
    r: 16
    alpha: 32
    dropout: 0.05
    target_modules: [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]
  quantization: none
  gradient_checkpointing: true
  auto_mixed_precision: true
  logging_steps: 5
  save_steps: 10000
output: ./output
"""
open("soup_main.yaml", "w").write(MAIN_YAML)
run("10_train_main", "soup train --config soup_main.yaml --yes")
'''

EXPORT_MAIN = r'''
run("20_merge_fp16", "soup merge --adapter ./output --output ./merged --dtype float16")
run("21_merge_4bit", "soup merge --adapter ./output --output ./merged-4bit --dtype float16 --save-format 4bit")
run("22_artifact_files", "ls -la output merged merged-4bit && du -sh output merged merged-4bit && "
    "diff <(python -c \"import json;print(json.dumps(json.load(open('merged/generation_config.json')),indent=1,sort_keys=True))\") "
    "<(python -c \"import json;print(json.dumps(json.load(open('merged-4bit/generation_config.json')),indent=1,sort_keys=True))\"); "
    "cat merged-4bit/config.json")
'''

VERIFY_MAIN = r'''
run("30_verify_main", f"python src/verify.py --base {BASE} --adapter ./output --merged ./merged --q4 ./merged-4bit "
    "--eval data/eval.jsonl --out results/verify_main.json --n-nll 200 --n-gen 100")
'''

SHIP = r'''
run("40_ship_adapter", f"soup ship --base {BASE} --adapter ./output --task-eval data/ship_tasks.jsonl --output results/ship_adapter.json")
run("41_ship_q4", f"soup ship --base {BASE} --tuned ./merged-4bit --task-eval data/ship_tasks.jsonl --output results/ship_q4.json")
'''

CONTROL = r'''
RUN_CONTROL = True
CONTROL_YAML = """
base: Qwen/Qwen2.5-1.5B-Instruct
task: sft
data:
  train: ./data/train.jsonl
  format: chatml
  val_split: 0.05
  max_length: 512
training:
  epochs: 1
  batch_size: 4
  gradient_checkpointing: true
  auto_mixed_precision: true
  quantization: none
  logging_steps: 5
  save_steps: 10000
output: ./output_ctrl
"""
if RUN_CONTROL:
    open("soup_control.yaml", "w").write(CONTROL_YAML)
    run("50_train_control_soup_defaults", "soup train --config soup_control.yaml --yes")
    run("51_merge_control_fp16", "soup merge --adapter ./output_ctrl --output ./merged_ctrl --dtype float16")
    run("52_merge_control_4bit", "soup merge --adapter ./output_ctrl --output ./merged_ctrl-4bit --dtype float16 --save-format 4bit")
    run("53_verify_control", f"python src/verify.py --base {BASE} --adapter ./output_ctrl --merged ./merged_ctrl "
        "--q4 ./merged_ctrl-4bit --eval data/eval.jsonl --out results/verify_control.json --n-nll 200 --n-gen 50")
'''

COLLECT = r'''
import shutil, glob
subprocess.run(f"kill $(cat logs/nvidia_smi.pid)", shell=True)
run("90_phase_peaks", "python src/phase_peaks.py --nvsmi logs/nvidia_smi.csv --phases logs/phases.jsonl --out results/phase_peaks.json")
subprocess.run("pip freeze > results/pip_freeze.txt", shell=True)
for d in ("output", "output_ctrl"):
    for f in ("trainer_state.json", "adapter_config.json", "README.md"):
        for src in glob.glob(f"{d}/**/{f}", recursive=True):
            dst = "results/" + src.replace("/", "__")
            shutil.copy(src, dst)
'''

ZIP = r'''
import zipfile
with zipfile.ZipFile("soup_take_home_results.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for folder in ("logs", "results", "src", "data"):
        for path in glob.glob(f"{folder}/**", recursive=True):
            if os.path.isfile(path):
                z.write(path)
    for f in ("soup_main.yaml", "soup_control.yaml"):
        if os.path.exists(f):
            z.write(f)
print(os.path.getsize("soup_take_home_results.zip") / 1e6, "MB")
from google.colab import files
files.download("soup_take_home_results.zip")
'''


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip().splitlines(keepends=True)}


def main() -> None:
    cells = [
        md("# Soup take-home: LoRA → merge → 4-bit → SHIP / DON'T SHIP\n"
           "Runtime → Change runtime type → **T4 GPU**, then Runtime → **Run all**. "
           "The last cell downloads `soup_take_home_results.zip` (logs, nvidia-smi, verification JSON)."),
        code(SETUP),
        code(RUNNER),
    ]
    for script in SCRIPTS:
        cells.append(code(f"%%writefile src/{script}\n" + (ROOT / "src" / script).read_text()))
    cells += [
        md("## Data, Soup data doctor, environment probe, memory budget (before training)"), code(PREP),
        md("## Main run: LoRA r=16 on all linear layers, lr 2e-4, 2 epochs"), code(CONFIG_MAIN),
        md("## Merge (fp16) and 4-bit export via Soup"), code(EXPORT_MAIN),
        md("## Part 2: verification (base vs merged vs 4-bit, plus quantized-base control)"), code(VERIFY_MAIN),
        md("## Soup's own verdict (`soup ship`) on the adapter and on the shipped 4-bit artifact"), code(SHIP),
        md("## Control: Soup default hyperparameters (lr 2e-5, r=64, alpha=16, q/v only), 1 epoch"), code(CONTROL),
        md("## Collect"), code(COLLECT), code(ZIP),
    ]
    nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4"},
                                       "kernelspec": {"name": "python3", "display_name": "Python 3"}},
          "nbformat": 4, "nbformat_minor": 5}
    (ROOT / "soup_take_home.ipynb").write_text(json.dumps(nb, indent=1))
    print("wrote soup_take_home.ipynb with", len(cells), "cells")


if __name__ == "__main__":
    main()
