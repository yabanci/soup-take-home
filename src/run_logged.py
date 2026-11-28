import argparse
import datetime
import json
import subprocess
import threading
import time
from pathlib import Path

import psutil


def now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")


def tree_footprint(proc: psutil.Process) -> int:
    total = 0
    for p in [proc] + proc.children(recursive=True):
        try:
            total += p.memory_info().rss
        except psutil.Error:
            pass
    return total


def sampler(proc: psutil.Process, name: str, csv_path: Path, stop: threading.Event) -> None:
    new = not csv_path.exists()
    with csv_path.open("a") as fh:
        if new:
            fh.write("timestamp_utc,phase,process_tree_rss_mb,system_used_mb,swap_used_mb\n")
        while not stop.is_set():
            vm, sw = psutil.virtual_memory(), psutil.swap_memory()
            fh.write(f"{now()},{name},{tree_footprint(proc) / 2**20:.0f},"
                     f"{(vm.total - vm.available) / 2**20:.0f},{sw.used / 2**20:.0f}\n")
            fh.flush()
            stop.wait(1.0)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("cmd")
    parser.add_argument("--logs", default="logs")
    args = parser.parse_args()
    logs = Path(args.logs)
    logs.mkdir(exist_ok=True)
    start = now()
    with (logs / f"{args.name}.log").open("w") as fh:
        fh.write(f"[{start}] $ {args.cmd}\n")
        proc = subprocess.Popen(args.cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, text=True, bufsize=1, executable="/bin/bash")
        stop = threading.Event()
        thread = threading.Thread(target=sampler, args=(psutil.Process(proc.pid), args.name,
                                                        logs / "memory_samples.csv", stop), daemon=True)
        thread.start()
        for line in proc.stdout:
            stamped = f"[{now()}] {line.rstrip()}"
            fh.write(stamped + "\n")
            fh.flush()
            print(stamped, flush=True)
        code = proc.wait()
        stop.set()
        thread.join()
        fh.write(f"[{now()}] exit_code={code}\n")
    with (logs / "phases.jsonl").open("a") as ph:
        ph.write(json.dumps({"name": args.name, "start": start, "end": now(), "exit_code": code}) + "\n")
    time.sleep(0.1)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
