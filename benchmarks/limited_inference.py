# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "scipy==1.18.1", "xgboost==3.4.1"]
# ///
"""Check standalone Rust and XGBoost in separate one-core, 64 MiB Linux containers."""
import argparse
import json
import os
import platform
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from paired_latency import (
    STANDALONE,
    VERSION,
    WARMUP,
    build_trees,
    check_predictions,
    fixtures,
)
from pairs import digest

IMAGE = "rust@sha256:e7e97f5b70b6b2ddad4aa07a235d2cf56863618ea254483aebf9e93fbac6f3bc"
BATCH = 512
CALLS = 2000
CHECK = """
test "$(cat /sys/fs/cgroup/memory.max)" = 67108864
test "$(cat /sys/fs/cgroup/memory.swap.max)" = 0
read quota period < /sys/fs/cgroup/cpu.max
test "$quota" = "$period"
"$@"
cat /sys/fs/cgroup/memory.peak >&2
cat /sys/fs/cgroup/memory.events >&2
"""


def mount(source, target):
    return ["--mount", f"type=bind,src={source.resolve(strict=True)},dst={target},readonly"]


def measure(pair, meta, name, worker):
    tree = name == "XGBoost"
    model = "trees.ubj" if tree else "best.safetensors"
    bindings = mount(worker, "/bench/predict") + mount(pair, "/pair")
    if tree:
        for path in ["xgboost/lib/libxgboost.so.3", "xgboost.libs"]:
            bindings += mount(worker.parent / path, "/bench/" + path)
    command = [
        "docker", "run", "--rm", "--platform", "linux/amd64", "--network", "none",
        "--read-only", "--memory", "64m", "--memory-swap", "64m", "--cpus", "1",
        "--user", f"{os.getuid()}:{os.getgid()}", "--cap-drop", "ALL",
        "--security-opt=no-new-privileges", "-e", "OMP_NUM_THREADS=1", *bindings,
        IMAGE, "sh", "-ceu", CHECK, "measure", "/bench/predict", f"/pair/{model}",
        "/pair/input.f32", str(meta["features"]), str(meta["rows"]), "0",
        str(BATCH), str(WARMUP), str(CALLS),
    ]
    result = subprocess.run(command, check=False, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(f"{name} container failed with {result.returncode}\n{result.stderr}")
    report = json.loads(result.stdout)
    if len(report["ns"]) != CALLS:
        raise ValueError("Incomplete timed loop")
    reference = np.load(pair / ("XGBoost.npy" if tree else "TabRivet.npy"), allow_pickle=False)
    delta = check_predictions(report["predictions"], reference, 0)
    # Docker may print pull messages before the worker starts.
    lines = result.stderr.splitlines()
    start = next(i for i, line in enumerate(lines) if line.isdecimal())
    peak = int(lines[start])
    events = {k: int(v) for k, v in (line.split() for line in lines[start+1:])}
    if events["oom"] or events["oom_kill"]:
        raise ValueError("Container exhausted its memory budget")
    return {"seed": meta["seed"], "model": name, "peak_cgroup_bytes": peak,
            "model_sha256": meta["sha256"][model], "input_sha256": meta["sha256"]["input.f32"],
            "memory_events": events, "max_abs_error": delta}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path, help="The pairs/ directory produced by make compare")
    parser.add_argument("--prebuilt", type=Path, help="Directory with Linux x86-64 workers and wheel libraries")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        if args.prebuilt:
            workers = {"Standalone": args.prebuilt / "response", "XGBoost": args.prebuilt / "trees"}
        elif platform.system() == "Linux" and platform.machine() == "x86_64":
            workers = {"Standalone": STANDALONE, "XGBoost": build_trees(Path(tmp))}
        else:
            parser.error("Run on x86-64 Linux or supply Linux workers with --prebuilt")
        records = [measure(pair, meta, name, worker)
                   for pair, meta in fixtures(args.pairs) if meta["task"] == "regression"
                   for name, worker in workers.items()]
        print(json.dumps({
            "host": platform.platform(), "image": IMAGE, "platform": "linux/amd64",
            "memory_limit_bytes": 64 * 2**20, "swap_bytes": 0, "cpus": 1,
            "dataset": "Bike Sharing", "split": "validation", "xgboost": VERSION,
            "batch": BATCH, "calls": CALLS, "warmup": WARMUP,
            "workers_sha256": {name: digest(path) for name, path in workers.items()},
            "results": records,
        }, indent=2))


if __name__ == "__main__":
    main()
