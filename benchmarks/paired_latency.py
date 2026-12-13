# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "numpy==2.5.5", "scipy==1.18.1", "xgboost==3.4.1",
# ]
# ///
"""Compare validation-selected models with one CPU caller in fresh native processes."""
import argparse
import csv
import gzip
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from latency_stats import aggregate, summarize
from pairs import digest
from report import write_report

VERSION = "3.4.1"
HEADER_SHA = "de8aa1a13341d87906e83c57adbf585c419976e513ddab7a8af7ebf61e18cab1"
CASES = {"binary": (7, 41, 42), "multiclass": (7, 41, 42), "regression": (7, 41, 2026)}
RUST = Path("target/release/examples/response")
STANDALONE = Path("target/inference/examples/response")
THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
WARMUP = 50


def build_trees(work):
    """Use the pinned wheel's library and matching upstream C API header."""
    if sys.platform not in ("darwin", "linux") or sys.byteorder != "little":
        raise RuntimeError("Native comparison requires little-endian macOS or Linux")
    package = importlib.metadata.distribution("xgboost")
    if package.version != VERSION:
        raise RuntimeError(f"Expected XGBoost {VERSION}")
    header = Path(f".deps/xgboost-{VERSION}/c_api.h")
    if not header.exists():
        header.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://raw.githubusercontent.com/dmlc/xgboost/v{VERSION}/include/xgboost/c_api.h"
        data = subprocess.check_output(["curl", "-fsSL", "--retry", "3", "--proto", "=https",
                                        "--proto-redir", "=https", url])
        if hashlib.sha256(data).hexdigest() != HEADER_SHA:
            raise ValueError("The downloaded XGBoost header did not match the pinned SHA-256")
        with header.open("xb") as out:
            out.write(data)
    if digest(header) != HEADER_SHA:
        raise ValueError(f"Unexpected SHA-256 for {header}. Check the header before retrying.")
    apple = sys.platform == "darwin"
    library = "libxgboost.dylib" if apple else "libxgboost.so"
    lib = Path(package.locate_file(f"xgboost/lib/{library}")).resolve(strict=True)
    # The wheel omits the major version in its filename. Mirror its relative
    # layout so the Linux loader can also resolve the wheel's bundled OpenMP.
    links = work / "xgboost/lib"
    links.mkdir(parents=True)
    (links / ("libxgboost.3.dylib" if apple else "libxgboost.so.3")).symlink_to(lib)
    bundled = lib.parents[2] / "xgboost.libs"
    if bundled.is_dir():
        (work / "xgboost.libs").symlink_to(bundled, target_is_directory=True)
    rpath = ("@loader_path" if apple else "$ORIGIN") + "/xgboost/lib"
    worker = work / "trees"
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O3", "-DNDEBUG", "-Wall",
                    "-Wextra", "-Werror", "-I", header.parent, "benchmarks/native/xgboost.cc",
                    lib, "-Wl,-rpath," + rpath, "-o", worker], check=True)
    return worker


def prepare(output):
    pairs = output / "pairs"
    for dataset, ext in [("iris", "csv"), ("bike", "jsonl")]:
        with (output / f"{dataset}.{ext}").open("xb") as log:
            command = ["uv", "run", "--python", "3.12", f"benchmarks/{dataset}_reference.py",
                       "--export-pairs", pairs]
            with subprocess.Popen(command, stdout=subprocess.PIPE) as proc:
                for line in proc.stdout:
                    log.write(line)
                    print(line.decode().rstrip(), flush=True)
                if proc.wait():
                    raise subprocess.CalledProcessError(proc.returncode, command)
    return pairs


def fixtures(root):
    files = ("best.safetensors", "trees.ubj", "input.f32", "TabRivet.npy", "XGBoost.npy")
    for task, seeds in CASES.items():
        for seed in seeds:
            pair = root / f"{task}-{seed}"
            meta = json.loads((pair / "pair.json").read_text())
            if (meta["task"], meta["seed"]) != (task, seed) or (
                meta["sha256"] != {f: digest(pair / f) for f in files}
            ):
                raise ValueError(f"Stale or mismatched pair in {pair}")
            yield pair, meta


def check_predictions(predictions, expected, classes):
    actual = np.asarray(predictions, dtype=np.float64).reshape(len(expected), 1 + classes)
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError("Non-finite prediction")
    if classes:
        np.testing.assert_array_equal(actual[:, 0], expected.argmax(axis=1))
        actual = actual[:, 1:]
    if actual.shape != expected.shape:
        raise ValueError("Prediction shape mismatch")
    # Batch-dependent float32 reductions can move the last few decimal places.
    np.testing.assert_allclose(actual, expected, atol=2e-6 if classes else 1e-3, rtol=0)
    return float(np.max(np.abs(actual - expected)))


def measure(command, work):
    # Peak RSS is for the entire process, including the native runtime and buffers.
    timer = Path("/usr/bin/time")
    report = work / "memory"
    if timer.exists():
        flags = "-l" if sys.platform == "darwin" else "-v"
        command = [timer, flags, "-o", report, *command]
    response = json.loads(subprocess.check_output(command))
    rss = None
    if timer.exists():
        lines = report.read_text()
        if sys.platform == "darwin":
            rss = int(re.search(r"(\d+)\s+maximum resident set size", lines)[1])
        else:
            rss = int(re.search(r"Maximum resident set size \(kbytes\):\s+(\d+)", lines)[1]) * 1024
    return response, rss


def trial(work, pair, meta, name, worker, batch, calls, repeat, raw):
    task, seed = meta["task"], meta["seed"]
    model = "XGBoost" if name == "XGBoost" else "TabRivet"
    artifact = pair / ("trees.ubj" if model == "XGBoost" else "best.safetensors")
    params = [meta["features"], meta["rows"], meta["classes"], batch, WARMUP, calls]
    response, rss = measure([worker, artifact, pair / "input.f32", *map(str, params)], work)
    if len(response["ns"]) != calls:
        raise ValueError("Incorrect sample count")
    expected = np.load(pair / f"{model}.npy", allow_pickle=False)
    error = check_predictions(response["predictions"], expected, meta["classes"])
    key = {"task": task, "seed": seed, "trial": repeat, "batch": batch, "model": name}
    raw.write(json.dumps({**key, "ns": response["ns"]}, separators=(",", ":")) + "\n")
    return {
        **key, "selected_round_or_epoch": meta[model], "warmup": WARMUP, "calls": calls,
        **summarize(response["ns"], response["wall_ns"], batch),
        "wall_ns": response["wall_ns"], "load_us": response["load_ns"] / 1000,
        "first_us": response["first_ns"] / 1000, "model_bytes": artifact.stat().st_size,
        "peak_rss_bytes": rss, "max_abs_error": error,
    }


def write_csv(file, records):
    with file.open("x", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=records[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def configuration(spec):
    try:
        batch, calls = map(int, spec.split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError("Use BATCHxCALLS, e.g. 32x5000") from None
    if not 1 <= batch <= 1024 or not 1000 <= calls <= 1_000_000:
        raise argparse.ArgumentTypeError("Use 1–1024 rows and 1000–1000000 calls")
    return batch, calls


def cpu_name():
    if sys.platform == "darwin":
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    if Path("/proc/cpuinfo").is_file():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    return platform.machine()


def run(args, work, output):
    os.environ.update({key: "1" for key in THREADS}, LC_ALL="C")
    workers = {"TabRivet": RUST, "XGBoost": build_trees(work)}
    if args.standalone:
        workers["Standalone"] = STANDALONE
    if args.previous:
        workers["Previous"] = args.previous
    pairs = list(fixtures(args.reuse or prepare(output)))
    metadata = {
        "platform": platform.platform(), "architecture": platform.machine(),
        "os": ("macOS " + platform.mac_ver()[0] if sys.platform == "darwin"
               else platform.system() + " " + platform.release()),
        "cpu": cpu_name(), "clock_resolution_ns": 1e9 * time.get_clock_info("monotonic").resolution,
        "rustc": subprocess.check_output(["rustc", "--version"], text=True).strip(),
        "compiler": subprocess.check_output([os.environ.get("CXX", "c++"), "--version"],
                                             text=True).splitlines()[0],
        "threads": 1, "xgboost": VERSION, "warmup": WARMUP,
        "trials": args.trials, "batches": args.batches, "split": "validation",
        "workers_sha256": {name: digest(worker) for name, worker in workers.items()},
        "pairs": [meta for _, meta in pairs],
    }
    (output / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    records = []
    with gzip.open(output / "samples.jsonl.gz", "wt") as raw:
        for repeat in range(1, args.trials + 1):
            for j, (batch, calls) in enumerate(args.batches):
                print(f"Trial {repeat}/{args.trials}, {batch} rows per request, {calls} calls", flush=True)
                for i, (pair, meta) in enumerate(pairs):
                    order = list(workers)
                    offset = (repeat - 1 + i + j) % len(order)
                    for name in order[offset:] + order[:offset]:
                        records.append(trial(work, pair, meta, name, workers[name], batch, calls,
                                             repeat, raw))
    summary = aggregate(records, workers)
    write_csv(output / "timings.csv", records)
    write_csv(output / "summary.csv", summary)
    write_report(output, metadata)
    print("Median across fresh processes, warm latency in microseconds per request")
    print("Task          Rows  Model           p50       p95       p99        Rows/s    RSS MiB")
    for row in summary:
        rss = row["peak_rss_bytes"]
        memory = f"{rss / 2**20:.1f}" if rss else "n/a"
        print(f"{row['task']:12} {row['batch']:5}  {row['model']:10} {row['p50_us']:8.3f} "
              f"{row['p95_us']:9.3f} {row['p99_us']:9.3f} {row['rows_per_second']:13,.0f} {memory:>10}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Fresh directory, default runs/compare.*")
    parser.add_argument("--reuse", type=Path, help="Verified pairs/ from an earlier local run")
    parser.add_argument("--previous", type=Path, help="Also measure a saved Rust response worker")
    parser.add_argument("--standalone", action="store_true", help="Include CPU inference without LibTorch")
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--batches", type=configuration, nargs="+", default=[(1, 10000)])
    args = parser.parse_args()
    if not 1 <= args.trials <= 100 or len({b for b, _ in args.batches}) != len(args.batches):
        parser.error("Use 1–100 trials and distinct batch sizes")
    if not RUST.is_file() or (args.standalone and not STANDALONE.is_file()):
        parser.error("Build the native workers with make response")
    if args.previous and not args.previous.is_file():
        parser.error("The requested previous Rust worker does not exist")
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
        output = args.output
    else:
        Path("runs").mkdir(exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix="compare.", dir="runs"))
    print(f"Saving comparison in {output}", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        run(args, Path(tmp), output)
    print(f"Open {output / 'report.html'} to explore the validated results")


if __name__ == "__main__":
    main()
