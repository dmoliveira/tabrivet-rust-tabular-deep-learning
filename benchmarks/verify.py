"""Recompute summaries from a saved comparison or the checked-in process records."""
import argparse
import csv
import gzip
import itertools
import json
import math
from pathlib import Path

from latency_stats import aggregate, summarize

IDENTITY = ("task", "seed", "trial", "batch", "model")


def read_csv(file):
    with file.open(newline="") as f:
        return [{key: value if key in ("task", "model") else json.loads(value or "null")
                 for key, value in record.items()} for record in csv.DictReader(f)]


def verify_processes(meta, records):
    workers = set(meta["workers_sha256"])
    pairs = {(p["task"], p["seed"]): p for p in meta["pairs"]}
    batches = dict(meta["batches"])
    required = set(itertools.product(pairs, range(1, meta["trials"] + 1), batches, workers))
    if meta["split"] != "validation" or len(pairs) != len(meta["pairs"]):
        raise ValueError("Expect distinct validation pairs")
    for record in records:
        task, seed, trial, batch, model = (record[k] for k in IDENTITY)
        key = ((task, seed), trial, batch, model)
        if key not in required:
            raise ValueError(f"Duplicate or unexpected process {key}")
        required.remove(key)
        pair = pairs[task, seed]
        selected = pair["XGBoost" if model == "XGBoost" else "TabRivet"]
        tolerance = 2e-6 if pair["classes"] else 1e-3
        if (record["selected_round_or_epoch"] != selected or record["calls"] != batches[batch]
                or record["warmup"] != meta["warmup"] or not 0 <= record["max_abs_error"] <= tolerance):
            raise ValueError(f"Mismatched prediction, fit or call count for {key}")
        fields = ["p50_us", "p90_us", "p95_us", "p99_us"]
        if record["calls"] >= 10000:
            fields.append("p999_us")
        times = [record[k] for k in fields + ["max_us"]]
        if not all(math.isfinite(t) and t >= 0 for t in times) or times != sorted(times):
            raise ValueError(f"Invalid percentiles for {key}")
        for field, rows in [("calls_per_second", 1), ("rows_per_second", batch)]:
            if record[field] != round(rows * record["calls"] * 1e9 / record["wall_ns"], 2):
                raise ValueError(f"Invalid {field} for {key}")
    if required:
        raise ValueError(f"Missing {len(required)} processes")
    return aggregate(records, workers)


def verify_samples(path, records):
    with gzip.open(path, "rt") as samples:
        for record, line in zip(records, samples, strict=True):
            raw = json.loads(line)
            if len(raw["ns"]) != record["calls"] or any(raw[k] != record[k] for k in IDENTITY):
                raise ValueError("Raw sample count or process identity changed")
            stats = summarize(raw["ns"], record["wall_ns"], record["batch"])
            if any(record[k] != v for k, v in stats.items()):
                raise ValueError("Raw timings disagree with the saved measurements")


def verify_memory(meta, memory):
    """The capped Linux run must use the same regression models and inputs."""
    pairs = {p["seed"]: p["sha256"] for p in meta["pairs"] if p["task"] == "regression"}
    artifacts = {"Standalone": "best.safetensors", "XGBoost": "trees.ubj"}
    required = set(itertools.product(pairs, artifacts))
    if (not required or memory["split"] != "validation" or memory["xgboost"] != meta["xgboost"]
            or memory["cpus"] != 1 or memory["memory_limit_bytes"] != 64 * 2**20
            or memory["swap_bytes"] != 0 or memory["batch"] != 512 or memory["calls"] != 2000
            or memory["warmup"] != meta["warmup"]):
        raise ValueError("Unexpected capped inference settings")
    for record in memory["results"]:
        seed, model = key = (record["seed"], record["model"])
        if key not in required:
            raise ValueError(f"Duplicate or unexpected memory result for {key}")
        required.remove(key)
        events = record["memory_events"]
        if (record["model_sha256"] != pairs[seed][artifacts[model]]
                or record["input_sha256"] != pairs[seed]["input.f32"]
                or not 0 <= record["max_abs_error"] <= 1e-3
                or not 0 < record["peak_cgroup_bytes"] <= memory["memory_limit_bytes"]
                or events["oom"] or events["oom_kill"]):
            raise ValueError(f"Mismatched or failed memory result for {key}")
    if required:
        raise ValueError(f"Missing {len(required)} memory results")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", nargs="?", type=Path, help="Run folder or checked-in manifest file")
    run = parser.parse_args().run
    if run is None:
        run = max((Path(__file__).parent / "results").glob("response-*.json"))
    if run.is_dir():
        manifest, timings, summary = (run / name for name in ("manifest.json", "timings.csv", "summary.csv"))
    else:
        manifest, timings = run, run.with_suffix(".csv")
        summary = run.with_name(run.stem + "-summary.csv")
    records = read_csv(timings)
    meta = json.loads(manifest.read_text())
    if verify_processes(meta, records) != read_csv(summary):
        raise ValueError("Summary does not reproduce from process records")
    if run.is_dir():
        verify_samples(run / "samples.jsonl.gz", records)
    elif manifest.name.startswith("response-"):
        memory = manifest.with_name(manifest.name.replace("response-", "limited-inference-", 1))
        if memory.exists():
            verify_memory(meta, json.loads(memory.read_text()))
            print(f"Verified paired Linux memory results in {memory.name}")
    calls = sum(r["calls"] for r in records)
    rows = sum(r["calls"] * r["batch"] for r in records)
    print(f"Verified {len(records):,} processes reporting {calls:,} timed calls and {rows:,} rows")


if __name__ == "__main__":
    main()
