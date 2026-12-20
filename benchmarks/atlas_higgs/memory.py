"""Replay the bounded HIGGS handoff, or check its aggregate without the dataset."""
import argparse
from datetime import datetime, timedelta, timezone
import math
import os
from pathlib import Path
from shutil import disk_usage
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bench_atlas"))
from atlas_paths import resolve
from companions import check_higgs
from cycle import THREADS, command, run_job, write
from cycle_guard import MIB, pressure
from cycle_records import check_fields
from evidence import check, read, sha, valid_sha

PASS = HERE.parent / "bench_atlas/cycles/001.json"
OLD = "b5172f1a13940b4b26d4eb8a1a9ad16554e7a3cf9797dd20d409dc5c7d7c23b5"
DECODED = "17d6eb73fc14d4b5841789e9a6883fa4cb9a6236b9744016722cab03b7576a82"
JOBS = ("decode", "pilot", "dense")
WORKERS = ("cli", "previous_cli", "atlas_native", "atlas_higgs", "3.4.1")
DRIVERS = {
    "check_decode.py": "f8914a90e5ed41172bc06375ad25b2d7b4e8513349386c7a925b44c3b6b4756d",
    "evaluate.py": "cdfce133638f57796515ead1e5925898a210e4b7ffdbc0ef1ec6f32fd9996a5c",
    "dense.py": "91c957fb401be75824f9c75f245997c9e3b79d60aff9a75e6bd082441b4f8877",
}


def pack(folders, workers, drivers):
    dense = folders["dense"]
    sizes = {}
    for line in (dense / "stdout").read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[0] in ("fit", "valid", "test"):
            sizes[parts[0]] = [int(x) for x in parts[1:]]
    result = dict(protocol=sha(HERE / "memory.md"), baseline=sha(PASS), workers=workers,
                  drivers=drivers, original=OLD, csv=sizes,
                  processes={k: read(folders[k] / "process.json") for k in JOBS},
                  decode=read(folders["decode"] / "stdout"), pilot=read(folders["pilot"] / "stdout"),
                  dense=read(dense / "work/dense.json"))
    verify(result)
    return result


def collect(args):
    from importlib.util import find_spec

    check(__debug__ and args.original and args.previous, "need the old driver and previous release")
    check(sha(args.original) == OLD and not any(k.startswith("Malloc") for k in os.environ),
          "expected original decoder and standard allocator")
    root = args.collect
    root.mkdir(mode=0o700)
    env = dict(os.environ, **dict.fromkeys(THREADS, "1"), ATLAS_XGBOOST_VERSION="3.4.1")
    release = Path(env["ATLAS_BIN"]).resolve()
    paths = (release / "tabrivet", args.previous / "tabrivet", release / "examples/atlas_native",
             release / "examples/atlas_higgs", Path(env["ATLAS_XGBOOST"]))
    spec = find_spec("xgboost")
    check(spec and spec.origin, "install the pinned XGBoost package")
    package = Path(spec.origin).parent
    check(paths[-1].samefile(package / "lib" / paths[-1].name), "different XGBoost installations")
    workers = dict(zip(WORKERS, map(sha, paths), strict=True))
    drivers = {k: sha(HERE / k) for k in DRIVERS}
    config = SimpleNamespace(atlas=args.atlas, previous=args.previous, old_xgb=None, xgb=None,
                             timeout=1800, rss_mib=4608, reserve_mib=1024)
    folders = {k: root / k for k in JOBS}
    for name, scratch in zip(JOBS, (128, 1536, 4096), strict=True):
        check(not pressure() and disk_usage(root).free > (1024 + scratch) * MIB, "insufficient headroom")
        folder = folders[name]
        folder.mkdir()
        cmd = ([HERE / "check_decode.py", args.atlas, args.original] if name == "decode"
               else command(config, name, folder, release))
        started = datetime.now(timezone.utc).isoformat()
        stats = run_job(cmd, folder, env, config)
        write(folder / "process.json", dict(started=started, **stats))
        check(stats["exit"] == 0 and not stats["stop"], f"{name}: {stats}")
        if name == "decode":
            check(read(folder / "stdout")["decoded_sha256"] == DECODED, "changed decoded input")
        check(list(workers.values()) == list(map(sha, paths)), "worker changed")
        check(all(sha(HERE / k) == v for k, v in drivers.items()), "driver changed")
        print(name, round(stats["wall_s"], 2), "s", flush=True)
    data = pack(folders, workers, drivers)
    write(root / "memory.json", data)
    return data


def verify(data, *, published=False):
    old = read(PASS)
    prior = old["companions"]
    check(data["protocol"] == sha(HERE / "memory.md") and data["baseline"] == sha(PASS)
          and data["original"] == OLD and set(data["drivers"]) == set(DRIVERS)
          and set(data["workers"]) == set(WORKERS)
          and all(map(valid_sha, [*data["drivers"].values(), *data["workers"].values()])), "source identity")
    if published:
        check(data["drivers"] == DRIVERS and
              all(old["manifest"]["workers"][k] == v for k, v in data["workers"].items()),
              "expected pass 001 builds and the bounded handoff drivers")
        check([data["pilot"]["platform"], data["pilot"]["arch"]] == old["manifest"]["system"],
              "pilot platform changed")
    decoded = data["decode"]
    pilot, dense = data["pilot"], data["dense"]
    check(decoded == dict(source=prior["pilot"]["sha256"], rows=11_000_000, bytes=1_276_000_000,
                          pandas=pilot["pandas"], decoded_sha256=DECODED), "changed float32 input")
    for job in ("pilot", "dense"):
        check_fields(data[job], prior[job])
    check_higgs(decoded["source"], prior["higgs"]["results"], data)
    for key in ("dataset", "rows", "positives", "split", "python", "numpy", "scipy", "pandas", "sklearn"):
        check(pilot[key] == prior["pilot"][key], "pilot input or dependency drift")
    for engine, row in pilot["engines"].items():
        before = prior["pilot"]["engines"][engine]
        n = pilot["rows"][-1]
        hits = round(row["accuracy"] * n)
        check(hits / n == row["accuracy"] and hits == round(before["accuracy"] * n)
              and all(abs(row[k] - before[k]) <= 1e-12 for k in ("roc_auc", "accuracy", "logloss"))
              and all(row.get(k) == before.get(k) for k in ("version", "best_round", "trained_rounds")),
              f"{engine}: quality, decisions or checkpoint changed")
        check(min(row["fit_s"], row["infer_s"], row["peak_rss_bytes"]) > 0
              and math.isclose(row["test_rows_s"], n / row["infer_s"], rel_tol=1e-12), "pilot costs")
    base = prior["dense"]
    check(dense["partitions"] == base["partitions"] and dense["validation_losses"] == base["validation_losses"]
          and data["csv"] == {"fit": [10_000_000, 2_803_533_169], "valid": [500_000, 140_169_761],
                              "test": [500_000, 140_176_488]},
          "dense CSV, label or curve drift")
    trial = dense["run"]
    check(all(trial[k] == base["run"][k] for k in ("answers_sha256", "previous_sha256", "metrics",
                                                   "model_bytes", "engine"))
          and all(trial["fit"][k] == base["run"]["fit"][k] for k in
                  ("content_sha256", "recipe_sha256", "validation", "selected", "epochs")), "dense identity")
    end = None
    for name in JOBS:
        p = data["processes"][name]
        start = datetime.fromisoformat(p["started"])
        check(start.utcoffset() == timedelta() and (end is None or end <= start)
              and p["exit"] == 0 and p["stop"] is None and p["samples"] > 0
              and 0 < p["wall_s"] <= 1801 and 0 < p["sampled_group_bytes"] < 4608 * MIB
              and p["minimum_free_bytes"] >= 1024 * MIB, "overlap, incomplete job or resource breach")
        end = start + timedelta(seconds=p["wall_s"])
    check(sum(r["fit_s"] + r["infer_s"] for r in pilot["engines"].values())
          <= data["processes"]["pilot"]["wall_s"] and
          dense["preparation_s"] + trial["fit"]["wall_s"] + dense["encoding"]["wall_s"]
          <= data["processes"]["dense"]["wall_s"], "impossible wall time")
    return old


def report(data, *, published=False):
    old = verify(data, published=published)
    yield "# HIGGS · memory and scratch space"
    yield ""
    yield ("Both bounded jobs finished below the 4,608 MiB group limit with the standard allocator. "
           "The [original pass](../bench_atlas/cycles/001.md#run-log) hit the disk reserve preparing "
           "dense CSVs and the memory limit in the pilot. Its successful pilot retry used special "
           "macOS allocator settings. This is a feasibility check on a shared CPU, one run per job.")
    yield ""
    yield "| Workload | Group sample MiB ↓ | Minimum free MiB | Whole job s |"
    yield "|---|---:|---:|---:|"
    for name in JOBS:
        for label, source in (("Pass 001", old), ("Bounded", data)):
            if name == "decode" and source is old:
                continue
            p = source["processes"][name]
            title = "Decoder comparison" if name == "decode" else f"{label} · {name}"
            yield (f'| {title} | {p["sampled_group_bytes"]/MIB:,.2f} | {p["minimum_free_bytes"]/MIB:,.1f} '
                   f'| {p["wall_s"]:.2f} |')
    yield ""
    yield ("The comparison verified all 11 million rows byte for byte. Pilot staging uses a "
           "temporary 1,276,000,000-byte file, rewound for each worker. Dense preparation streamed "
           f'{sum(v[1] for v in data["csv"].values()):,} CSV bytes. Both keep the last 500,000 rows for test. '
           "Group samples include the driver and can miss short peaks or count shared pages twice.")
    yield ""
    before, after = (v["processes"]["dense"] for v in (old, data))
    yield (f'Dense preparation took {old["companions"]["dense"]["preparation_s"]:.2f} → '
           f'{data["dense"]["preparation_s"]:.2f} s. The highest group sample changed by '
           f'{after["sampled_group_bytes"]/before["sampled_group_bytes"]-1:+.1%}, '
           f'while whole-job wall time changed by {after["wall_s"]/before["wall_s"]-1:+.1%}. '
           "These single observations do not isolate the effect of the new decoder on speed.")
    yield ""
    yield "## Pilot · one probability call over the full test split"
    yield ""
    yield "| Worker | ROC-AUC ↑ | Correct ↑ | Log loss ↓ | Fit s | Infer s | Worker peak MiB · pass 001 → bounded |"
    yield "|---|---:|---:|---:|---:|---:|---:|"
    for key, row in data["pilot"]["engines"].items():
        b = old["companions"]["pilot"]["engines"][key]
        yield (f'| {key} | {row["roc_auc"]:.6f} | {round(row["accuracy"]*500000):,} | {row["logloss"]:.6f} '
               f'| {row["fit_s"]:.3f} | {row["infer_s"]:.3f} '
               f'| {b["peak_rss_bytes"]/MIB:,.2f} → {row["peak_rss_bytes"]/MIB:,.2f} |')
    yield ""
    yield ("All three quality metrics matched within 1e-12 and the correct counts matched exactly. "
           "This does not verify individual pilot prediction bytes. The fit and inference clocks "
           "exclude loading, handoff and matrix construction; the worker peaks include them.")
    yield ""
    yield "## Dense · training and serving in separate processes"
    yield ""
    dense = data["dense"]
    fit, serve = dense["run"]["fit"], dense["run"]["serving"]
    score = dense["run"]["metrics"]
    yield (f'All three CSV hashes, the validation curve, epoch {fit["selected"]} checkpoint content and '
           f'the full prediction digest matched. ROC-AUC {score["auc"]:.6f}, accuracy {score["accuracy"]:.6f}, '
           f'log loss {score["log_loss"]:.6f}. Preparation {dense["preparation_s"]:.2f} s; '
           f'fit {fit["wall_s"]:.2f} s including CSV scans. Warm p95 {serve["single_ns"][1]/1000:.3f} µs '
           f'per row and {serve["batch_ns"][1]/1000:.3f} µs per batch of 64. Trainer and server '
           f'peaks were {fit["peak_rss_bytes"]/MIB:.2f} and {serve["peak_rss_bytes"]/MIB:.2f} MiB.')
    yield ""
    yield "[Protocol](memory.md) · [Measurements](memory.json) · [Reproduction](README.md#reproduce-the-bounded-comparison)"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--collect", type=resolve)
    mode.add_argument("--input", type=resolve)
    cli.add_argument("--atlas", type=resolve, default="../BenchAtlas")
    cli.add_argument("--original", type=resolve)
    cli.add_argument("--previous", type=resolve)
    args = cli.parse_args()
    payload = collect(args) if args.collect else read(args.input or HERE / "memory.json")
    published = not (args.collect or args.input)
    text = "\n".join(report(payload, published=published)) + "\n"
    if published:
        check(text == (HERE / "memory-scores.md").read_text(encoding="utf-8"), "HIGGS report drift")
        print("Verified the HIGGS handoff, three pilot workers, dense identity and resource guards")
    else:
        print(text, end="")
