"""Collect or verify the paired, full-hierarchy M5 memory comparison."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
OLD = "e2531ab38851c93198b8e5da320696bd7382818e729df01105a9943c1a7c976f"
BLOCKED = "4b686fd0e5e05fc8f32cf378d0007128bcc6caa2b50a9188a2628d71fc94d825"
SOURCE = "0349ba38a2efd30d0f5acc6394c1110e140e1a990c650d7b5ca44c5b25dd12f5"
ORDER = [["original", "blocked"], ["blocked", "original"], ["original", "blocked"]]
PIN = HERE / "m5-memory.json"


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def outcome(row):
    keys = ("track", "revision", "verified_bytes", "bottom_series", "history_days",
            "horizon", "all_series", "levels", "wrmsse")
    raw = json.dumps({k: row[k] for k in keys}, sort_keys=True, allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def collect(args):
    sys.path.insert(0, str(HERE.parent / "bench_atlas"))
    from cycle_guard import MIB, pressure, run
    from shutil import disk_usage

    root = args.collect
    paths = dict(original=args.original.resolve(), blocked=HERE / "run.py")
    source, = (args.atlas / "data/raw/m5/kaggle").glob("*.zip")
    check(digest(paths["original"]) == OLD and digest(paths["blocked"]) == BLOCKED
          and digest(source) == SOURCE, "driver or source changed")
    root.mkdir(parents=True)
    result = dict(source=SOURCE, protocol=digest(HERE / "m5-memory.md"),
                  workers={key: digest(p) for key, p in paths.items()}, trials=[])
    for i, names in enumerate(ORDER, 1):
        for name in names:
            folder = root / f"{i}-{name}"
            folder.mkdir()
            check(not pressure() and disk_usage(root).free > 1024 * MIB, "insufficient headroom")
            check(digest(paths[name]) == result["workers"][name], "driver changed")
            command = [sys.executable, "-B", paths[name], "m5", "--atlas", args.atlas]
            stats = run(command, folder, os.environ, timeout_s=420, rss_mib=4608, reserve_mib=1024)
            (folder / "process.json").write_text(json.dumps(stats))
            check(stats["exit"] == 0 and stats["stop"] is None, f"{name}: {stats}")
            row = json.loads((folder / "stdout").read_bytes())
            environment = {k: row[k] for k in ("python", "numpy", "pandas", "machine", "logical_cpus")}
            check(result.setdefault("environment", environment) == environment, "unmatched environments")
            costs = {k: row[k] for k in ("wall_s", "peak_rss_mib", "load_weights_s", "fit_s", "inference_s")}
            result["trials"].append(dict(pair=i, worker=name, scores=outcome(row), **costs))
            print(i, name, round(row["wall_s"], 3), "s", round(row["peak_rss_mib"], 2), "MiB", flush=True)
    check(digest(source) == SOURCE, "source changed")
    with (root / PIN.name).open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")
    return result


def summary(data):
    reference = json.loads((HERE / "m5.json").read_bytes())
    expected = outcome(reference)
    check(data["workers"] == dict(original=OLD, blocked=BLOCKED)
          and data["source"] == SOURCE and data["protocol"] == digest(HERE / "m5-memory.md"),
          "inconsistent pins")
    rows = data["trials"]
    check([(r["pair"], r["worker"]) for r in rows] ==
          [(i, k) for i, block in enumerate(ORDER, 1) for k in block], "missing or reordered trial")
    for row in rows:
        check(row["scores"] == expected, "hierarchy or score mismatch")
        check(all(math.isfinite(row[k]) and row[k] > 0 for k in
                  ("peak_rss_mib", "wall_s", "load_weights_s", "fit_s", "inference_s"))
              and row["wall_s"] >= row["load_weights_s"] + row["fit_s"] + row["inference_s"],
              "invalid measurement")
    def pairs(key):
        return [[r[key] for r in rows if r["worker"] == method] for method in ORDER[0]]

    old, new = pairs("peak_rss_mib")
    before, after = pairs("wall_s")
    passed = (all(a < b for a, b in zip(new, old, strict=True)) and median(new) < 1024
              and median(after) <= 1.05 * median(before))
    print("12 levels, 42,840 series, WRMSSE", reference["wrmsse"])
    for key in ("peak_rss_mib", "wall_s", "load_weights_s"):
        a, b = map(median, pairs(key))
        print(f"{key}: {a:.4f} → {b:.4f} ({100 * (b / a - 1):+.2f}%)")
    print("Memory criterion:", "pass" if passed else "fail")
    return passed


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--atlas", type=Path, default=Path("../BenchAtlas"))
    cli.add_argument("--original", type=Path)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--collect", type=Path, help="new private directory for all six processes")
    mode.add_argument("--input", type=Path, default=PIN)
    options = cli.parse_args()
    if bool(options.collect) != bool(options.original):
        cli.error("use --original and --collect together")
    if not options.collect and options.input == PIN:
        check(digest(PIN) == "f41c9e59a4b26db5b490d8a1640ef0076557d6e7d5d5a66c48b4173627fda044",
              "published paired measurements changed")
    report = collect(options) if options.collect else json.loads(options.input.read_bytes())
    summary(report)
