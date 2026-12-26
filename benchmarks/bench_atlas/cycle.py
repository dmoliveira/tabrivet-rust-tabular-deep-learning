"""Collect a resumable Bench Atlas pass. Run in a dedicated private directory."""
import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import sys
from tempfile import TemporaryDirectory

from atlas_paths import resolve
from companions import BENCH, SPECIAL
from cycle_clocks import REQUEST_HASHES, check_requests, clocks, fingerprint
from cycle_guard import MIB, pressure, run
from cycle_timeline import PROCESS_CLOCK
from evidence import BASE, COMPACT_JOBS, EXTRA, FOLLOW, HERE, SCALE, check, extract, read, sha, validate_task

MAIN = BASE + EXTRA + SCALE
TEMPORAL = ["m5", "click", "churn", "otto"]
STREAM = ["uplift", "rcv1", "higgs"]
EVENTS = ["amazon", "rocket"]
VECTORS = ["sift", "glove"]
COMPANIONS = [*SPECIAL, *TEMPORAL, *STREAM, *EVENTS, *VECTORS, "beir", "topics",
              "session", "fill", "pilot", "dense"]
JOBS = [*MAIN, "followup", *COMPANIONS]
EXAMPLES = ["atlas_native", "atlas_tree", "scifact_direct", "atlas_higgs",
            "atlas_sessions", "atlas_topics", "atlas_events", "atlas_vectors"]
THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS")


def write(path, value):
    with path.open("x", encoding="utf-8") as out:
        json.dump(value, out, allow_nan=False, separators=(",", ":"))
        out.write("\n")


def preflight(root, reference):
    rows = read(root / "inventory.json")
    catalogue = reference["catalogue"]
    check([r["id"] for r in rows] == list(catalogue), "catalogue order or coverage")
    for r in rows:
        check(not r["issues"] and all(r[k] == v for k, v in catalogue[r["id"]].items()),
              f"{r['id']}: cache differs from the pinned edition")
    parsed = read(root / "samples.json")
    expected = read(HERE / "samples.json")
    check(parsed.keys() == expected.keys(), "sample coverage")
    for key, row in parsed.items():
        check(row.keys() == expected[key].keys() and min(row["parse_s"], row["peak_bytes"]) > 0
              and all(v == expected[key][k] for k, v in row.items() if k not in ("parse_s", "peak_bytes")),
              f"{key}: sample mismatch")


def identity(args, env):
    cpus = os.cpu_count()
    check(cpus is not None and cpus > 0, "missing logical CPU count")
    release = Path(env["ATLAS_BIN"])
    files = {"cli": release / "tabrivet", "previous_cli": args.previous / "tabrivet",
             "previous_native": args.previous / "examples/atlas_native",
             **{k: release / "examples" / k for k in EXAMPLES}}
    library = Path(env["ATLAS_XGBOOST"])
    check(library.samefile(args.xgb / "xgboost/lib" / library.name), "different XGBoost installations")
    files.update({"3.4.1": library, "3.2.0": args.old_xgb / "xgboost/lib" / library.name})
    hashes = {k: sha(path) for k, path in files.items()}
    check(hashes["cli"] != hashes["previous_cli"] and hashes["3.4.1"] != hashes["3.2.0"],
          "need distinct releases")
    packages = {p: version(p) for p in ("numpy", "pandas", "scipy", "scikit-learn", "duckdb", "h5py")}
    drivers = hashlib.sha256()
    for directory in [HERE, BENCH / "scifact", *sorted(BENCH.glob("atlas_*"))]:
        for path in sorted(directory.glob("*.py")):
            if path.name in ("cycle_report.py", "cycle_records.py", "cycle_tracks.py"):
                continue
            drivers.update(path.relative_to(BENCH).as_posix().encode())
            drivers.update(bytes.fromhex(sha(path)))
    return dict(revision=args.revision, system=[platform.system(), platform.machine()],
                python=platform.python_version(), packages=packages, workers=hashes,
                inventory=sha(args.root / "inventory.json"), samples=sha(args.root / "samples.json"),
                baseline=sha(HERE / "results.json"), drivers=drivers.hexdigest(),
                guard_mib=[args.rss_mib, args.reserve_mib],
                fit_cpu=dict(clock="RUSAGE_CHILDREN", logical_cpus=cpus),
                request_hashes=REQUEST_HASHES, process_clock=PROCESS_CLOCK)


def check_fit_cpu(fit, clock):
    usage = fit.get("cpu_s")
    # A library can use helper threads. Bound impossible totals by host
    # capacity, allowing 10 ms for the accounting clock's resolution.
    check(isinstance(usage, dict) and usage.keys() == {"user", "system"}
          and all(type(v) in (float, int) and 0 <= v < math.inf for v in usage.values())
          and 0 < sum(usage.values()) <= fit["wall_s"] * clock["logical_cpus"] + .01,
          "invalid fit CPU measurement")


def command(args, name, folder, release):
    binary = release / "examples"
    controls = ["--previous", args.previous, "--old-xgb", args.old_xgb, "--xgb", args.xgb]
    atlas = args.atlas
    compact = ["--compact"] if name in COMPACT_JOBS else []
    if name in MAIN:
        return [HERE / "study.py", folder / "work", name, "--atlas", atlas, "--data", atlas / "data",
                *controls, *compact]
    if name == "followup":
        inputs = folder / "inputs"
        inputs.mkdir()
        for task in FOLLOW:
            prior = completed(args.root, task)
            check(prior is not None, f"run {task} before followup")
            (inputs / task).symlink_to(prior / "work" / task, target_is_directory=True)
        return [HERE / "followup.py", inputs, folder / "work", *controls]
    if name in SPECIAL:
        return [BENCH / "atlas_special/replay.py", atlas, name]
    if name in TEMPORAL:
        return [BENCH / "atlas_temporal/run.py", "rel" if name == "churn" else name, "--atlas", atlas]
    if name in STREAM:
        return [BENCH / "atlas_stream/run.py", name, atlas]
    if name in EVENTS:
        return [BENCH / "atlas_events/evaluate.py", name, "--data-root", atlas,
                "--worker", binary / "atlas_events"]
    if name in VECTORS:
        return [BENCH / "atlas_vectors/run.py", atlas, binary / "atlas_vectors", name]
    if name == "beir":
        return [BENCH / "scifact/direct.py", binary / "scifact_direct", "--atlas", atlas,
                "--out", folder / "direct.json"]
    if name == "topics":
        return [BENCH / "atlas_stream/native.py", atlas, binary / "atlas_topics"]
    if name in ("session", "fill"):
        return [BENCH / "atlas_temporal/session.py", atlas, binary / "atlas_sessions",
                *(["--fill"] if name == "fill" else [])]
    if name == "pilot":
        return [BENCH / "atlas_higgs/evaluate.py", atlas, binary / "atlas_higgs",
                "--scratch-parent", folder]
    check(name == "dense", "unknown workload")
    return [BENCH / "atlas_higgs/dense.py", atlas, folder / "work",
            "--previous", args.previous, *compact]


def evidence(name, folder, reference):
    if name in COMPANIONS:
        return read(folder / ("work/dense.json" if name == "dense" else "stdout"))
    tasks = {}
    follow = name == "followup"
    for task in FOLLOW if follow else [name]:
        result = extract(folder / "work" / task, follow=follow)
        validate_task(task, result, reference["catalogue"], reference["main"][task] if follow else None)
        base = reference["followup" if follow else "main"][task]
        check(result["partitions"] == base["partitions"] and result["primary"] == base["primary"],
              f"{task}: partition or metric drift")
        for k in ("input", "ramp_input"):
            if k in base:
                check(result[k]["hashes"] == base[k]["hashes"] and result[k]["width"] == base[k]["width"],
                      f"{task}: encoding drift")
        tasks[task] = result
    return tasks


def attempts(root, name):
    directory = root / "tasks" / name
    found = set(directory.glob("attempt-*"))
    ordered = [directory / f"attempt-{i+1:03}" for i in range(len(found))]
    check(found == set(ordered) and all(p.is_dir() and not p.is_symlink() for p in ordered),
          f"{name}: missing or invalid attempt directory")
    return ordered


def receipt(root, name, folder, seen=None):
    manifest = root / "pass.json"
    result = folder / "result.json"
    record = {"job": name, "pass": sha(manifest), "process": sha(folder / "process.json"),
              "result": sha(result)}
    if name not in COMPANIONS and "request_hashes" in read(manifest):
        if seen is None:
            seen = set()
        proofs = {}
        tasks = read(result)
        check(list(tasks) == (FOLLOW if name == "followup" else [name]), "wrong job clock records")
        for key, task in tasks.items():
            proof = clocks(folder / "work" / key, task, requests=True)
            check_requests(proof["requests"], len(task["runs"]), seen)
            proofs[key] = proof
        record["clocks"] = fingerprint(proofs)
    return record


def history(root, name, *, seen=None):
    """Return unsealed attempts in order and the sole, final receipt if present."""
    folders = attempts(root, name)
    for folder in folders:
        seal = folder / "receipt.json"
        check(not seal.is_symlink(), f"{name}: linked receipt")
        if not seal.exists():
            continue
        check(folder == folders[-1], f"{name}: attempt after sealed result")
        process, result = folder / "process.json", folder / "result.json"
        check(all(p.is_file() and not p.is_symlink() for p in (seal, process, result)),
              f"{name}: missing or linked evidence")
        check(read(seal) == receipt(root, name, folder, seen), f"{name}: receipt mismatch")
        stats = read(process)
        check(stats["exit"] == 0 and stats["stop"] is None, f"{name}: sealed failed attempt")
        return folders[:-1], folder
    return folders, None


def completed(root, name):
    return history(root, name)[1]


def run_job(cmd, folder, env, args):
    limits = dict(timeout_s=args.timeout, rss_mib=args.rss_mib, reserve_mib=args.reserve_mib)
    command_line = [sys.executable, "-B", *cmd]
    if "--compact" not in cmd:
        return run(command_line, folder, env, **limits)
    # A worker killed by a resource guard cannot run its own finally blocks.
    # Keep stdout, diagnostics and completed measurements outside scratch.
    with TemporaryDirectory(dir=folder, prefix=".scratch-") as parent:
        return run([*command_line, "--scratch-parent", parent], folder, env, **limits)


def collect(args, env):
    root = args.root
    reference = read(HERE / "results.json")
    preflight(root, reference)
    stamp = identity(args, env)
    manifest = root / "pass.json"
    if manifest.exists():
        check(read(manifest) == stamp, "pass identity changed")
    else:
        write(manifest, stamp)
    # Include earlier invocations even when --jobs only names pending work.
    seen = set()
    existing = {name: history(root, name, seen=seen) for name in JOBS}
    for name in dict.fromkeys(args.jobs or JOBS):
        prior, sealed = existing[name]
        if sealed:
            print(name, "already collected", flush=True)
            continue
        check(not prior or args.retry, f"inspect {name} before --retry")
        scratch = {"dense": 4096, "pilot": 1536}.get(name, 1024 if name in SCALE + ["fashion", "cover"] else 128)
        check(not pressure() and shutil.disk_usage(root).free > (args.reserve_mib + scratch) * MIB,
              f"{name}: insufficient host headroom")
        folder = root / "tasks" / name / f"attempt-{len(prior)+1:03}"
        folder.mkdir(parents=True)
        cmd = command(args, name, folder, Path(env["ATLAS_BIN"]))
        started = datetime.now(timezone.utc).isoformat()
        print(started, name, folder.name, flush=True)
        supervised = name in MAIN or name == "followup"
        job_env = dict(env, ATLAS_FIT_CPU="1" if supervised else "0")
        stats = run_job(cmd, folder, job_env, args)
        finished = datetime.now(timezone.utc).isoformat()
        write(folder / "process.json", dict(started=started, finished=finished, **stats))
        check(stats["exit"] == 0 and not stats["stop"], f"{name}: {stats}")
        result = evidence(name, folder, reference)
        if supervised:
            for task in result.values():
                for row in task["runs"]:
                    check_fit_cpu(row["fit"], stamp["fit_cpu"])
        check(identity(args, env) == stamp, "pass identity changed")
        write(folder / "result.json", result)
        write(folder / "receipt.json", receipt(root, name, folder, seen))
        print(name, "collected", round(stats["wall_s"], 2), "s, group sample",
              round(stats["sampled_group_bytes"] / MIB), "MiB", flush=True)


def main():
    import fcntl

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=resolve)
    cli.add_argument("--jobs", nargs="+", choices=JOBS)
    cli.add_argument("--revision", required=True, help="40-digit Git revision of the release workers")
    cli.add_argument("--atlas", type=resolve, default="../BenchAtlas")
    for option in ("previous", "old-xgb", "xgb"):
        cli.add_argument("--" + option, type=resolve, required=True)
    cli.add_argument("--rss-mib", type=int, default=4608)
    cli.add_argument("--reserve-mib", type=int, default=1024)
    cli.add_argument("--timeout", type=int, default=5400, help="seconds per job")
    cli.add_argument("--retry", action="store_true", help="start another attempt after inspecting a failure")
    args = cli.parse_args()
    check(__debug__ and re.fullmatch("[0-9a-f]{40}", args.revision)
          and min(args.timeout, args.rss_mib, args.reserve_mib) > 0, "revision, assertions or guard limits")
    env = dict(os.environ, **dict.fromkeys(THREADS, "1"), ATLAS_XGBOOST_VERSION="3.4.1")
    env["ATLAS_BIN"] = str(Path(env["ATLAS_BIN"]).resolve())
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    with (args.root / "cycle.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        collect(args, env)


if __name__ == "__main__":
    main()
