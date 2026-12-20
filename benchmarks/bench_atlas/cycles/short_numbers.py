"""Measure a checked short-digit feature path across five complete native training tasks."""
import argparse
import os
from pathlib import Path
import platform
import shutil
import signal
from statistics import mean, median
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from atlas_paths import resolve
from cycle import THREADS, write
from cycle_guard import MIB, pressure, run
from cycle_records import fingerprint, positive
from evidence import check, read, sha, valid_sha
from fit_pairs import binaries, schedule, score, train, verify
from report import METRICS, NAMES

PROTOCOL = HERE / "short-numbers.md"
STUDY = HERE.parent / "results.json"
PRIMARY = ("fashion", "cover")
TASKS = (*PRIMARY, "bike", "har", "bank")
SOURCES = {"base": "d864c4f757f4be5a79a71ed1337cadf98d3220946bb6a8607b655c77d3d99f56",
           "short": "0073a033422e1037a16059c934b64708494a963f2d74ea111d8dd5e9f3a1de56"}
BUILDS = tuple(SOURCES)
CURVES = "55b42bb407805203f84ede54fdd9f27ed65fc118c985ed105f6e0f3f172237ab"


def references():
    main = read(STUDY)["main"]
    return {f'{key}-{row["seed"]}': (main[key], row) for key in TASKS
            for row in main[key]["runs"] if row["engine"] == "native"}


def check_inputs(source, encoded, task):
    info = read(source / "split.json")
    check(all(info[k] == task[k] for k in info if k not in ("schema", "preparation_s")),
          "source, boundaries or split changed")
    for key, row in task["partitions"].items():
        check(sha(source / (key + ".csv")) == row["csv_sha256"]
              and sha(source / (key + ".y")) == task["input"]["hashes"][key + ".y"], "input drift")
    check(all(sha(encoded / k) == task["input"]["hashes"][k] for k in ("test.f32", "probe.f32")),
          "encoded inputs changed")
    for row in task["runs"]:
        if row["engine"] == "native":
            check(sha(source / f'native-{row["seed"]}.yaml') == row["fit"]["recipe_sha256"], "recipe drift")


def prepare(args, refs):
    from collect import write as write_recipe
    from splits import prepare as split, profiles, recipe

    profiles_by_id = profiles(args.atlas)
    for name in TASKS:
        source = args.measure / name
        task = refs[name + "-42"][0]
        info = split(profiles_by_id[name], name, args.data or args.atlas / "data", source)
        for row in task["runs"]:
            if row["engine"] == "native":
                write_recipe(source / f'native-{row["seed"]}.yaml', recipe(info, row["seed"], False))
        check_inputs(source, args.study / name, task)
        print(name, "verified split, recipes and encoded inputs", flush=True)


def trial(source, encoded, dest, build, task, base):
    from collect import run as invoke

    row, curve, loop = train(source, dest, f'native-{base["seed"]}', build, base, task)
    row.update(score(encoded, dest, build, base, task))
    output = dest / "raw.csv"
    result = invoke(build / "tabrivet", "predict", dest / "best.safetensors", source / "test.csv",
                    "--batch-size", "512", "--output", output)
    write(dest / "raw.json", result)
    expected = task["partitions"]["test"]["rows"]
    check(result["rows"] == read(dest / "score.json")["rows"] == expected, "score length")
    raw = sha(output)
    check(raw == base["previous_sha256"], "raw prediction drift")
    clocks = read(dest / "serve.json")
    row.update(raw=raw, loop_s=loop, clocks=fingerprint([clocks["single"], clocks["batch"]]))
    return row, curve


def measure(args):
    root = args.measure
    builds = {k: args.builds / k / "target/release" for k in BUILDS}
    parsers = {k: args.builds / k / "sources/src/data/csv.rs" for k in BUILDS}
    versions = subprocess.check_output(["rustc", "-vV"], text=True, timeout=10)
    check("host: aarch64-apple-darwin" in versions and "release: 1.100.1" in versions, "toolchain")
    check({k: sha(p) for k, p in parsers.items()} == SOURCES, "parser sources")
    workers = binaries(builds)
    check(workers["base"][0] != workers["short"][0], "expected two trainers")
    refs = references()
    prepare(args, refs)
    pairs, curves = [], {}
    for block, tag, order in schedule(BUILDS, TASKS):
        task, row = refs[tag]
        name = task["id"]
        pair = {}
        for key in order:
            dest = root / f"{block}-{tag}-{key}"
            pair[key], trace = trial(root / name, args.study / name, dest, builds[key], task, row)
            check(curves.setdefault(tag, trace) == trace, "validation curve drift")
        pairs.append(dict(block=block, tag=tag, pair=pair))
        if len(curves) == len(refs):
            check(fingerprint(curves) == CURVES, "original validation loss drift")
        print(block, tag, "checked", flush=True)
    for name in TASKS:
        check_inputs(root / name, args.study / name, refs[name + "-42"][0])
    check(workers == binaries(builds) and {k: sha(p) for k, p in parsers.items()} == SOURCES,
          "release or source changed")
    write(root / "pairs.json", dict(protocol=sha(PROTOCOL), study=sha(STUDY), sources=SOURCES,
                                    workers=workers, python=platform.python_version(), rust=versions,
                                    curves=curves, pairs=pairs))


def collect(args):
    check(not any(k.startswith("Malloc") for k in os.environ), "use standard allocator")
    dest = args.collect
    dest.mkdir(mode=0o700)
    check(not pressure() and shutil.disk_usage(dest).free > 3200*MIB, "insufficient headroom")
    cmd = [sys.executable, "-B", Path(__file__), "--measure", dest, "--atlas", args.atlas,
           "--data", args.data or args.atlas / "data", "--builds", args.builds, "--study", args.study]
    stats = run(cmd, dest, dict(os.environ, **dict.fromkeys(THREADS, "1")),
                timeout_s=5400, rss_mib=4608, reserve_mib=1024)
    write(dest / "process.json", stats)
    check(stats["exit"] == 0 and stats["stop"] is None, str(stats))
    data = dict(process=stats, **read(dest / "pairs.json"))
    validate(data)
    write(dest / "short-numbers.json", data)
    return data


def validate(data):
    check(data.keys() == {"protocol", "study", "sources", "workers", "python", "rust", "curves", "pairs", "process"}
          and data["protocol"] == sha(PROTOCOL) and data["study"] == sha(STUDY) and data["sources"] == SOURCES
          and data["python"] == read(HERE / "002.json")["manifest"]["python"]
          and "host: aarch64-apple-darwin" in data["rust"] and "release: 1.100.1" in data["rust"]
          and fingerprint(data["curves"]) == CURVES, "protocol, worker sources or validation curves")
    refs = references()
    verify(data, BUILDS, TASKS, {k: row for k, (_, row) in refs.items()},
           {k: fingerprint(v) for k, v in data["curves"].items()}, shared_scorer=True)
    for tag, curve in data["curves"].items():
        task, row = refs[tag]
        metric = "log_loss" if task["classes"] else "rmse"
        check(len(curve) == row["fit"]["epochs"] and min(curve) == row["fit"]["validation"][metric]
              and curve.index(min(curve)) + 1 == row["fit"]["selected"], "checkpoint selection")
    seen = set()
    wall = 0.
    for p in data["pairs"]:
        base = refs[p["tag"]][1]
        check(p.keys() == {"block", "tag", "pair"}, "pair fields")
        for r in p["pair"].values():
            check(r.keys() == {"wall_s", "cpu_s", "loop_s", "peak_bytes", "selected", "trace", "model",
                               "answers", "raw", "serving", "serve_s", "clocks"}
                  and r["serving"].keys() == base["serving"].keys()
                  and r["raw"] == base["previous_sha256"] and valid_sha(r["clocks"]) and r["clocks"] not in seen
                  and positive(r["loop_s"]) and r["loop_s"] <= r["wall_s"], "raw scores, clocks or loop time")
            wall += r["wall_s"] + r["serve_s"]
            seen.add(r["clocks"])
    proc = data["process"]
    check(proc.keys() == {"exit", "stop", "samples", "wall_s", "sampled_group_bytes", "minimum_free_bytes"}
          and proc["exit"] == 0 and proc["stop"] is None and proc["samples"] > 0
          and wall <= proc["wall_s"] <= 5402 and 0 < proc["sampled_group_bytes"] < 4608*MIB
          and proc["minimum_free_bytes"] >= 1024*MIB, "inconsistent resource or wall measurement")


def summarize(pairs, task):
    rows = [p["pair"] for p in pairs if p["tag"].startswith(task + "-")]
    before, after = [[p[k] for p in rows] for k in BUILDS]
    wall = [b["wall_s"] - a["wall_s"] for a, b in zip(before, after, strict=True)]
    rss = [b["peak_bytes"] - a["peak_bytes"] for a, b in zip(before, after, strict=True)]
    wins = sum(t < 0 for t in wall)
    original = median(r["wall_s"] for r in before)
    delta, growth = median(wall), median(rss)
    if task in PRIMARY:
        ok = wins >= 8 and -100*delta >= 8*original
    else:
        ok = not (delta > .2 and 10*delta > original)
    return ok and growth <= 2*MIB, wins, delta/original, growth/MIB, (before, after)


def render(data):
    validate(data)
    refs = references()
    by_task = {k: summarize(data["pairs"], k) for k in TASKS}
    passed = all(row[0] for row in by_task.values())
    yield "# Native training · short integer features"
    yield ""
    yield "**Use the short-digit path.**" if passed else "**Keep the original parser.**"
    yield ("Both primary workloads need at least eight faster fits out of 12 and at least 8% "
           "paired wall savings. Every task has a 2 MiB median paired growth limit. Controls "
           "also check for slowdowns over both 10% and 0.2 s.")
    yield ""
    yield "| Task | Primary metric | Score | Fit s ↓ (range) | Faster / 12 | Paired Δ | Peak Δ MiB | Rule met? |"
    yield "|---|---|---:|---|---:|---:|---:|---|"
    for task, (ok, wins, relative, rss, groups) in by_task.items():
        metric = refs[task + "-42"][0]["primary"]
        value = mean(r["metrics"][metric] for t, r in refs.values() if t["id"] == task)
        spans = []
        for group in groups:
            a = [r["wall_s"] for r in group]
            spans.append(f"{median(a):.3f} ({min(a):.3f}–{max(a):.3f})")
        yield (f'| {NAMES[task]} | {METRICS[metric]} | {value:.6f} | {" → ".join(spans)} '
               f'| {wins} | {relative:+.1%} | {rss:+.3f} | {"Yes" if ok else "No"} |')
    yield ""
    yield ("Original → candidate. Fit wall includes CSV inspection, training, validation, checkpoints "
           "and startup. Paired Δ divides the median within-pair wall change by the original median. "
           "The first two tasks are primary. Scores are the original three-seed means: every selected "
           "model and every prediction matched. These are shared-host observations.")
    yield ""
    yield "| Task | CPU s | Fit MiB | Single p95 µs | Batch-64 p95 µs | Serve MiB |"
    yield "|---|---|---|---|---|---|"
    for task, (_, _, _, _, groups) in by_task.items():
        def cell(fn):
            return " → ".join(f"{median(map(fn, group)):.3f}" for group in groups)
        yield (f'| {NAMES[task]} | {cell(lambda r: r["cpu_s"])} | {cell(lambda r: r["peak_bytes"]/MIB)} '
               f'| {cell(lambda r: r["serving"]["single_ns"][1]/1000)} '
               f'| {cell(lambda r: r["serving"]["batch_ns"][1]/1000)} '
               f'| {cell(lambda r: r["serving"]["peak_rss_bytes"]/MIB)} |')
    yield ""
    yield ("CPU is child user plus system time. Memory columns are process high-water marks. "
           "Serving uses pre-encoded inputs and bypasses the reader. All 120 fits reproduced "
           "the 15 validation curves, earliest minima, model content and raw and encoded scores "
           "for 3,400,056 test rows across repetitions. Each fit retained 512 singles and 128 batches.")
    yield ""
    yield "[Protocol](short-numbers.md) · [Measurements](short-numbers.json) · [Reproduction](README.md)"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    for action in ("input", "collect", "measure"):
        mode.add_argument("--" + action, type=resolve)
    cli.add_argument("--atlas", type=resolve, default="../BenchAtlas")
    for option in ("study", "builds", "data"):
        cli.add_argument("--" + option, type=resolve)
    args = cli.parse_args()
    if (args.measure or args.collect) and not (args.study and args.builds):
        cli.error("measurement requires --study and --builds")
    if args.measure:
        measure(args)
    else:
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
        result = collect(args) if args.collect else read(args.input or HERE / "short-numbers.json")
        text = "\n".join(render(result)) + "\n"
        if args.collect or args.input:
            print(text, end="")
        else:
            check(text == (HERE / "short-numbers-scores.md").read_text(encoding="utf-8"), "parser report drift")
            print("Verified 60 native CSV pairs and five workload decisions")
