"""Check whether the three pass 005 batch p95 increases persist on matched releases."""
import argparse
from fractions import Fraction
import os
from pathlib import Path
import shutil
import signal
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from atlas_paths import resolve
from cycle import THREADS, write
from cycle_clocks import fingerprint, positive
from cycle_guard import MIB, pressure, run
from cycles.engines import percent
from evidence import check, read, sha, valid_sha
from latency import crosses, paired_decision
from load_pairs import cases, check_exports, replay, schedule, verify_pairs
from report import NAMES
from request_clocks import request_floor_ns

STUDY = HERE.parent / "results.json"
PROTOCOL = HERE / "native-005.md"
PASS = HERE / "005.json"
ARMS = ("original", "005")
TASKS = ("housing", "mixtures", "energy_cool")
SPLITS = "ed8abb56fca267cadd6e13ebe7e7ab810af86220201dc99d7672dca94d21f1ef"
OUTPUTS = "53c58ecd0357a67f4428b63b8f1b2b43d985d59750923d3f2e7891dedafbab74"


def references():
    main = read(STUDY)["main"]
    return {f'{k}-{r["seed"]}': (main[k], r) for k in TASKS
            for r in main[k]["runs"] if r["engine"] == "native"}


def inputs(study, refs):
    layouts, models = {}, {}
    for name in TASKS:
        task = refs[name + "-42"][0]
        folder = study / name
        split = read(folder / "split.json")
        check(positive(split.pop("preparation_s")) and split["partitions"] == task["partitions"], "partitions")
        layouts[name] = fingerprint(split)
        for key, part in task["partitions"].items():
            check(sha(folder / (key + ".csv")) == part["csv_sha256"], "changed CSV")
        files = {p.name: sha(p) for p in folder.iterdir() if p.suffix in (".ptr", ".col", ".f32", ".y")}
        check(files == task["input"]["hashes"] == read(folder / "encoded.json")["hashes"],
              "matrix, label or probe drift")
        for tag in cases(name):
            _, ref = refs[tag]
            key = f'native-{ref["seed"]}'
            model = folder / key / "best.safetensors"
            check(model.stat().st_size == ref["model_bytes"]
                  and sha(folder / (key + ".yaml")) == ref["fit"]["recipe_sha256"], "model size or recipe")
            models[tag] = (model, sha(model))
    check(fingerprint(layouts) == SPLITS, "split or schema drift")
    return models


def measure(args):
    from batch_replay import runtime

    env = runtime()
    history = read(PASS)["manifest"]
    check(all(env[k] == history[k] for k in env) and all(os.environ[k] == "1" for k in THREADS)
          and os.environ.get("ATLAS_FIT_CPU") == "1", "runtime, threads or CPU clock")
    bins = dict(zip(ARMS, (args.original, args.current), strict=True))
    workers = {k: sha(v) for k, v in bins.items()}
    check(len(set(workers.values())) == 2, "expected two releases")
    refs = references()
    models = inputs(args.study, refs)
    exports, pairs = replay(args.study, args.measure, bins, refs, models, schedule(ARMS, TASKS), OUTPUTS)
    # Keep the batch summaries shared with the loading trials. The cost
    # per row also needs the sum of singles, keyed by their ordered hash.
    singles = {}
    for trial in pairs:
        for arm, row in trial["pair"].items():
            dest = args.measure / f'serve-{trial["block"]}-{trial["case"]}-{arm}'
            series = read(dest / "serve.json")["single"]
            digest = fingerprint(series)
            check(digest == row["requests"][0] and digest not in singles, "single clocks changed or reused")
            singles[digest] = sum(series)
    check(models == inputs(args.study, refs) and workers == {k: sha(v) for k, v in bins.items()},
          "inputs or workers changed")
    write(args.measure / "trials.json", dict(protocol=sha(PROTOCOL), study=sha(STUDY), pass_005=sha(PASS),
                                             workers=workers, runtime=env, splits=SPLITS, exports=exports,
                                             pairs=pairs, single_totals_ns=singles))


def collect(args):
    dest = args.collect
    check(not pressure() and shutil.disk_usage(dest.parent).free > 2048*MIB
          and not any(k.startswith("Malloc") for k in os.environ), "headroom or nonstandard allocator")
    env = dict(os.environ, **dict.fromkeys(THREADS, "1"), ATLAS_FIT_CPU="1")
    dest.mkdir(mode=0o700)
    cmd = [sys.executable, "-B", Path(__file__), "--measure", dest, "--study", args.study,
           "--original", args.original, "--current", args.current]
    proc = run(cmd, dest, env, timeout_s=900, rss_mib=1024, reserve_mib=1024)
    write(dest / "process.json", proc)
    check(proc["exit"] == 0 and proc["stop"] is None, str(proc))
    data = dict(process=proc, **read(dest / "trials.json"))
    validate(data)
    write(dest / "native-005.json", data)
    return data


def validate(data, *, published=False):
    history = read(PASS)
    manifest = history["manifest"]
    check(data.keys() == {"protocol", "study", "pass_005", "workers", "runtime", "splits", "exports",
                          "pairs", "single_totals_ns", "process"} and data["protocol"] == sha(PROTOCOL)
          and data["study"] == sha(STUDY) and data["pass_005"] == sha(PASS) and data["splits"] == SPLITS,
          "replay provenance")
    workers = data["workers"]
    check(tuple(workers) == ARMS and len(set(workers.values())) == 2 and all(map(valid_sha, workers.values()))
          and data["runtime"] == {k: manifest[k] for k in ("system", "python", "packages", "fit_cpu")},
          "unexpected workers or runtime")
    if published:
        check(workers["original"] == read(HERE / "bike.json")["workers"]["7ed8b30"][1]
              and workers["005"] == manifest["workers"]["atlas_native"], "published releases")
    check_exports(data["exports"], references(), ARMS, OUTPUTS)
    verify_pairs(data, schedule(ARMS, TASKS))
    prior = {h for track in ("main", "followup") for task in history[track].values()
             for pair in task["clocks"]["requests"] for h in pair}
    totals = data["single_totals_ns"]
    check(isinstance(totals, dict) and len(totals) == 108, "single series count")
    for trial in data["pairs"]:
        for row in trial["pair"].values():
            check(prior.isdisjoint(row["requests"]), "pass requests reused")
            total = totals.get(row["requests"][0])
            fixed = row["load_ns"] + row["first_ns"] + row["batch_total_ns"]
            check(type(total) is int and total >= request_floor_ns(512, row["single_ns"], row["single_zeros"])
                  and fixed + total <= row["wall_s"] * 1e9, "missing or impossible single total")


def decisions(data):
    return {name: paired_decision(data["pairs"], cases(name), ARMS, lambda row: row["batch_ns"][1],
                                  lambda a, b: crosses(a, b, "batch")) for name in TASKS}


def render(data):
    flags = decisions(data)
    yield "# Pass 005 · paired batch latency"
    yield ""
    yield (f'**{sum(r[-1] for r in flags.values())} of three native flags reproduced.** '
           "Each comparison uses the same three saved models and six blocks of fresh serving processes. "
           "The original and pass 005 releases matched all 27,090 test predictions, RMSE and MAE, "
           "and all 13,932 probe values.")
    yield ""
    yield "| Main split | Batch p95 µs · original → 005 | Seeds | Original first | 005 first | Reproduced? |"
    yield "|---|---:|---:|---:|---:|---|"
    for name, ((a, b), hits, orders, passed) in flags.items():
        yield (f'| {NAMES[name]} | {a/1000:.3f} → {b/1000:.3f} | {hits}/3 | '
               f'{orders["original"]}/9 | {orders["005"]}/9 | {"Yes" if passed else "No"} |')
    yield ""
    yield ("A flag requires at least 25% and 10 µs more time on the median of seed medians, "
           "on two or more seeds and in at least five pairs in each order. Each seed median uses "
           "six process p95s. A miss cannot establish equivalence or explain the original delay.")
    yield ""
    yield "## Typical and slow batches"
    yield ""
    yield ("Medians over six processes per model and release. Each timed 512 rotating singles then "
           "128 batches of 64. Divide the batch mean by 64 and by the single mean **within** each "
           "process. Below 100% means lower cost per row in a batch. Tail is the share of batch time "
           "in the slowest seven calls. Wall and CPU cover the whole serving process, including load.")
    yield ""
    yield "| Model | Worker | Batch p50 / p95 / p99 µs | p95 range µs | Batch / single per row | Tail | Peak MiB | Wall ms | CPU ms |"
    yield "|---|---|---:|---:|---:|---:|---:|---:|---:|"
    totals = data["single_totals_ns"]
    for name in TASKS:
        for tag in cases(name):
            for arm in ARMS:
                rows = [p["pair"][arm] for p in data["pairs"] if p["case"] == tag]
                times = list(zip(*(r["batch_ns"] for r in rows), strict=True))
                clocks = " / ".join(f"{median(column)/1000:.3f}" for column in times)
                extent = f"{min(times[1])/1000:.3f}–{max(times[1])/1000:.3f}"
                ratio = median(Fraction(r["batch_total_ns"], 16*totals[r["requests"][0]]) for r in rows)
                tail = median(r["slowest_seven_ns"]/r["batch_total_ns"] for r in rows)
                peak = median(r["peak_rss_bytes"] for r in rows)/MIB
                wall = median(r["wall_s"] for r in rows)
                cpu = median(sum(r["cpu_s"].values()) for r in rows)
                yield (f"| {tag} | {arm} | {clocks} | {extent} | {percent(float(ratio))} | "
                       f"{tail:.1%} | {peak:.2f} | {wall*1000:.2f} | {cpu*1000:.2f} |")
    p = data["process"]
    zeros = sum(r["single_zeros"] + r["batch_zeros"] for t in data["pairs"] for r in t["pair"].values())
    yield ""
    yield (f'All 69,120 requests count, including {zeros} zero ticks. The 54 pairs and test exports '
           f'took {p["wall_s"]:.2f} s with a sampled process-group peak of {p["sampled_group_bytes"]/MIB:.2f} MiB.')
    yield ""
    yield ("[Protocol](native-005.md) · [Measurements](native-005.json) · "
           "[Replay](README.md#replay-the-pass-005-batch-flags)")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    for option in ("input", "collect", "measure"):
        mode.add_argument("--" + option, type=resolve)
    for option in ("study", "original", "current"):
        cli.add_argument("--" + option, type=resolve)
    args = cli.parse_args()
    if args.collect or args.measure:
        if not all((args.study, args.original, args.current)):
            cli.error("need --study and the --original and --current atlas_native executables")
        if args.measure:
            measure(args)
            sys.exit(0)
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
        data = collect(args)
    else:
        data = read(args.input or HERE / "native-005.json")
    validate(data, published=not (args.collect or args.input))
    text = "\n".join(render(data)) + "\n"
    if args.collect or args.input:
        print(text, end="")
    else:
        check(text == (HERE / "native-005-scores.md").read_text(encoding="utf-8"), "report drift")
        print("Verified 18 exports, 54 matched pairs and three pass 005 decisions")
