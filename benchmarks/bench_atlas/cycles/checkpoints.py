"""Compare durable checkpoint intervals on the same four native training recipes."""
import argparse
from decimal import Decimal
import json
import os
from pathlib import Path
import platform
import shutil
import signal
from statistics import mean, median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from atlas_paths import resolve
from cycle import THREADS, write
from cycle_guard import MIB, pressure, run
from cycle_records import fingerprint, positive
from evidence import check, read, sha, valid_sha
from fit_pairs import schedule, score, train
from report import METRICS, NAMES
from request_clocks import clocks

PROTOCOL = HERE / "checkpoints.md"
STUDY = HERE.parent / "results.json"
TASKS = ("cancer", "mixtures", "bike", "bank")
INTERVALS = {"one": 1, "five": 5}
EPOCHS = "e9c5dc6e0fc8378edb12dd975ca35a25417e0f0987247f21e306dd3aa76743cc"
ORIGINAL = "5d1d7c24f2af5b52ccb1ecb7ea2e6e2d7e4eea65c77adf6d2becc167b0cab6e2"
# Rehash the original optimizer, model and best tensors with only the
# checkpoint interval inserted after checkpoint_steps in the v1 header.
FIVE = "fe7414b89fd0a9bf6d3ed57137e1dc34436974959285e23f5aaf27ad4b579b5c"
RECIPES = "00e187a9fce18e8284f72099bdf7e45eb63a07554e61d4cf14e9d2b0e187f92b"


def references():
    main = read(STUDY)["main"]
    return {f'{name}-{r["seed"]}': (main[name], r) for name in TASKS
            for r in main[name]["runs"] if r["engine"] == "native"}


def epochs(path):
    events = map(json.loads, (path / "metrics.jsonl").read_bytes().splitlines())
    return [v for v in events if v["event"] == "epoch"]


def history(rows):
    return [[r[k] for k in ("epoch", "updates", "improved", "validation")] for r in rows]


def plan(rows, interval):
    checkpoints = [i for i in range(1, len(rows) + 1) if i % interval == 0 or i == len(rows)]
    exports = sum(any(e[2] for e in rows[start:end]) for start, end in zip([0] + checkpoints, checkpoints))
    return checkpoints, exports


def prepare(args, refs):
    from collect import write as recipe
    from compact import identity
    from refit import inputs

    curves, models, pins = {}, {}, {}
    for name in TASKS:
        source = args.study / name
        inputs(source, refs[name + "-42"][0])
        folder = args.measure / name
        folder.mkdir()
        for part in ("fit", "valid"):
            shutil.copyfile(source / f"{part}.csv", folder / f"{part}.csv")
    for tag, (task, row) in refs.items():
        source, folder = [p / task["id"] for p in (args.study, args.measure)]
        dest = source / f'native-{row["seed"]}'
        curves[tag] = history(epochs(dest))
        models[tag] = [identity(dest / f"{k}.safetensors") for k in ("latest", "best")]
        base = dest.with_suffix(".yaml")
        shutil.copyfile(base, folder / f'one-{row["seed"]}.yaml')
        cfg = read(base)
        cfg["training"]["checkpoint_epochs"] = 5
        candidate = folder / f'five-{row["seed"]}.yaml'
        recipe(candidate, cfg)
        pins[tag] = sha(candidate)
    check(fingerprint(curves) == EPOCHS and fingerprint(models) == ORIGINAL and fingerprint(pins) == RECIPES,
          "validation history, checkpoint or recipe drift")
    return curves, pins


def trial(args, tag, block, arm, ref, curve, pin):
    import numpy as np
    from collect import run as invoke
    from verify import quality

    task, base = ref
    source = args.study / task["id"]
    folder = args.measure / task["id"]
    dest = args.measure / f"{block}-{tag}-{arm}"
    if arm == "five":
        base = dict(base, fit=dict(base["fit"], recipe_sha256=pin))
    record, _, loop = train(folder, dest, f'{arm}-{base["seed"]}', args.release, base, task)
    raw = read(dest / "fit.json")
    rows = epochs(dest)
    saved, _ = plan(curve, INTERVALS[arm])
    old = read(source / f'native-{base["seed"]}/fit.json')
    check(history(rows) == curve and all(r["checkpointed"] is (r["epoch"] in saved) for r in rows)
          and raw["completed_epochs"] == old["epochs"] and raw["updates"] == curve[-1][1],
          "validation history or save cadence changed")
    latest, previous = [invoke(args.release / "tabrivet", "inspect", dest / f"{key}.safetensors")
                        for key in ("latest", "previous")]
    check(latest["progress"]["completed_epochs"] == len(curve)
          and latest["progress"]["settings"].get("checkpoint_epochs", 1) == INTERVALS[arm],
          "final progress")
    record.update(score(source, dest, args.release, base, task))
    values = np.fromfile(dest / "score.bin", "<f8").reshape(-1, max(1, task["classes"]))
    check(quality(source, task, "native", values) == base["metrics"], "test score changed")
    serve = read(dest / "serve.json")
    return dict(**record, loop_s=loop, saves=raw["saves"], latest=latest["content_sha256"],
                previous_epoch=previous["progress"]["completed_epochs"],
                export_s=read(dest / "score.json")["wall_s"], clocks=fingerprint([serve["single"], serve["batch"]]))


def measure(args):
    from refit import inputs

    def workers():
        return [sha(args.release / p) for p in ("tabrivet", "examples/atlas_native")]

    pins = workers()
    refs = references()
    curves, recipes = prepare(args, refs)
    pairs = []
    for block, tag, order in schedule(tuple(INTERVALS), TASKS):
        pair = {arm: trial(args, tag, block, arm, refs[tag], curves[tag], recipes[tag]) for arm in order}
        pairs.append(dict(block=block, tag=tag, pair=pair))
        print(block, tag, "checked", flush=True)
    for name in TASKS:
        inputs(args.study / name, refs[name + "-42"][0])
    check(workers() == pins, "release changed")
    write(args.measure / "pairs.json", dict(protocol=sha(PROTOCOL), study=sha(STUDY), workers=pins,
                                           python=platform.python_version(), system=[platform.system(), platform.machine()],
                                           curves=curves, recipes=recipes, pairs=pairs))


def collect(args):
    root = args.collect
    root.mkdir(mode=0o700)
    check(not any(k.startswith("Malloc") for k in os.environ) and not pressure()
          and shutil.disk_usage(root).free > 1536*MIB, "allocator or headroom")
    cmd = [sys.executable, "-B", __file__, "--measure", root, "--study", args.study, "--release", args.release]
    stats = run(cmd, root, dict(os.environ, **dict.fromkeys(THREADS, "1")),
                timeout_s=1800, rss_mib=1024, reserve_mib=1024)
    write(root / "process.json", stats)
    check(stats["exit"] == 0 and stats["stop"] is None, str(stats))
    data = dict(process=stats, **read(root / "pairs.json"))
    validate(data)
    write(root / "checkpoints.json", data)
    print("Verified 48 pairs, 307,872 scored test rows and 61,440 timed requests")


def validate(data):
    runtime = read(HERE / "003.json")["manifest"]
    check(data.keys() == {"protocol", "study", "workers", "system", "python", "curves", "recipes", "pairs", "process"}
          and data["protocol"] == sha(PROTOCOL) and data["study"] == sha(STUDY)
          and data["system"] == runtime["system"] and data["python"] == runtime["python"]
          and len(data["workers"]) == len(set(data["workers"])) == 2 and all(map(valid_sha, data["workers"]))
          and fingerprint(data["curves"]) == EPOCHS and fingerprint(data["recipes"]) == RECIPES,
          "recipe, history, worker or runtime drift")
    refs = references()
    states = {k: {} for k in INTERVALS}
    seen, wall = set(), 0.
    for item, (block, tag, order) in zip(data["pairs"], schedule(tuple(INTERVALS), TASKS), strict=True):
        check(item.keys() == {"block", "tag", "pair"}
              and (item["block"], item["tag"], tuple(item["pair"])) == (block, tag, order), "pair order")
        task, ref = refs[tag]
        curve = data["curves"][tag]
        losses = [v["log_loss" if task["classes"] else "rmse"] for _, _, _, v in curve]
        for arm, row in item["pair"].items():
            check(row.keys() == {"wall_s", "cpu_s", "peak_bytes", "loop_s", "saves", "selected", "model",
                                 "trace", "latest", "previous_epoch", "answers", "clocks", "export_s", "serve_s", "serving"}
                  and row["model"] == ref["fit"]["content_sha256"] and row["answers"] == ref["answers_sha256"]
                  and row["trace"] == fingerprint(losses) and row["selected"] == ref["fit"]["selected"]
                  and row["selected"] == losses.index(min(losses)) + 1 and valid_sha(row["latest"])
                  and states[arm].setdefault(tag, row["latest"]) == row["latest"], "state, validation or outputs")
            saves = row["saves"]
            saved, exports = plan(curve, INTERVALS[arm])
            check(saves.keys() == {"checkpoints", "exports", "elapsed_seconds"}
                  and all(type(saves[k]) is int for k in ("checkpoints", "exports"))
                  and (saves["checkpoints"], saves["exports"]) == (len(saved), exports)
                  and row["previous_epoch"] == ([0] + saved)[-2] and positive(saves["elapsed_seconds"])
                  and saves["elapsed_seconds"] <= row["loop_s"] <= row["wall_s"], "save schedule or clocks")
            check(all(positive(row[k]) for k in ("wall_s", "loop_s", "cpu_s", "export_s", "serve_s"))
                  and type(row["peak_bytes"]) is int and row["peak_bytes"] > 0
                  and valid_sha(row["clocks"]) and row["clocks"] not in seen, "cost or repeated process")
            seen.add(row["clocks"])
            s = row["serving"]
            check(s.keys() == ref["serving"].keys()
                  and clocks(dict(**s, single_zeros=0, batch_zeros=0)) <= row["serve_s"] * 1e9, "serving wall")
            wall += row["wall_s"] + row["export_s"] + row["serve_s"]
    archived = {k: [states["one"][k], r["fit"]["content_sha256"]] for k, (_, r) in refs.items()}
    check(fingerprint(archived) == ORIGINAL and fingerprint(states["five"]) == FIVE, "final checkpoint content")
    proc = data["process"]
    check(proc.keys() == {"exit", "stop", "wall_s", "samples", "sampled_group_bytes", "minimum_free_bytes"}
          and all(type(proc[k]) is int for k in ("exit", "samples", "sampled_group_bytes", "minimum_free_bytes"))
          and proc["exit"] == 0 and proc["stop"] is None and wall <= proc["wall_s"] <= 1802
          and proc["samples"] > 0 and 0 < proc["sampled_group_bytes"] < 1024*MIB
          and proc["minimum_free_bytes"] >= 1024*MIB, "process guard")
    return refs


def decision(name, pairs):
    wins = dict.fromkeys(INTERVALS, 0)
    before, delta, growth = [], [], []
    for p in pairs:
        a, b = p["one"], p["five"]
        before.append(Decimal(str(a["wall_s"])))
        delta.append(before[-1] - Decimal(str(b["wall_s"])))
        growth.append(b["peak_bytes"] - a["peak_bytes"])
        wins[next(iter(p))] += int(delta[-1] > 0)
    saved, wall, extra = median(delta), median(before), median(growth)
    if name in TASKS[:2]:
        ok = min(wins.values()) >= 4 and 4*saved >= wall and 10*saved >= 1
    else:
        ok = -10*saved <= max(wall, 1)
    return ok and extra <= 2*MIB, saved, saved/wall, extra/MIB, list(wins.values())


def render(data):
    refs = validate(data)
    pairs = {k: [p["pair"] for p in data["pairs"] if p["tag"].startswith(k + "-")] for k in TASKS}
    results = {k: decision(k, v) for k, v in pairs.items()}
    yield "# Saving every five epochs · paired fit costs"
    yield ""
    if all(r[0] for r in results.values()):
        yield "**The longer interval qualified for short runs that can afford extra replay.**"
    else:
        yield "**The longer interval missed the rule for recommending it on short runs.**"
    yield ("The default saves every epoch. With the longer interval, a hard stop can cost up to four "
           "additional full epochs. Both paths save on a graceful pause or at the end of training.")
    yield ""
    yield "## Every epoch → every fifth epoch"
    yield ""
    yield ("Twelve fresh pairs per split, four per seed. Savings and peak changes are medians of paired "
           "differences. Percentages divide savings by the original median. Wins count faster fits with "
           "the original first / the longer interval first. Bike and Bank check for slowdowns.")
    yield ""
    yield "| Main split | Test mean · both | Saved s | Faster | Peak Δ MiB | Rule met? |"
    yield "|---|---:|---:|---:|---:|---|"
    for key, (ok, saved, fraction, delta, wins) in results.items():
        metric = refs[key + "-42"][0]["primary"]
        value = mean(row["metrics"][metric] for task, row in refs.values() if task["id"] == key)
        yield (f'| {NAMES[key]} | {METRICS[metric]} {value:.6f} | {saved:.3f} ({fraction:.1%}) | '
               f'{wins[0]}/6 · {wins[1]}/6 | {delta:+.3f} | {"Yes" if ok else "No"} |')
    yield ""
    yield ("Median (range). Wall covers the whole fit process. The timed loop includes validation and saves; "
           "it excludes startup, input checks and the initial checkpoint. Save time includes rotation, "
           "serialization, synchronization and model export. CPU is process user plus system time.")
    yield ""
    yield "| Split · interval | Fit s | Loop s | Saving s | CPU s | Fit MiB |"
    yield "|---|---|---|---|---|---|"

    def span(xs):
        v = list(xs)
        return f"{median(v):.3f} ({min(v):.3f}–{max(v):.3f})"

    for key, group in pairs.items():
        for arm, n in INTERVALS.items():
            rows = [p[arm] for p in group]
            yield (f'| {NAMES[key]} · {n} | {span(r["wall_s"] for r in rows)} | {span(r["loop_s"] for r in rows)} | '
                   f'{span(r["saves"]["elapsed_seconds"] for r in rows)} | {span(r["cpu_s"] for r in rows)} | '
                   f'{span(r["peak_bytes"]/MIB for r in rows)} |')
    yield ""
    yield ("Each block committed 392 → 82 recovery checkpoints and 241 → 71 best exports after initialization. "
           "All 96 fits matched the archived validation history, final training state apart from the interval "
           "field, selected weights, predictions and metrics. This includes 307,872 test rows with repeats.")
    yield ""
    yield "## Serving after reload"
    yield ""
    yield ("The reader does not use the training interval. Warm p95 in µs per call, median (range) over "
           "processes. All 61,440 timed calls and 12,384 probe rows were checked.")
    yield ""
    yield "| Split · interval | One row | 64 rows | Serving MiB |"
    yield "|---|---|---|---|"
    for key, group in pairs.items():
        for arm, n in INTERVALS.items():
            rows = [p[arm]["serving"] for p in group]
            yield (f'| {NAMES[key]} · {n} | {span(r["single_ns"][1]/1000 for r in rows)} | '
                   f'{span(r["batch_ns"][1]/1000 for r in rows)} | {span(r["peak_rss_bytes"]/MIB for r in rows)} |')
    yield ""
    yield "[Protocol](checkpoints.md) · [Observations](checkpoints.json) · [Replay](README.md#replay)"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    for name in ("collect", "measure", "input"):
        mode.add_argument("--" + name, type=resolve)
    cli.add_argument("--study", type=resolve)
    cli.add_argument("--release", type=resolve)
    args = cli.parse_args()
    if (args.measure or args.collect) and not (args.study and args.release):
        cli.error("collection requires --study and --release")
    if args.measure:
        measure(args)
    elif args.collect:
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
        collect(args)
    else:
        body = "\n".join(render(read(args.input or HERE / "checkpoints.json"))) + "\n"
        if args.input:
            print(body, end="")
        else:
            check(body == (HERE / "checkpoints-scores.md").read_text(encoding="utf-8"), "checkpoint report drift")
            print("Verified 48 checkpoint pairs, final training state and all four cost decisions")
