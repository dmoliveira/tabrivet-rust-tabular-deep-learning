"""Replay the ESC-50 fold 2 XGBoost fit peak with two fixed workers and one library."""
import argparse
from importlib.metadata import version
import os
from pathlib import Path
import platform
import shutil
import signal
from statistics import median
import sys

from latency import BUILDS, HERE, STUDY, TREES
from atlas_paths import resolve
from cycle import THREADS, write
from cycle_guard import MIB, pressure, run
from cycle_records import fingerprint, positive, scalar_scores, signature
from evidence import check, read, sha, valid_sha

PROTOCOL = HERE / "esc-memory.md"
CURVE = "072c0c7cb76a497482ec666ced1a4c9ec045cd290622dfdb4e37d99a49b444ae"
ORDERS = (BUILDS, BUILDS[::-1]) * 3
PACKAGES = ("numpy", "scipy", "pandas", "scikit-learn")


def reference():
    task = read(STUDY)["main"]["esc2"]
    native, tree, _ = task["runs"]
    check(native["engine"] == "native" and tree["engine"] == "tree"
          and native["seed"] == tree["seed"] == 42, "reference workers")
    return task, native, tree


def prepare(data, folder, task, native):
    from collect import dense_fit, encoded
    from compact import identity
    from sensors import prepare_sensor

    info = prepare_sensor("esc2", data, folder)
    check(all(info[k] == task[k] for k in ("id", "partitions", "classes", "features", "source_sha256",
                                           "shared_recording_counts", "outer")), "changed sensor split")
    dense_fit(folder, info, 42, False)
    model = folder / "native-42/best.safetensors"
    check(sha(folder / "native-42.yaml") == native["fit"]["recipe_sha256"]
          and identity(model) == native["fit"]["content_sha256"], "preprocessing recipe or content")
    encoded(folder, info)
    info["input"] = read(folder / "encoded.json")
    check(signature(info) == signature(task), "encoded matrix drift")
    return dict(inputs=signature(info), recipe=sha(folder / "native-42.yaml"), model=identity(model))


def trial(worker, source, dest, task, tree):
    import numpy as np
    from collect import run as invoke
    from verify import quality

    dest.mkdir()
    model = dest / "trees.ubj"
    output = dest / "score.bin"
    args = [source, model, str(task["input"]["width"]), str(task["classes"]), "--seed", "42"]
    fit = invoke(worker, "fit", *args)
    write(dest / "fit.json", fit)
    curve = fit["validation_loss"]
    check(fingerprint(curve) == CURVE and fit["selected"] == curve.index(min(curve)) + 1
          and fit["epochs"] == len(curve) and fit["version"] == [3, 4, 1]
          and sha(model) == tree["fit"]["model_sha256"], "training drift")
    score = invoke(worker, "score", *args, "--output", output)
    write(dest / "score.json", score)
    check(score["rows"] == 400 and sha(output) == tree["answers_sha256"], "prediction drift")
    metrics = quality(source, task, "tree", np.fromfile(output, "<f8").reshape(400, 50))
    check(metrics == tree["metrics"], "quality drift")
    return dict(peak=fit["peak_rss_bytes"], wall_s=fit["wall_s"], score_s=score["wall_s"],
                selected=fit["selected"], epochs=fit["epochs"], curve=fingerprint(curve),
                model=sha(model), answers=sha(output), metrics=scalar_scores(tree))


def measure(args):
    from collect import CLI, NATIVE

    root = args.measure
    task, native, tree = reference()
    source = root / "esc2"
    workers = dict(zip(BUILDS, (args.original, args.current), strict=True))

    def pins():
        return dict(library=sha(Path(os.environ["ATLAS_XGBOOST"])), cli=sha(CLI), native=sha(NATIVE),
                    trees=[sha(p) for p in workers.values()])

    ids = pins()
    check(ids["library"] == read(HERE / "002.json")["manifest"]["workers"]["3.4.1"], "runtime drift")
    inputs = prepare(args.data, source, task, native)
    pairs = []
    for i, order in enumerate(ORDERS, 1):
        pair = {key: trial(workers[key], source, root / f"{i}-{key}", task, tree) for key in order}
        pairs.append(dict(pair=i, runs=pair))
        print(i, {k: r["peak"]/MIB for k, r in pair.items()}, flush=True)
    check(pins() == ids and all(sha(source / k) == v for k, v in task["input"]["hashes"].items()),
          "workers or encoded files changed")
    write(root / "pairs.json", dict(protocol=sha(PROTOCOL), study=sha(STUDY), workers=ids,
                                   python=platform.python_version(), packages={k: version(k) for k in PACKAGES},
                                   preparation=inputs, pairs=pairs))


def collect(args):
    check(not any(k.startswith("Malloc") for k in os.environ), "use standard allocator")
    root = args.collect
    root.mkdir(mode=0o700)
    check(not pressure() and shutil.disk_usage(root).free > 1408 * MIB, "insufficient headroom")
    env = dict(os.environ, **dict.fromkeys(THREADS, "1"), ATLAS_XGBOOST_VERSION="3.4.1")
    cmd = [sys.executable, "-B", Path(__file__), "--measure", root, "--data", args.data,
           "--original", args.original, "--current", args.current]
    stats = run(cmd, root, env, timeout_s=2400, rss_mib=1536, reserve_mib=1024)
    write(root / "process.json", stats)
    check(stats["exit"] == 0 and stats["stop"] is None, str(stats))
    result = dict(process=stats, **read(root / "pairs.json"))
    validate(result)
    write(root / "esc-memory.json", result)
    return result


def validate(data, *, published=False):
    task, native, tree = reference()
    meta = read(HERE / "002.json")["manifest"]
    pins = data["workers"]
    check(data.keys() == {"protocol", "study", "workers", "preparation", "python", "packages", "process", "pairs"}
          and data["protocol"] == sha(PROTOCOL) and data["study"] == sha(STUDY)
          and data["python"] == meta["python"] and data["packages"] == {k: meta["packages"][k] for k in PACKAGES}
          and pins.keys() == {"cli", "native", "trees", "library"} and pins["library"] == meta["workers"]["3.4.1"]
          and len(pins["trees"]) == len(set(pins["trees"])) == 2
          and all(map(valid_sha, [pins["cli"], pins["native"], *pins["trees"]])), "study or workers")
    if published:
        check(tuple(pins["trees"]) == TREES and pins["cli"] == meta["workers"]["cli"]
              and pins["native"] == meta["workers"]["atlas_native"], "release identity")
    check(data["preparation"] == dict(inputs=signature(task), recipe=native["fit"]["recipe_sha256"],
                                      model=native["fit"]["content_sha256"]), "split identity")
    wall = 0.
    for i, (pair, order) in enumerate(zip(data["pairs"], ORDERS, strict=True), 1):
        check(pair.keys() == {"pair", "runs"} and pair["pair"] == i and tuple(pair["runs"]) == order, "pair order")
        for r in pair["runs"].values():
            check(r.keys() == {"wall_s", "score_s", "peak", "selected", "epochs", "curve", "model", "answers", "metrics"}
                  and r["curve"] == CURVE and r["selected"] == tree["fit"]["selected"] == 137
                  and r["epochs"] == tree["fit"]["epochs"] == 157 and r["model"] == tree["fit"]["model_sha256"]
                  and r["answers"] == tree["answers_sha256"] and r["metrics"] == scalar_scores(tree)
                  and type(r["peak"]) is int and r["peak"] > 0 and positive(r["wall_s"]) and positive(r["score_s"]),
                  "fit, score or costs")
            wall += r["wall_s"] + r["score_s"]
    p = data["process"]
    check(p.keys() == {"exit", "stop", "samples", "wall_s", "sampled_group_bytes", "minimum_free_bytes"}
          and p["exit"] == 0 and p["stop"] is None and p["samples"] > 0 and wall <= p["wall_s"] <= 2402
          and p["minimum_free_bytes"] >= 1024*MIB and 0 < p["sampled_group_bytes"] < 1536*MIB, "resource guard")


def crosses(before, after):
    return after - before >= 16 * MIB and 10 * (after - before) >= before


def decision(pairs):
    counts = dict.fromkeys(BUILDS, 0)
    for pair in pairs:
        runs = pair["runs"]
        counts[next(iter(runs))] += int(crosses(*(runs[k]["peak"] for k in BUILDS)))
    peaks = [median(p["runs"][k]["peak"] for p in pairs) for k in BUILDS]
    return peaks, counts, crosses(*peaks) and min(counts.values()) >= 2


def render(data):
    (before, after), counts, found = decision(data["pairs"])
    yield "# ESC-50 fold 2 · XGBoost training memory"
    yield ""
    yield f'**The recurring flag {"reproduced" if found else "did not reproduce"}.**'
    yield (f'Median worker peak {before/MIB:.2f} → {after/MIB:.2f} MiB. '
           f'Both limits (+10% and +16 MiB) were crossed in {counts["original"]}/3 original-first '
           f'and {counts["002"]}/3 pass-002-first pairs. Both workers used XGBoost 3.4.1.')
    yield ""
    yield "| Pair | First worker | Fit peak MiB ↓ original → 002 | Fit wall s ↓ original → 002 |"
    yield "|---|---|---:|---:|"
    for p in data["pairs"]:
        a, b = (p["runs"][k] for k in BUILDS)
        yield (f'| {p["pair"]} | {next(iter(p["runs"]))} | {a["peak"]/MIB:.2f} → {b["peak"]/MIB:.2f} '
               f'| {a["wall_s"]:.3f} → {b["wall_s"]:.3f} |')
    yield ""
    r = data["pairs"][0]["runs"]["original"]["metrics"]
    yield (f'All 12 fits matched all 157 validation losses, the round-137 model and 400 × 50 test scores. '
           f'Accuracy {r["accuracy"]:.4f}, macro F1 {r["macro_f1"]:.6f}, log loss {r["log_loss"]:.6f}. '
           'Fit used 1,200 clips. Validation and test each had 400 and shared two recording IDs.')
    yield ""
    p = data["process"]
    yield (f'The group sample peaked at {p["sampled_group_bytes"]/MIB:.2f} MiB across preparation, training '
           f'and scoring ({p["wall_s"]:.2f} s overall). Fit wall includes startup and I/O. This one-seed '
           'comparison cannot establish equivalence or explain earlier peaks.')
    yield ""
    yield "[Protocol](esc-memory.md) · [Measurements](esc-memory.json) · [Reproduction](README.md)"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    for action in ("input", "collect", "measure"):
        mode.add_argument("--" + action, type=resolve)
    for name in ("original", "current", "data"):
        cli.add_argument("--" + name, type=resolve)
    args = cli.parse_args()
    if (args.collect or args.measure) and not all((args.data, args.original, args.current)):
        cli.error("measurement requires --data, --original and --current")
    if args.measure:
        measure(args)
    else:
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
        payload = collect(args) if args.collect else read(args.input or HERE / "esc-memory.json")
        validate(payload, published=not (args.collect or args.input))
        text = "\n".join(render(payload)) + "\n"
        if args.collect or args.input:
            print(text, end="")
        else:
            check(text == (HERE / "esc-memory-scores.md").read_text(encoding="utf-8"), "ESC report drift")
            print("Verified six ESC-50 fit pairs, both process orders and the training memory check")
