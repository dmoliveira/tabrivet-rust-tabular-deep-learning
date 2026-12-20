"""Rebuild the original Olist split, then compare routes and lagged deliveries."""
import argparse
import csv
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

from collect import CLI, NATIVE, TREE, digest, run, write
from direct import build
from evidence import HERE, SEEDS, VERSIONS, check, extract, read, sha, validate_task
from ieee import fit
from ieee_report import rows
from ieee_serve import measure_pairs, prepare as probe
from olist_features import KEYS, prepare
from olist_report import ARMS, validate, validate_slices
from splits import PARTS, recipe, resolve
from study import check_trees
from tables import prepare_table
from verify import clock_summary, ranking, record


def bindings(args, protocol="olist.md"):
    api = read(HERE / "direct.json")
    libs = [p / "xgboost/lib" / Path(os.environ["ATLAS_XGBOOST"]).name for p in (args.old_xgb, args.xgb)]
    check(all(digest(p) == api["libraries"][v] for p, v in zip(libs, VERSIONS, strict=True))
          and Path(os.environ["ATLAS_XGBOOST"]).samefile(libs[1]), "tree library changed")
    workers = dict(original=NATIVE, dmatrix=TREE, cli=CLI, previous=args.previous / CLI.name)
    check(digest(workers["previous"]) != digest(CLI), "expected distinct CLI revisions")
    return dict(protocol=sha(HERE / protocol), main=sha(HERE / "results.json"),
                workers={k: digest(p) for k, p in workers.items()})


def check_inputs(folder, info, base):
    for part in PARTS:
        item = info["partitions"][part]
        check(all(item[k] == base["partitions"][part][k] for k in ("rows", "ordered_ids_sha256", "counts"))
              and digest(folder / f"{part}.csv") == item["csv_sha256"]
              and digest(folder / f"{part}.y") == base["input"]["hashes"][f"{part}.y"],
              "Olist split, source or target drift")


def train(args):
    base = read(HERE / "results.json")["main"]["olist"]
    spec = bindings(args)
    folder = args.study / args.arm
    args.study.mkdir(parents=True, exist_ok=True)
    check(not folder.exists(), "inspect existing results before continuing")
    original = args.arm == "original"
    if original:
        info = prepare_table("olist", args.data, folder)
        check(info["partitions"] == base["partitions"], "original CSV drift")
    else:
        info = prepare(args.data, folder, base, args.history)
    check_inputs(folder, info, base)
    write(folder / "workers.json", spec)
    seeds = SEEDS[1:] if original else SEEDS
    fit(folder, info, seeds, base if original else None, args.previous)
    check_trees(args, [folder], selected=seeds)
    check(bindings(args) == spec, "training worker changed")


def check_shared(study):
    """Only the nine history columns may change between Route and Prior deliveries."""
    extra = [f"{key}_{stat}" for key in KEYS for stat in ("count", "mean", "slack")]
    for part in PARTS:
        with (study / f"route/{part}.csv").open(encoding="utf-8", newline="") as left, \
             (study / f"history/{part}.csv").open(encoding="utf-8", newline="") as right:
            route, history = csv.reader(left), csv.reader(right)
            header = next(route)
            check(len(header) == 14 and next(history) == header + extra, "history schema drift")
            for a, b in zip(route, history, strict=True):
                check(len(a) == len(header) and len(b) == len(header) + len(extra)
                      and a == b[:len(a)], f"{part}: changed route features")


def verify_run(folder, row, y, *, archived):
    """Reconstruct all scores, model identities and selected epochs from local files."""
    engine, seed = row["engine"], row["seed"]
    dest = folder / (f"{engine}-{seed}" if seed else engine)
    info = read(folder / "split.json")
    actual = record(folder, info, (engine, seed), None)
    if engine == "native":
        # The header alone can survive a damaged tensor payload. Ask Rust to
        # verify shapes, metadata and all tensors against the saved identity.
        inspected = run(CLI, "inspect", dest / "best.safetensors")
        check(inspected["content_sha256"] == row["fit"]["content_sha256"], "neural model drift")
        path = folder / f"native-{seed}.yaml"
        check(read(path) == recipe(info, seed, False) and digest(path) == row["fit"]["recipe_sha256"],
              "changed training recipe")
        check(digest(dest / "current.csv") == digest(dest / "previous.csv") == row["previous_sha256"],
              "CLI replay drift")
    if archived:
        # Fresh replays must reconstruct the screen, but cannot reproduce its clocks.
        # Always report the original timings, including the original ridge control.
        actual.pop("serving")
        for k in ("wall_s", "peak_rss_bytes"):
            actual["fit"][k] = row["fit"][k]
    check(all(row[k] == v for k, v in actual.items()), "fit, model or test score drift")
    values = np.fromfile(dest / "score.bin", "<f8").reshape(len(y), 2)
    top = np.argsort(-values[:, 1], kind="stable")[:len(y) // 100]
    hits = int(y[top].sum())
    check(row.setdefault("review_hits", hits) == hits, "order review mismatch")


def assemble(args):
    main = read(HERE / "results.json")
    base = main["main"]["olist"]
    spec = read(args.study / "original/workers.json")
    check(spec["main"] == sha(HERE / "results.json") and spec["protocol"] == sha(HERE / "olist.md"),
          "study drift")
    check(digest(CLI) == spec["workers"]["cli"], "use the same ATLAS_BIN as for fitting")
    check_shared(args.study)
    windows = read(args.study / "route/windows.json")
    check(windows == read(args.study / "history/windows.json"), "different cutoff counts")
    check_inputs(args.original, base, base)
    old = extract(args.original)
    validate_task("olist", old, main["catalogue"])
    check(old["partitions"] == base["partitions"] and old["input"]["hashes"] == base["input"]["hashes"]
          and old["inplace"] == base["inplace"], "original replay drift")
    arms = {}
    for key in ARMS:
        folder = args.study / key
        check(read(folder / "workers.json") == spec, "different training workers")
        task = extract(folder)
        check_inputs(folder, task, base)
        for file, pin in task["input"]["hashes"].items():
            check(digest(folder / file) == pin, "encoded channel drift")
        if key == "original":
            task["runs"] = base["runs"] + task["runs"]
            for version, screen in zip(task["inplace"], base["inplace"], strict=True):
                check(version["version"] == screen["version"], "runtime drift")
                version["checks"] = screen["checks"] + version["checks"]
        validate_task("olist", task, main["catalogue"], base, full_schedule=True)
        y = np.fromfile(folder / "test.y", "<f4")
        for row in task["runs"]:
            archived = key == "original" and row["seed"] in (42, None)
            verify_run(args.original if archived else folder, row, y, archived=archived)
        arms[key] = task
    return dict(**spec, windows=windows, prior=read(args.study / "history/prior.json"), arms=arms)


def serve(args):
    data = assemble(args)
    serve_pairs(args, data, ("route", "history"), "olist.json", validate)


def serve_pairs(args, data, arms, filename, validator):
    """Keep the serving schedule and raw timing receipts identical across Olist schedules."""
    api = read(HERE / "direct.json")
    check(args.header.name == "c_api.h" and digest(args.header) == api["header_sha256"], "C API header")
    check(digest(args.optimized) != data["workers"]["original"], "use the optimized serving worker, not the training build")
    out = args.output
    out.mkdir(parents=True)
    direct, lib = build(out, args.header, args.xgb, "3.4.1")
    check(lib == api["libraries"]["3.4.1"], "serving runtime")
    data.update(library=lib, header=api["header_sha256"], trials={})
    data["workers"].update(optimized=digest(args.optimized), direct=digest(direct))
    for arm in arms:
        data["trials"][arm] = [probe(args.study / arm, data["arms"][arm], out / arm / str(seed),
                                     seed, args.optimized) for seed in SEEDS]
    measure_pairs(data["trials"], out, args.optimized, direct)
    check(digest(args.optimized) == data["workers"]["optimized"] and digest(direct) == data["workers"]["direct"],
          "serving worker changed")
    validator(data, read(HERE / "results.json"))
    with (out / filename).open("x", encoding="utf-8") as handle:
        json.dump(data, handle, allow_nan=False, separators=(",", ":"))
        handle.write("\n")
    write(out / "timings.json", timing_receipt(out / filename, data))


def timing_receipt(path, data):
    """Bind even native samples that have no effect on the reported quantiles."""
    files = {}
    for key, trials in data["trials"].items():
        for trial in trials:
            for i, pair in enumerate(trial["pairs"]):
                for engine in pair:
                    name = f'{key}/{trial["seed"]}/{engine}/pair-{i}.json'
                    files[name] = digest(path.parent / name)
    return dict(study=sha(path), files=files)


def seller_groups(folder, data):
    """Post-hoc slices only. Leave the frozen experiment and prediction files intact."""
    frame = pd.read_csv(folder / "history/test.csv", usecols=["target", "seller_count", "sellers"])
    y = np.fromfile(folder / "history/test.y", "<f4")
    check(np.array_equal(y, frame.target), "seller slice alignment")
    n, depth = (np.rint(np.expm1(frame[k].to_numpy())) for k in ("sellers", "seller_count"))
    masks = {"single": n == 1, "multiple": n > 1, "none": depth == 0,
             "few": (depth > 0) & (depth < 10), "many": depth >= 10}
    groups = {k: dict(rows=int(mask.sum()), late=int(y[mask].sum())) for k, mask in masks.items()}
    for key in ("route", "history"):
        scores = []
        for run in rows(data["arms"][key], "native"):
            path = folder / key / f'native-{run["seed"]}/score.bin'
            check(digest(path) == run["answers_sha256"], "slice score drift")
            scores.append(np.fromfile(path, "<f8").reshape(len(y), 2)[:, 1])
        for name, mask in masks.items():
            groups[name][key] = ([ranking(y[mask], score[mask])["ap"] for score in scores]
                                 if groups[name]["late"] else None)
    return groups


def check_clocks(path, data, study):
    check(read(path.parent / "timings.json") == timing_receipt(path, data), "timing receipt mismatch")
    check(digest(path.parent / "3.4.1/worker") == data["workers"]["direct"], "in-place worker drift")
    for key, trials in data["trials"].items():
        for trial in trials:
            for engine, ref in trial["probes"].items():
                root = path.parent / key / str(trial["seed"]) / engine
                source = study / key / f'{engine}-{trial["seed"]}'
                model = "best.safetensors" if engine == "native" else "trees.ubj"
                check(digest(root / model) == digest(source / model)
                      and digest(root / "probe.f32") == ref["probe"]
                      and digest(root / "serve.bin") == digest(source / "serve.bin") == ref["responses"],
                      "serving input drift")
                if engine == "native":
                    check(digest(root / "optimized.bin") == ref["scores"], "optimized scores")
            for i, pair in enumerate(trial["pairs"]):
                for engine, saved in pair.items():
                    root = path.parent / key / str(trial["seed"]) / engine
                    raw = read(root / f"pair-{i}.json")
                    if engine == "native":
                        check(digest(root / f"pair-{i}.bin") == trial["probes"][engine]["responses"],
                              "serving output drift")
                        times = [raw["first_ns"], raw["load_ns"], *raw["single"], *raw["batch"]]
                        check(all(type(t) is int and t > 0 for t in times)
                              and sum(times) <= raw["wall_s"] * 1e9, "invalid raw timing")
                        raw = dict(**clock_summary(raw), wall_s=raw["wall_s"])
                    check(math.isfinite(raw["wall_s"]) and raw == saved, "serving cost drift")


def audit(args):
    """Verify saved results and raw timings without re-running any model."""
    data = read(args.input)
    validate(data, read(HERE / "results.json"))
    for k, v in assemble(args).items():
        if k == "workers":
            check(all(data[k][name] == pin for name, pin in v.items()), "worker drift")
        else:
            check(data[k] == v, f"aggregate drift: {k}")
    check_clocks(args.input, data, args.study)
    extra = dict(study=sha(args.input), timings_sha256=sha(args.input.parent / "timings.json"),
                 groups=seller_groups(args.study, data))
    validate_slices(data, extra, args.input)
    if args.output:
        write(args.output, extra)
    else:
        check(extra == read(HERE / "olist-coverage.json"), "seller coverage drift")
    print("Verified 21 saved fits and review queues, 48 process records and seller coverage")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    fits = sub.add_parser("fit")
    fits.add_argument("arm", choices=ARMS)
    fits.add_argument("--history", type=resolve)
    service = sub.add_parser("serve")
    proof = sub.add_parser("audit")
    proof.add_argument("study", type=resolve)
    proof.add_argument("--original", type=resolve, required=True)
    proof.add_argument("--input", type=resolve, required=True)
    proof.add_argument("--output", type=resolve, help="write a new private seller diagnostic")
    for job, flags in ((fits, ("data", "old-xgb", "previous")),
                       (service, ("original", "output", "header", "optimized"))):
        job.add_argument("study", type=resolve)
        for key in ("xgb", *flags):
            job.add_argument("--" + key, type=resolve, required=True)
    args = cli.parse_args()
    if args.action == "fit":
        if (args.arm == "history") != bool(args.history):
            cli.error("supply --history only for the history recipe")
        train(args)
    elif args.action == "serve":
        serve(args)
    else:
        audit(args)
