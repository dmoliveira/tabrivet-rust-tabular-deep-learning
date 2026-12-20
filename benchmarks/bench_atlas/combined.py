"""Fit the combined encoding and the earlier tree control on pinned expanded tables."""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile, mkdtemp

import numpy as np

from collect import CLI, NATIVE, dense_fit, digest, encoded, run
from combined_report import TASKS
from compact import identity
from evidence import HERE, SEEDS, check, exact, read
from refit import check_libraries, inputs, libraries, preserve_partial, tag, tree
from refit_compare import trace
from refit_replay import trees
from splits import PARTS, recipe, resolve
from verify import check_native, quality


def publish(path, data):
    """Commit a complete manifest once, without replacing another process's result."""
    f = NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False)
    tmp = Path(f.name)
    try:
        with f:
            json.dump(data, f, allow_nan=False, separators=(",", ":"))
            f.write("\n")
        os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def archive(parent, paths):
    files = [p for p in paths if p.exists()]
    if files:
        target = Path(mkdtemp(dir=parent, prefix="interrupted-"))
        for path in files:
            path.rename(target / path.name)


def recover_manifest(path):
    if path.exists():
        try:
            read(path)
        except json.JSONDecodeError:
            archive(path.parent, [path])


def source_inputs(source, baseline, expanded):
    info = inputs(source, expanded)
    for part in PARTS:
        check(expanded["partitions"][part]["ordered_ids_sha256"] ==
              baseline["partitions"][part]["ordered_ids_sha256"] and
              expanded["input"]["hashes"][part + ".y"] == baseline["input"]["hashes"][part + ".y"],
              "expansion changed rows or targets")
    for row in expanded["runs"]:
        path = source / tag(row)
        ref = row["fit"]
        if row["engine"] == "native":
            check(identity(path / "best.safetensors") == ref["content_sha256"], "scalar model")
        else:
            model = "trees.ubj" if row["engine"] == "tree" else "model.npz"
            check(digest(path / model) == ref["model_sha256"], "control model")
    return info


def combined_schema(original, baseline, info):
    new = deepcopy(info)
    ramps = [r for r in baseline["runs"] if r["engine"] == "ramps"]
    check([r["seed"] for r in ramps] == SEEDS, "original ramps")
    for r in ramps:
        file = original / (tag(r) + ".yaml")
        check(digest(file) == r["fit"]["recipe_sha256"], "original recipe")
        old = read(file)["schema"]
        bins = old["piecewise_bins"]
        check(len(bins) == 8 and bins == dict.fromkeys(old["features"], 16)
              and old["features"] == info["schema"]["features"][:8], "unexpected ramp columns")
        check(new["schema"].setdefault("piecewise_bins", bins) == bins, "inconsistent recipes")
    return new


def networks(args, name, dest, info, baseline):
    new = combined_schema(args.study / name, baseline, info)
    if not (dest / "split.json").exists():
        publish(dest / "split.json", new)
    check(read(dest / "split.json") == new, "combined split changed")
    for part in PARTS:
        for suffix in (".csv", ".y"):
            file = part + suffix
            path = dest / file
            if not path.exists():
                path.symlink_to(args.expanded / name / file)
            check(path.samefile(args.expanded / name / file), "input changed on resume")
    for seed in SEEDS:
        folder = dest / f"native-{seed}"
        if not (folder / "fit.json").exists():
            dense_fit(dest, new, seed, False)
        file = folder.with_suffix(".yaml")
        config = read(file)
        check(digest(file) == read(folder / "fit.json")["recipe_sha256"] and
              config["schema"].pop("piecewise_bins") == new["schema"]["piecewise_bins"]
              and config == recipe(info, seed, False), "recipe changed beyond bins")
    if args.resume:
        recover_manifest(dest / "encoded.json")
    if not (dest / "encoded.json").exists():
        if args.resume:
            archive(dest, [dest / (part + ".f32") for part in (*PARTS, "probe")])
        encoded(dest, new)
    matrix = read(dest / "encoded.json")
    for key, pin in matrix["hashes"].items():
        check(digest(dest / key) == pin, "changed encoding")
    for seed in SEEDS:
        folder = dest / f"native-{seed}"
        if not (folder / "score.json").exists():
            result = run(NATIVE, "score", dest, folder / "best.safetensors", str(matrix["width"]),
                         "0", "--output", folder / "score.bin")
            publish(folder / "score.json", result)
        if not (folder / "current.csv").exists() or not (folder / "previous.csv").exists():
            if args.resume:
                archive(folder, [folder / "current.csv", folder / "previous.csv"])
            values = np.fromfile(folder / "score.bin", "<f8").reshape(-1, 1)
            parity = check_native(dest, info, ("native", seed), args.current, values)
            check(exact(parity["raw_vs_encoded"]), "CSV disagreement")


def record(arm, source, info, folder, seed):
    native = arm == "native"
    path = folder / f"{arm}-{seed}"
    model = path / ("best.safetensors" if native else "trees.ubj")
    fit = read(path / "fit.json")
    values = np.fromfile(path / "score.bin", "<f8").reshape(-1, 1)
    check(read(path / "score.json")["rows"] == len(values), "score coverage")
    validation = trace(path, fit, "rmse")
    item = dict(seed=seed, epochs=fit["epochs"], selected=fit["selected"], validation=min(validation),
                metrics=quality(source, info, arm, values), wall_s=fit["wall_s"],
                peak_rss_bytes=fit["peak_rss_bytes"], model_bytes=model.stat().st_size,
                answers_sha256=digest(path / "score.bin"))
    if native:
        csv = path / "current.csv"
        check(digest(csv) == digest(path / "previous.csv") and
              np.array_equal(np.loadtxt(csv, skiprows=1), values[:, 0]), "CSV disagreement")
        check(digest(path.with_suffix(".yaml")) == fit["recipe_sha256"], "changed recipe")
        item.update(model=identity(model), recipe=fit["recipe_sha256"], csv=digest(csv))
    else:
        check(fit["version"] == [3, 2, 0] and read(path / "replay.json")["rows"] == len(values)
              and digest(path / "replay.bin") == item["answers_sha256"], "tree version or replay")
        item.update(model=digest(model), version=fit["version"])
    return item


def manifest(args):
    pins = dict(protocol=digest(HERE / "combined.md"), reference=digest(HERE / "results.json"))
    if args.arm == "native":
        pins.update(cli=digest(CLI), native=digest(NATIVE), current=digest(args.current / CLI.name))
        check(pins["cli"] != pins["current"], "same CLI")
    else:
        pins.update(worker=digest(args.worker), libraries={k: digest(v) for k, v in libraries(args).items()})
    return pins


def records(arm, source, info, folder, *, save=False):
    rows = [record(arm, source, info, folder, seed) for seed in SEEDS]
    path = folder / "records.json"
    if save and not path.exists():
        publish(path, rows)
    check(read(path) == rows, "cached records differ from checkpoints, scores or metrics")
    pins = dict(task=info["id"], split=digest(source / "split.json"),
                worker=digest(folder.parent / "pins.json"), records=digest(path))
    binding = folder / "binding.json"
    if save and not binding.exists():
        publish(binding, pins)
    check(read(binding) == pins, "task, partition or worker changed")
    return rows


def collect(args):
    study = read(HERE / "results.json")
    root = args.output / args.arm
    root.mkdir(exist_ok=args.resume, parents=True)
    pins = manifest(args)
    if args.arm == "tree":
        check_libraries(args)
        sys.path.insert(0, str(args.old_xgb))
        import xgboost
        check(xgboost.__version__ == "3.2.0" and digest(Path(xgboost.core._LIB._name)) ==
              pins["libraries"]["3.2.0"], "tree verifier")
    if not (root / "pins.json").exists():
        publish(root / "pins.json", pins)
    check(read(root / "pins.json") == pins, "changed workers")
    for name in TASKS:
        source = args.expanded / name
        baseline, expanded = study["main"][name], study["followup"][name]
        info = source_inputs(source, baseline, expanded)
        folder = root / name
        folder.mkdir(exist_ok=True)
        if (folder / "binding.json").exists():
            records(args.arm, source, info, folder)
            print(name, args.arm, "cached fits verified", flush=True)
            continue
        if args.resume:
            for seed in SEEDS:
                dest = folder / f"{args.arm}-{seed}"
                for part in ("fit", "score", "replay"):
                    recover_manifest(dest / (part + ".json"))
                preserve_partial(dest)
        if args.arm == "native":
            networks(args, name, folder, info, baseline)
        else:
            for seed in SEEDS:
                dest = folder / f"tree-{seed}"
                dest.mkdir(exist_ok=True)
                tree(args, source, dest, [str(expanded["input"]["width"]), "0"], seed, worker=args.worker)
        if args.arm == "tree":
            check(trees(xgboost, expanded, source, folder) ==
                  {s: [digest(folder / f"tree-{s}" / file) for file in ("trees.ubj", "score.bin")]
                   for s in SEEDS}, "seed or test replay")
        check(manifest(args) == pins, "worker changed during collection")
        records(args.arm, source, info, folder, save=True)
        print(name, args.arm, "checked", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("expanded", type=resolve)
    parser.add_argument("output", type=resolve)
    parser.add_argument("--resume", action="store_true", help="verify completed fits and archive unfinished files")
    arms = parser.add_subparsers(dest="arm", required=True)
    native = arms.add_parser("native")
    native.add_argument("study", type=resolve)
    native.add_argument("current", type=resolve)
    old = arms.add_parser("tree")
    for key in ("worker", "old_xgb", "xgb"):
        old.add_argument(key, type=resolve)
    collect(parser.parse_args())
