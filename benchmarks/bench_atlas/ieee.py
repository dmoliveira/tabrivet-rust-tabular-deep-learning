"""Extend the IEEE-CIS screen without replacing its compacted seed-42 observations."""
import argparse
import os
from pathlib import Path

import numpy as np

from collect import CLI, NATIVE, SEEDS, TREE, dense_fit, digest, encoded, worker, write
from evidence import HERE, check, exact, read
from splits import PARTS, resolve
from study import check_trees
from tables import prepare_table
from verify import record


def fit(folder, info, seeds, original, previous):
    for seed in seeds:
        dense_fit(folder, info, seed, False)
    encoded(folder, info, seed=seeds[0])
    if original:
        check(read(folder / "encoded.json")["hashes"] == original["input"]["hashes"],
              "original encoding drift")
    entries = []
    for i, seed in enumerate(seeds):
        order = ("native", "tree") if i % 2 == 0 else ("tree", "native")
        entries.extend((engine, seed) for engine in order)
    if not original:
        entries.append(("linear", None))
    evaluate(folder, info, entries, original, previous, [])


def evaluate(folder, info, entries, original, previous, rows):
    """Record each completed comparison before starting the next process."""
    for entry in entries:
        dest, _, execute = worker(folder, entry)
        if entry[0] != "native":
            dest.mkdir()
            write(dest / "fit.json", execute("fit"))
        for action in ("score", "serve"):
            write(dest / f"{action}.json", execute(action))
        row = record(folder, info, entry, previous)
        if entry[0] != "linear":
            check(exact(row["probe"]), "request drift")
        if entry[0] == "native":
            check(exact(row["raw_vs_encoded"]), "prediction drift")
        if not original:
            pred = np.fromfile(dest / "score.bin", "<f8").reshape(-1, 2)
            y = np.fromfile(folder / "test.y", "<f4")
            top = np.argsort(-pred[:, 1], kind="stable")[:len(y) // 100]
            row["review_hits"] = int(y[top].sum())
        rows.append(row)
        write(dest / "checked.json", row)
        print(folder.name, *entry, "verified", flush=True)
    write(folder / "results.json", rows)


def main(args):
    original = read(HERE / "results.json")["main"]["ieee"]
    api = read(HERE / "direct.json")
    workers = dict(original=NATIVE, dmatrix=TREE, cli=CLI, previous=args.previous / CLI.name)
    pins = {k: digest(p) for k, p in workers.items()}
    check(pins["cli"] != pins["previous"], "expected different CLI revisions")
    check(digest(Path(os.environ["ATLAS_XGBOOST"])) == api["libraries"]["3.4.1"], "tree library")
    args.output.mkdir(parents=True, exist_ok=True)
    folder = args.output / args.arm
    check(not folder.exists(), "inspect existing results before continuing")
    baseline = args.arm == "original"
    if baseline:
        info = prepare_table("ieee", args.data, folder)
    else:
        from ieee_features import prepare
        info = prepare(args.output / "original", folder, args.history, original)
    for part in PARTS:
        expected = original["partitions"][part]
        keys = list(expected) if baseline else ("rows", "ordered_ids_sha256", "counts")
        check(all(info["partitions"][part][k] == expected[k] for k in keys)
              and digest(folder / f"{part}.y") == original["input"]["hashes"][f"{part}.y"],
              "row or label drift")
    seeds = SEEDS[1:] if baseline else SEEDS
    write(folder / "workers.json", dict(protocol=digest(HERE / "ieee.md"), workers=pins))
    fit(folder, info, seeds, original if baseline else None, args.previous)
    check_trees(args, [folder], selected=seeds)
    check(pins == {k: digest(p) for k, p in workers.items()}, "worker changed")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=resolve)
    cli.add_argument("arm", choices=("original", "current", "history"))
    cli.add_argument("--data", type=resolve)
    cli.add_argument("--history", type=resolve, help="Rust atlas_prior worker for the history arm")
    for arg in ("previous", "old-xgb", "xgb"):
        cli.add_argument("--" + arg, type=resolve, required=True)
    args = cli.parse_args()
    if (args.arm == "original" and not args.data) or (args.arm == "history") != bool(args.history):
        cli.error("original needs --data; only history needs --history")
    main(args)
