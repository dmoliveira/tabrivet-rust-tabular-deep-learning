"""Run the frozen 32-unit fits, then compare saved deployments on validation inputs."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
from time import perf_counter

import numpy as np

from collect import CLI, ENV, NATIVE, TREE, dense_fit, digest, encoded, run, write
from compact_report import BLOCKS, TASKS, deployments, orders
from direct import build
from evidence import HERE, RAMPS, SEEDS, check, exact, read
from splits import PARTS, recipe, resolve
from verify import clock_summary, collect_predictions


def identity(model):
    with model.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        check(0 < size < 1 << 24, "invalid SafeTensors header")
        return json.loads(f.read(size))["__metadata__"]["sha256"]


def check_baseline(task, selected):
    # A fresh study has its own wall times, latency samples and peak RSS.
    engine, seed = selected["engine"], selected["seed"]
    old, = [r for r in task["runs"] if r["engine"] == engine and r["seed"] == seed]
    pins = ("model_sha256", "version") if engine == "tree" else ("content_sha256", "recipe_sha256")
    check(all(selected["fit"][k] == old["fit"][k] for k in (*pins, "selected", "epochs"))
          and selected["answers_sha256"] == old["answers_sha256"], "original fit drift")


def fit(source, folder, task, previous):
    folder.mkdir()
    name = task["id"]
    info = read(source / "split.json")
    check(info["id"] == name and info["partitions"] == task["partitions"], "split drift")
    for part in PARTS:
        for suffix, pin in ((".csv", task["partitions"][part]["csv_sha256"]),
                            (".y", task["input"]["hashes"][part + ".y"])):
            filename = part + suffix
            shutil.copyfile(source / filename, folder / filename)
            check(digest(folder / filename) == pin, "row or label drift")
    write(folder / "split.json", info)
    encodings = (False, True) if name in RAMPS else (False,)
    for seed in SEEDS:
        for ramps in encodings:
            engine = "ramps" if ramps else "native"
            old, = [r for r in task["runs"] if r["engine"] == engine and r["seed"] == seed]
            file = f"{engine}-{seed}.yaml"
            config = recipe(info, seed, ramps)
            check(digest(source / file) == old["fit"]["recipe_sha256"] and
                  read(source / file) == config and config["model"]["width"] == 64, "base recipe")
            dense_fit(folder, info, seed, ramps, width=32)
            config["model"]["width"] = 32
            check(read(folder / file) == config, "unexpected change beyond width")
    for ramps in encodings:
        encoded(folder, info, ramps)
        matrix = read((folder / "ramps" if ramps else folder) / "encoded.json")
        expected = task["ramp_input" if ramps else "input"]
        check(matrix["width"] == expected["width"] and matrix["hashes"] == expected["hashes"],
              "width changed the input representation")
    fits = collect_predictions(folder, info, previous, native_only=True)
    check(len(fits) == len(SEEDS) * len(encodings), "incomplete neural recipes")
    for r in fits:
        check(exact(r["raw_vs_encoded"]) and exact(r["probe"]), "test predictions differ")
    return fits


def prepare(task, seed, source, fitted, root, optimized, keys):
    """The scorer reads 'test.f32'. In this new directory that file holds only validation."""
    classes = task["classes"]
    n = task["partitions"]["valid"]["rows"]
    ramp_digest, probes = None, {}
    for key in keys:
        dest = root / key
        engine = "tree" if key == "tree" else "ramps" if key.startswith("ramps") else "native"
        folder = fitted if key.endswith("32") else source
        selected, = [r for r in read(folder / "results.json") if r["seed"] == seed and r["engine"] == engine]
        if folder == source:
            check_baseline(task, selected)
        dest.mkdir(parents=True)
        handle = folder / f"{engine}-{seed}"
        matrix = task["ramp_input" if engine == "ramps" else "input"]
        width = matrix["width"]
        full = dest / "test.f32"
        if key == "tree":
            model = dest / "trees.ubj"
            shutil.copyfile(handle / model.name, model)
            pin = digest(model)
            check(pin == selected["fit"]["model_sha256"], "tree drift")
            shutil.copyfile(source / "valid.f32", full)
        else:
            model = dest / "best.safetensors"
            shutil.copyfile(handle / model.name, model)
            pin = identity(model)
            check(pin == selected["fit"]["content_sha256"], "native fit drift")
            run(NATIVE, "encode", fitted / "valid.csv", model, "0", "0", "--output", dest / "test")
        inputs = digest(full)
        check(full.stat().st_size == n * width * 4 and n >= 64, "validation shape")
        if engine == "ramps":
            ramp_digest = ramp_digest or inputs
            check(inputs == ramp_digest, "ramp validation encoding drift")
        else:
            check(inputs == matrix["hashes"]["valid.f32"], "scalar validation encoding drift")
        (dest / "probe.f32").write_bytes(full.read_bytes()[:64 * width * 4])
        args = ["score", dest, model, str(width), str(classes), "--output"]
        answer = dest / "score.bin"
        run(TREE if key == "tree" else NATIVE, *args, answer)
        values = np.fromfile(answer, "<f8").reshape(n, max(classes, 1))
        check(np.isfinite(values).all(), "nonfinite score")
        if key != "tree":
            run(optimized, *args, dest / "optimized.bin")
            check(digest(answer) == digest(dest / "optimized.bin"), "serving revision drift")
            run(CLI, "predict", model, fitted / "valid.csv", "--batch-size", "512",
                "--output", dest / "validation.csv")
            with (dest / "validation.csv").open() as f:
                raw = csv.reader(f)
                check(next(raw) == ["prediction", *(f"probability_{i}" for i in range(classes))],
                      "validation class order")
                scores = np.array(list(raw), dtype=np.float64)
            if classes:
                check(np.array_equal(scores[:, 0], values.argmax(axis=1)), "validation labels")
                scores = scores[:, 1:]
            check(np.array_equal(scores, values), "validation CLI drift")
        values[[0, *range(64), *range(64)]].tofile(dest / "serve.bin")
        probes[key] = dict(model=pin, channels=width, validation=inputs, probe=digest(dest / "probe.f32"),
                           scores=digest(answer), responses=digest(dest / "serve.bin"))
    return probes


def measure(dest, key, meta, classes, native, tree, tag, *, version="3.4.1"):
    shape = [str(meta["channels"]), str(classes)]
    if key == "tree":
        start = perf_counter()
        output = subprocess.check_output([tree, dest, *shape, "dense", version],
                                         cwd=dest, env=ENV, timeout=90)
        elapsed = perf_counter() - start
        record = dict(**json.loads(output), wall_s=elapsed)
        write(dest / f"{tag}.json", record)
        return record
    result = dest / f"{tag}.bin"
    raw = run(native, "serve", dest, dest / "best.safetensors", *shape, "--output", result)
    write(dest / f"{tag}.json", raw)
    check(digest(result) == meta["responses"], "Rust requests disagree with reference scores")
    return dict(**clock_summary(raw), wall_s=raw["wall_s"])


def serve(out, main, evidence, workers):
    pins = evidence["workers"]
    check(pins == {k: digest(p) for k, p in workers.items()}, "worker changed before timing")
    for name in TASKS:
        trials = evidence["tasks"][name]["trials"]
        check([t["seed"] for t in trials] == SEEDS and
              all(list(t["probes"]) == deployments(name) for t in trials), "incomplete probes")
    for block in BLOCKS:
        for name, group in evidence["tasks"].items():
            for trial in group["trials"]:
                folder = out / name / str(trial["seed"])
                trial[block] = []
                for i, order in enumerate(orders(name)):
                    trial[block].append({
                        key: measure(folder / key, key, trial["probes"][key], main[name]["classes"],
                                     workers[block], workers["direct"], f"{block}-{i}")
                        for key in order
                    })
            print(block, name, "complete", flush=True)
    check(pins == {k: digest(p) for k, p in workers.items()}, "worker changed")
    with (out / "compact.json").open("x") as f:
        json.dump(evidence, f, separators=(",", ":"), allow_nan=False)
        f.write("\n")


def main(args):
    tasks = read(HERE / "results.json")["main"]
    out = args.output
    out.mkdir(parents=True)
    api = read(HERE / "direct.json")
    check(args.header.name == "c_api.h" and digest(args.header) == api["header_sha256"], "C API header")
    direct, lib = build(out, args.header, args.xgb, "3.4.1")
    check(digest(Path(os.environ["ATLAS_XGBOOST"])) == lib == api["libraries"]["3.4.1"], "XGBoost runtime")
    workers = dict(original=NATIVE, optimized=args.optimized, direct=direct, dmatrix=TREE,
                   cli=CLI, previous=args.previous / CLI.name)
    pins = {k: digest(p) for k, p in workers.items()}
    check(pins["original"] != pins["optimized"], "same executable for both blocks")
    evidence = dict(protocols={p: digest(HERE / p) for p in ("compact.md", "compact-serving.md")},
                    library=lib, workers=pins, tasks={})
    for name in TASKS:
        task, source, folder = tasks[name], args.study / name, out / name
        fits = fit(source, folder, task, args.previous)
        trials = []
        for seed in SEEDS:
            probes = prepare(task, seed, source, folder, folder / str(seed), args.optimized, deployments(name))
            trials.append(dict(seed=seed, probes=probes))
        evidence["tasks"][name] = dict(fits=fits, trials=trials)
        print(name, "fit and validation checks passed", flush=True)
    serve(out, tasks, evidence, workers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=resolve)
    parser.add_argument("output", type=resolve)
    for key in ("previous", "optimized", "header", "xgb"):
        parser.add_argument("--" + key, type=resolve, required=True)
    main(parser.parse_args())
