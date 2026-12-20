"""Verify IEEE-CIS checkpoints, then pair the two deployment workers on encoded test rows."""
import argparse
import json
import shutil

from collect import digest, run
from compact import identity, measure
from direct import build
from evidence import HERE, SEEDS, check, extract, read
from ieee_report import ARMS, ORDERS, validate
from splits import resolve


def prepare(folder, task, root, seed, optimized):
    """Check the full test output and create private, independent 64-row probes."""
    matrix = task["input"]
    width = matrix["width"]
    test = folder / "test.f32"
    probe = folder / "probe.f32"
    for path in (test, probe):
        check(digest(path) == matrix["hashes"][path.name], "changed serving inputs")
    with test.open("rb") as f:
        check(probe.read_bytes() == f.read(64 * width * 4), "wrong first 64 rows")
    probes = {}
    for key in ("native", "tree"):
        row, = [r for r in task["runs"] if r["engine"] == key and r["seed"] == seed]
        source, dest = folder / f"{key}-{seed}", root / key
        dest.mkdir(parents=True)
        model = dest / ("trees.ubj" if key == "tree" else "best.safetensors")
        for path in (source / model.name, source / "serve.bin", probe):
            shutil.copyfile(path, dest / path.name)
        pin = digest(model) if key == "tree" else identity(model)
        check(pin == row["fit"]["model_sha256" if key == "tree" else "content_sha256"], "model drift")
        scores = source / "score.bin"
        check(digest(scores) == row["answers_sha256"], "test scores changed")
        with scores.open("rb") as f:
            first = f.read(64 * 2 * 8)
        check(first[:16] + first + first == (dest / "serve.bin").read_bytes(), "probe answers")
        probes[key] = dict(model=pin, channels=width, probe=digest(dest / "probe.f32"),
                           scores=digest(scores), responses=digest(dest / "serve.bin"))
        if key == "native":
            result = dest / "optimized.bin"
            run(optimized, "score", folder, model, str(width), "2", "--output", result)
            check(digest(result) == row["answers_sha256"], "optimized scorer disagreement")
            probes[key]["optimized_sha256"] = digest(result)
    return dict(seed=seed, probes=probes, pairs=[])


def collect(args):
    main = read(HERE / "results.json")
    baseline = main["main"]["ieee"]
    spec = read(args.study / "original/workers.json")
    check(spec["protocol"] == digest(HERE / "ieee.md"), "protocol changed")
    arms = {}
    for key in ARMS:
        folder = args.study / key
        check(read(folder / "workers.json") == spec, "training worker changed")
        task = extract(folder)
        if key == "original":
            task["runs"] = baseline["runs"] + task["runs"]
            for version, old in zip(task["inplace"], baseline["inplace"], strict=True):
                check(version["version"] == old["version"], "tree replay version")
                version["checks"] = old["checks"] + version["checks"]
        arms[key] = task

    api = read(HERE / "direct.json")
    check(args.header.name == "c_api.h" and digest(args.header) == api["header_sha256"], "C API header")
    args.output.mkdir(parents=True)
    direct, lib = build(args.output, args.header, args.xgb, "3.4.1")
    check(lib == api["libraries"]["3.4.1"], "XGBoost library")
    workers = dict(**spec["workers"], optimized=digest(args.optimized), direct=digest(direct))
    data = dict(protocol_sha256=spec["protocol"], main_sha256=digest(HERE / "results.json"),
                workers=workers, header_sha256=api["header_sha256"], library=lib,
                prior=read(args.study / "history/prior.json"), arms=arms, trials={})
    for key in ("current", "history"):
        data["trials"][key] = [
            prepare(args.study / key, arms[key], args.output / key / str(seed), seed, args.optimized)
            for seed in SEEDS
        ]
    measure_pairs(data["trials"], args.output, args.optimized, direct)
    check((workers["optimized"], workers["direct"]) == (digest(args.optimized), digest(direct)),
          "serving worker changed")
    validate(data, main)
    with (args.output / "ieee.json").open("x") as output:
        json.dump(data, output, allow_nan=False, separators=(",", ":"))
        output.write("\n")


def measure_pairs(groups, output, optimized, direct):
    """Use the same alternating worker schedule on both binary tasks."""
    for key, trials in groups.items():
        for trial in trials:
            root = output / key / str(trial["seed"])
            for i, order in enumerate(ORDERS):
                trial["pairs"].append({
                    engine: measure(root / engine, engine, trial["probes"][engine], 2,
                                     optimized, direct, f"pair-{i}") for engine in order
                })


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study", type=resolve)
    cli.add_argument("output", type=resolve)
    for key in ("optimized", "xgb", "header"):
        cli.add_argument("--" + key, type=resolve, required=True)
    collect(cli.parse_args())
