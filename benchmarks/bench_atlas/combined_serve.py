"""Pair four deployments per expanded task and seed on the same validation rows."""
import argparse
import shutil
import sys

import numpy as np

from collect import ENV, digest, run
from combined import archive, publish, records, recover_manifest, source_inputs
from combined_report import MODELS, TASKS, fits, orders, validate, verify_pins
from compact import identity, measure
from direct import build
from evidence import HERE, SEEDS, VERSIONS, check, read
from refit import check_libraries, libraries
from splits import resolve
from verify import clock_summary


def prepare(args, name, key, item, matrix, dest, count, xgb, reuse):
    seed, width = item["seed"], str(matrix["width"])
    expanded = args.expanded / name
    tree = key in VERSIONS
    root = {"ramps": args.output / "native" / name, "3.2.0": args.output / "tree" / name}.get(key, expanded)
    folder = root / (f"tree-{seed}" if tree else f"native-{seed}")
    model = dest / ("trees.ubj" if tree else "best.safetensors")
    full = dest / "test.f32"  # Only validation data in the serving directory.
    answer, csv = dest / "score.bin", dest / "validation.csv"
    probe, expected = dest / "probe.f32", dest / "serve.bin"
    if not reuse:
        if dest.exists() and args.resume:
            archive(dest.parent, [dest])
        dest.mkdir(parents=True)
        shutil.copyfile(folder / model.name, model)
        if tree:
            shutil.copyfile(expanded / "valid.f32", full)
            worker = args.worker
            env = dict(ENV, ATLAS_XGBOOST=str(libraries(args)[key]), ATLAS_XGBOOST_VERSION=key)
        else:
            worker = args.current / "examples/atlas_native"
            env = ENV
            run(worker, "encode", expanded / "valid.csv", model, "0", "0", "--output", dest / "test")
            run(args.current / "tabrivet", "predict", model, expanded / "valid.csv",
                "--batch-size", "512", "--output", csv)
        report = run(worker, "score", dest, model, width, "0", "--output", answer, env=env)
        check(report["rows"] == count, "incomplete scoring")
        probe.write_bytes(full.read_bytes()[:64 * int(width) * 4])
        np.fromfile(answer, "<f8")[[0, *range(64), *range(64)]].tofile(expected)
    check(digest(folder / model.name) == digest(model)
          and (digest if tree else identity)(model) == item["model"], "changed model")
    check(digest(full) == matrix["hashes"]["valid.f32"] and count >= 64
          and full.stat().st_size == count * int(width) * 4, "wrong validation input")
    values = np.fromfile(answer, "<f8")
    labels = np.fromfile(expanded / "valid.y", "<f4")
    check(len(values) == len(labels) == count and np.isfinite(values).all(), "invalid validation output")
    # The Rust XGBoost binding records validation losses as float32.
    rmse = np.sqrt(np.mean((values - labels) ** 2))
    check(np.isclose(rmse, item["validation"], atol=0, rtol=np.finfo("f4").eps if tree else 1e-12),
          "checkpoint does not reproduce the minimum validation loss")
    if tree:
        booster = xgb.Booster(params={"nthread": 1}, model_file=model)
        check(booster.num_boosted_rounds() == item["selected"] and booster.num_features() == int(width),
              "selected tree slice")
    else:
        check(np.array_equal(values, np.loadtxt(csv, skiprows=1)), "CSV vs encoded validation scores")
    check(probe.read_bytes() == full.read_bytes()[:64 * int(width) * 4] and
          np.array_equal(np.fromfile(expected, "<f8"), values[[0, *range(64), *range(64)]]), "probe drift")
    return dict(model=item["model"], channels=int(width), validation=digest(full), probe=digest(probe),
                scores=digest(answer), responses=digest(expected))


def workers(args, root, reuse):
    check_libraries(args)
    pins = {key: read(args.output / key / "pins.json") for key in ("native", "tree")}
    check(digest(args.worker) == pins["tree"]["worker"] and
          digest(args.current / "tabrivet") == pins["native"]["current"], "changed workers")
    native = args.current / "examples/atlas_native"
    check(args.header.name == "c_api.h" and digest(args.header) == read(HERE / "direct.json")["header_sha256"],
          "wrong XGBoost header")
    trees = {}
    for version, wheel in zip(VERSIONS, (args.old_xgb, args.xgb), strict=True):
        if reuse:
            library = libraries(args)[version]
            lib = digest(root / version / library.name)
            trees[version] = root / version / "worker"
        else:
            if args.resume:
                archive(root, [root / version])
            trees[version], lib = build(root, args.header, wheel, version)
        check(lib == pins["tree"]["libraries"][version], "changed library")
    pins.update(header=digest(args.header), optimized=digest(native),
                direct={v: digest(p) for v, p in trees.items()})
    verify_pins(pins, args.published)
    return pins, native, trees


def request(dest, key, probe, native, trees, i, resume, complete):
    saved = dest / f"{i}.json"
    if complete:
        check(saved.is_file(), "missing timing from a completed study")
    elif resume:
        recover_manifest(saved)
    if resume and saved.exists():
        raw = read(saved)
        if key in trees:
            return raw
        check(digest(dest / f"{i}.bin") == probe["responses"], "cached response mismatch")
        return dict(**clock_summary(raw), wall_s=raw["wall_s"])
    if resume:
        archive(dest, [dest / f"{i}.bin"])
    return measure(dest, "tree" if key in trees else "native", probe, 0, native, trees.get(key), str(i),
                   version=key)


def main(args):
    study = read(HERE / "results.json")
    root = args.output / "serving"
    root.mkdir(exist_ok=args.resume)
    schedule = root / "schedule.json"
    output = args.output / "combined.json"
    reuse = schedule.exists() or output.exists()
    pins, native, trees = workers(args, root, reuse)
    sys.path.insert(0, str(args.xgb))
    import xgboost
    check(xgboost.__version__ == "3.4.1", "tree inspection version")
    data = dict(workers=pins, tasks={})
    for name in TASKS:
        task = study["followup"][name]
        source = args.expanded / name
        info = source_inputs(source, study["main"][name], task)
        folder = args.output / "native" / name
        matrix = read(folder / "encoded.json")
        group = dict(ramps=records("native", source, info, folder),
                     tree=records("tree", source, info, args.output / "tree" / name),
                     width=matrix["width"], valid=matrix["hashes"]["valid.f32"], trials=[])
        data["tasks"][name] = group
        models = fits(task, group)
        for i, seed in enumerate(SEEDS):
            probes = {}
            for key in MODELS:
                inputs = matrix if key == "ramps" else task["input"]
                probes[key] = prepare(args, name, key, models[key][i], inputs, root / name / str(seed) / key,
                                      task["partitions"]["valid"]["rows"], xgboost, reuse)
            group["trials"].append(dict(seed=seed, probes=probes, rounds=[]))
        print(name, "probes verified", flush=True)
    if reuse:
        saved = read(schedule if schedule.exists() else output)
        for group in saved["tasks"].values():
            for trial in group["trials"]:
                trial["rounds"] = []
        check(saved == data, "worker, fit or probe changed before resume")
    else:
        publish(schedule, data)
    for name, group in data["tasks"].items():
        for trial in group["trials"]:
            folder = root / name / str(trial["seed"])
            for i, order in enumerate(orders()):
                results = {key: request(folder / key, key, trial["probes"][key], native, trees, i, reuse,
                                        output.exists())
                           for key in order}
                trial["rounds"].append(results)
        print(name, "timings verified", flush=True)
    check(digest(native) == pins["optimized"] and pins["direct"] == {k: digest(p) for k, p in trees.items()}
          and pins["tree"]["libraries"] == {v: digest(p) for v, p in libraries(args).items()}, "worker drift")
    validate(data, study, published=args.published)
    if output.exists():
        check(read(output) == data, "aggregate differs from saved measurements")
    else:
        publish(output, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("expanded", type=resolve)
    parser.add_argument("output", type=resolve)
    for key in ("worker", "current", "old-xgb", "xgb", "header"):
        parser.add_argument("--" + key, type=resolve, required=True)
    parser.add_argument("--published", action="store_true")
    parser.add_argument("--resume", action="store_true", help="recheck artifacts and run only missing workers")
    main(parser.parse_args())
