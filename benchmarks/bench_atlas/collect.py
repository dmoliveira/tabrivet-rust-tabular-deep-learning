"""Orchestrate fresh, single-threaded workers; store only aggregate evidence for publication."""
import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from splits import PARTS, RAMPS, SCALE, TEXT, digest, recipe, require

SEEDS = (42, 7, 123)
ROOT = Path(__file__).resolve().parents[2]
BIN = Path(os.environ.get("ATLAS_BIN", ROOT / "target/release")).resolve()
CLI = BIN / "tabrivet"
NATIVE = BIN / "examples/atlas_native"
TREE = BIN / "examples/atlas_tree"
ENV = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
           VECLIB_MAXIMUM_THREADS="1", NUMEXPR_NUM_THREADS="1", RAYON_NUM_THREADS="1")


def run(*command, as_json=True, env=ENV):
    start = perf_counter()
    result = subprocess.run(command, env=env, stdout=subprocess.PIPE, timeout=1800, check=True)
    wall = perf_counter() - start
    if not as_json:
        return wall
    value = json.loads(result.stdout)
    value["wall_s"] = wall
    return value


def fit_worker(invoke, *args):
    """Charge only the one child reaped by this serial fit invocation."""
    if os.environ.get("ATLAS_FIT_CPU") != "1":
        return invoke(*args)
    import resource

    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    result = invoke(*args)
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    require("cpu_s" not in result, "ambiguous fit clock")
    result["cpu_s"] = dict(user=after.ru_utime - before.ru_utime,
                           system=after.ru_stime - before.ru_stime)
    return result


def write(path, data):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, allow_nan=False, indent=2)
        handle.write("\n")


def read(path):
    return json.loads(path.read_bytes())


def dense_fit(folder, info, seed, ramps, *, class_weights=None, width=None):
    tag = ("ramps" if ramps else "native") + f"-{seed}"
    path = folder / f"{tag}.yaml"
    # JSON mappings are YAML flow style. The recipe stays portable inside this run.
    config = recipe(info, seed, ramps)
    if width is not None:
        config["model"]["width"] = width
    if class_weights is not None:
        config["training"]["class_weights"] = class_weights
    write(path, config)
    dest = folder / tag
    result = fit_worker(run, CLI, "train", path, "--run", dest)
    require(result["status"] in ("completed", "early_stopped"), "incomplete training")
    for key, part in [("train", "fit"), ("validation", "valid")]:
        require(result["inputs"][key]["sha256"] == info["partitions"][part]["csv_sha256"], "input drift")
    record = dict(wall_s=result["wall_s"], peak_rss_bytes=result["peak_rss_bytes"],
                  selected=result["best"]["epoch"], epochs=result["completed_epochs"],
                  validation=result["best"]["metrics"], recipe_sha256=digest(path))
    if "cpu_s" in result:
        record["cpu_s"] = result["cpu_s"]
    write(dest / "fit.json", record)
    print(info["id"], tag, record["epochs"], round(record["wall_s"], 3), flush=True)


def seeds(name):
    return SEEDS[:1] if name in SCALE else SEEDS


def train_native(folder, info):
    if info["id"] in TEXT:
        return
    for i, seed in enumerate(seeds(info["id"])):
        variants = [False, True] if info["id"] in RAMPS else [False]
        for ramps in variants[::(-1 if i % 2 else 1)]:
            dense_fit(folder, info, seed, ramps)


def encoded(folder, info, ramps=False, *, seed=42):
    target = folder / "ramps" if ramps else folder
    if ramps:
        target.mkdir()
    records = {}
    if info["id"] in TEXT:
        width = info["width"]
    else:
        engine = "ramps" if ramps else "native"
        model = folder / f"{engine}-{seed}" / "best.safetensors"
        for part in (["test"] if ramps else PARTS):
            source = folder / f"{part}.csv"
            require(digest(source) == info["partitions"][part]["csv_sha256"], "changed input")
            rec = run(NATIVE, "encode", source, model, "0", "0", "--output", target / part)
            require(rec["rows"] == info["partitions"][part]["rows"], "encoded row count")
            records[part] = rec
        width = records["test"]["width"]
        require(all(r["width"] == width for r in records.values()), "encoded width")
        end = width * 64
        if (target / "test.ptr").exists():
            offsets = np.fromfile(target / "test.ptr", "<u4", count=65)
            offsets.tofile(target / "probe.ptr")
            end = int(offsets[-1])
            np.fromfile(target / "test.col", "<u4", count=end).tofile(target / "probe.col")
        np.fromfile(target / "test.f32", "<f4", count=end).tofile(target / "probe.f32")
    hashes = {p.name: digest(p) for p in sorted(target.iterdir()) if p.suffix in
              (".f32", ".ptr", ".col", ".y") and p.is_file()}
    write(target / "encoded.json", dict(width=width, encoding=records, hashes=hashes))
    return width


def worker(folder, entry):
    engine, seed = entry
    name = f"{engine}-{seed}" if seed else engine
    dest = folder / name
    data = folder / "ramps" if engine == "ramps" else folder
    width = str(read(data / "encoded.json")["width"])
    split = read(folder / "split.json")
    classes = str(split["classes"])
    if engine == "linear":
        script = Path(__file__).with_name("linear.py")
        return dest, dest / "model.npz", lambda action: run(
            sys.executable, "-IB", script, action, data, width, classes)
    model = dest / ("trees.ubj" if engine == "tree" else "best.safetensors")
    exe = TREE if engine == "tree" else NATIVE

    def execute(action):
        params = ["--seed", str(seed)]
        if action != "fit":
            params += ["--output", dest / f"{action}.bin"]
        elif engine == "native" and split["id"] in TEXT:
            params.append("--direct-csr")
        return run(exe, action, data, model, width, classes, *params)

    return dest, model, execute


def entries(name, *, include_ramps=True):
    for i, seed in enumerate(seeds(name)):
        pair = [("native", seed), ("tree", seed)]
        if include_ramps and name in RAMPS:
            pair.append(("ramps", seed))
        yield from pair[i % len(pair):] + pair[:i % len(pair)]
    yield "linear", None


def references(folder, info, *, include_ramps=True):
    name = info["id"]
    encoded(folder, info)
    if include_ramps and name in RAMPS:
        encoded(folder, info, True)
    for entry in entries(name, include_ramps=include_ramps):
        engine, _ = entry
        if engine not in ("tree", "linear") and name not in TEXT:
            continue
        dest, _, execute = worker(folder, entry)
        dest.mkdir()
        report = fit_worker(execute, "fit")
        write(dest / "fit.json", report)
        print(name, dest.name, report.get("epochs"), round(report["wall_s"], 3), flush=True)
