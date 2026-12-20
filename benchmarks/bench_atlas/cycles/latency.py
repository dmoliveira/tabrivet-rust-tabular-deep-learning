"""Replay two recurring reference-worker flags with paired, order-balanced requests."""
import argparse
from dataclasses import dataclass
from importlib.metadata import version
from itertools import permutations
import json
import os
from pathlib import Path
import platform
import shutil
from statistics import median
import struct
import subprocess
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from atlas_paths import resolve
from cycle import THREADS, write
from cycle_records import fingerprint, positive
from evidence import SEEDS, check, read, sha, valid_sha
from ieee_report import minimum_elapsed_ns

STUDY = HERE.parent / "results.json"
BUILDS = ("original", "002")
CASES = ("linear", *(f"tree-{seed}" for seed in SEEDS))
SCRIPTS = ("d05e8b90f915b0c72bca2d6d9c540533816c80db4ab23962612b50d9f97ff97c",
           "c693b65eef0b276f1349093059ece4c86e3544f696498e29bb695d74d3a2042e")
TREES = ("ea47ac06ee7b3741ed91407f6888d8e03e2ccc7ba4fe66df3530c76815f5b3b7",
         "e7467b798153dd18a26b1e60fae78f46dfe0753720c7f3fefe9583c67652110b")


@dataclass(frozen=True)
class Replay:
    name: str
    models: dict[str, tuple[str, str]]  # public label → (split, retained model)
    served: str
    builds: tuple[str, ...] = BUILDS
    scripts: tuple[str, ...] = SCRIPTS
    trees: tuple[str, ...] = TREES
    track: str = "main"

    @property
    def protocol(self):
        return HERE / (self.name + ".md")


SINGLES = Replay("latency", {key: ("cancer" if key == "linear" else "fashion", key) for key in CASES},
                 "3fac89c9383a0a79d1b1fb19adf03991e71f717f7dad8cd0f7628a3137bd2946")


def schedule(replay=SINGLES):
    yield from balanced_orders(replay.builds, replay.models)


def balanced_orders(builds, cases):
    # With two builds, repeat both orders three times. With three, use
    # every permutation once. Either way each pair runs three times per order.
    check(len(builds) in (2, 3) and len(set(builds)) == len(builds), "build order")
    orders = list(permutations(builds))
    for i in range(6):
        for j, case in enumerate(cases):
            yield i + 1, case, orders[(i+j) % len(orders)]


def reference(replay=SINGLES):
    tasks = read(STUDY)[replay.track]
    for label, (split, case) in replay.models.items():
        engine, _, seed = case.partition("-")
        task = tasks[split]
        row, = [r for r in task["runs"] if r["engine"] == engine and str(r["seed"] or "") == seed]
        yield label, (task, row)


def probe_files(task):
    """One dense matrix or the complete CSR triple, in the study's column order."""
    files = {k: v for k, v in task["input"]["hashes"].items() if k.startswith("probe.")}
    check(files.keys() in ({"probe.f32"}, {"probe.f32", "probe.col", "probe.ptr"}), "probe layout")
    return files


def probe_id(files):
    return files["probe.f32"] if len(files) == 1 else fingerprint(files)


def inputs(study, replay=SINGLES):
    records = {}
    for label, (task, row) in reference(replay):
        case = replay.models[label][1]
        folder = study / task["id"]
        model = "model.npz" if case == "linear" else "trees.ubj"
        probes = probe_files(task)
        check(sha(folder / case / model) == row["fit"]["model_sha256"]
              and {p.name: sha(p) for p in folder.glob("probe.*")} == probes
              and sha(folder / case / "score.bin") == row["answers_sha256"], "model, probe or export drift")
        outputs = max(1, task["classes"])
        size = outputs * 8
        with (folder / case / "score.bin").open("rb") as f:
            rows = f.read(64 * size)
        served = folder / case / "serve.bin"
        check(len(rows) == 64 * size and served.stat().st_size == 129 * size, "probe dimensions")
        fmt = "<" + "d" * outputs
        expected = struct.iter_unpack(fmt, rows[:size] + rows + rows)
        peak = 0.
        for a, b in zip(struct.iter_unpack(fmt, served.read_bytes()), expected, strict=True):
            check((not task["classes"] or a.index(max(a)) == b.index(max(b)))
                  and all(abs(x-y) <= 1e-6 + 1e-5*abs(y) for x, y in zip(a, b)), "probe drift")
            peak = max(peak, *(abs(x-y) for x, y in zip(a, b)))
        check(row["probe"] == dict(max_abs=peak, decisions_changed=0, outside_tolerance=0), "probe error")
        records[label] = dict(model=row["fit"]["model_sha256"], probe=probe_id(probes),
                              answers=row["answers_sha256"], served=sha(served))
    check(fingerprint({k: r["served"] for k, r in records.items()}) == replay.served, "saved output drift")
    return records


def reduce_clocks(raw):
    result = {k: raw[k] for k in ("load_ns", "first_ns", "peak_rss_bytes", "wall_s")}
    total = raw["load_ns"] + raw["first_ns"]
    for key, n in (("single", 512), ("batch", 128)):
        values = sorted(raw[key])
        check(len(values) == n and all(type(v) is int and v > 0 for v in values), "unresolved or missing clocks")
        result[key] = [values[(p*n + 99)//100 - 1] for p in (50, 95, 99)]
        total += sum(values)
    check(total <= raw["wall_s"] * 1e9, "impossible summed clocks")
    return dict(**result, clocks=fingerprint([raw["single"], raw["batch"]]))


def run(folder, source, case, task, build, env):
    folder.mkdir()
    worker = "linear.py" if case == "linear" else "atlas_tree"
    shape = [str(task["input"]["width"]), str(task["classes"])]
    if case == "linear":
        work = folder / task["id"]
        (work / case).mkdir(parents=True)
        for f in (*probe_files(task), "linear/model.npz"):
            shutil.copyfile(source / f, work / f)
        cmd = [sys.executable, "-IB", build / worker, "serve", work, *shape]
        output = work / case / "serve.bin"
    else:
        output = folder / "serve.bin"
        cmd = [build / worker, "serve", source, source / case / "trees.ubj", *shape,
               "--seed", case.split("-")[1], "--output", output]
    start = perf_counter()
    raw = subprocess.check_output(cmd, env=env, timeout=90)
    wall = perf_counter() - start
    clocks = dict(**json.loads(raw), wall_s=wall)
    write(folder / "clocks.json", clocks)
    check(output.read_bytes() == (source / case / "serve.bin").read_bytes(), "changed served values")
    return dict(**reduce_clocks(clocks), served=sha(output))


def collect(args, replay=SINGLES):
    env = dict(os.environ, **dict.fromkeys(THREADS, "1"), ATLAS_XGBOOST_VERSION="3.4.1")
    paths = [args.original, args.current]
    if len(replay.builds) == 3:
        paths.append(args.third)
    builds = dict(zip(replay.builds, paths, strict=True))

    def identity():
        library = Path(env["ATLAS_XGBOOST"])
        return dict(library=sha(library), scripts=[sha(d / "linear.py") for d in builds.values()],
                    trees=[sha(d / "atlas_tree") for d in builds.values()])

    workers = identity()
    check(tuple(workers["scripts"]) == replay.scripts and workers["library"] ==
          read(HERE.parent / "direct.json")["libraries"]["3.4.1"], "wrong script or library")
    records = inputs(args.study, replay)
    tasks = dict(reference(replay))
    args.collect.mkdir(mode=0o700)
    pairs = []
    for block, case, order in schedule(replay):
        task = tasks[case][0]
        pair = {key: run(args.collect / f"{block}-{case}-{key}", args.study / task["id"],
                         replay.models[case][1], task, builds[key], env) for key in order}
        pairs.append(dict(block=block, case=case, pair=pair))
        print(block, case, "verified", flush=True)
    check(workers == identity() and records == inputs(args.study, replay), "workers or inputs changed")
    result = dict(protocol=sha(replay.protocol), study=sha(STUDY), python=platform.python_version(),
                  packages={k: version(k) for k in ("scikit-learn", "numpy", "scipy")},
                  workers=workers, inputs=records, pairs=pairs)
    validate(result, replay)
    write(args.collect / (replay.name + ".json"), result)
    return result


def validate(data, replay=SINGLES, *, published=False):
    manifest = read(HERE / "001.json")["manifest"]
    pins = data["workers"]
    check(data.keys() == {"protocol", "study", "python", "packages", "workers", "inputs", "pairs"}
          and pins.keys() == {"library", "scripts", "trees"}
          and data["protocol"] == sha(replay.protocol) and data["study"] == sha(STUDY)
          and data["python"] == manifest["python"] and data["packages"] ==
          {k: manifest["packages"][k] for k in ("scikit-learn", "numpy", "scipy")}
          and pins["library"] == manifest["workers"]["3.4.1"] and tuple(pins["scripts"]) == replay.scripts
          and len(pins["trees"]) == len(replay.builds) and len(set(pins["trees"])) >= 2
          and all(map(valid_sha, pins["trees"]))
          and (not published or tuple(pins["trees"]) == replay.trees), "worker, environment or study identity")
    check(tuple(data["inputs"]) == tuple(replay.models)
          and fingerprint({k: r["served"] for k, r in data["inputs"].items()}) == replay.served,
          "case coverage or saved output")
    for key, (task, row) in reference(replay):
        r = data["inputs"][key]
        check(r.keys() == {"model", "answers", "probe", "served"}
              and r["model"] == row["fit"]["model_sha256"] and r["answers"] == row["answers_sha256"]
              and r["probe"] == probe_id(probe_files(task)) and valid_sha(r["served"]), "input identity")
    seen = set()
    for row, expected in zip(data["pairs"], schedule(replay), strict=True):
        check(row.keys() == {"block", "case", "pair"}
              and (row["block"], row["case"], tuple(row["pair"])) == expected, "pair order")
        for r in row["pair"].values():
            check(r.keys() == {"single", "batch", "load_ns", "first_ns", "peak_rss_bytes", "wall_s",
                               "served", "clocks"} and r["served"] == data["inputs"][row["case"]]["served"]
                  and valid_sha(r["clocks"]) and r["clocks"] not in seen, "output or repeated clocks")
            seen.add(r["clocks"])
            check(positive(r["wall_s"]) and all(type(r[k]) is int and r[k] > 0 for k in
                  ("first_ns", "load_ns", "peak_rss_bytes")), "startup, RSS or wall")
            minimum = r["load_ns"] + r["first_ns"]
            for key, count in (("single", 512), ("batch", 128)):
                a, b, c = r[key]
                check(all(type(v) is int for v in r[key]) and 0 < a <= b <= c, "percentile order")
                minimum += minimum_elapsed_ns(count, r[key])
            check(minimum <= r["wall_s"] * 1e9, "impossible latency")


def crosses(a, b, size="single"):
    return b - a >= {"single": 1000, "batch": 10000}[size] and 4 * (b - a) >= a


def decision(pairs, cases, size="single", builds=BUILDS):
    return paired_decision(pairs, cases, builds, lambda r: r[size][1],
                           lambda a, b: crosses(a, b, size))


def paired_decision(pairs, cases, builds, value, test):
    """Require a majority of matched models and of pairs in each relative order."""
    check(len(builds) == 2 and builds[0] != builds[1], "expected two comparison arms")
    by_model = []
    orders = dict.fromkeys(builds, 0)
    for case in cases:
        rows = [p["pair"] for p in pairs if p["case"] == case]
        check(len(rows) == 6 and sum(next(k for k in r if k in builds) == builds[0] for r in rows) == 3,
              "expected three comparisons in each order")
        by_model.append([median(value(r[k]) for r in rows) for k in builds])
        for pair in rows:
            first = next(k for k in pair if k in builds)
            orders[first] += int(test(*(value(pair[k]) for k in builds)))
    center = list(map(median, zip(*by_model)))
    flags = sum(test(*v) for v in by_model)
    passed = test(*center) and flags > len(cases)//2 and min(orders.values()) > 3*len(cases)//2
    return center, flags, orders, passed


def report(data):
    yield "# Single-row latency · did the two recurring flags reproduce?"
    yield ""
    yield ("Six pairs per saved model, alternating first worker. Each cell runs from the original "
           "study worker to the pass 002 worker. Medians across fresh processes, with the full "
           "range of single-row p95s. The library versions are fixed.")
    for name, cases in (("Cancer · sklearn ridge", CASES[:1]), ("Fashion-MNIST · XGBoost", CASES[1:])):
        center, flags, orders, passed = decision(data["pairs"], cases)
        n = 3*len(cases)
        yield ""
        yield f'## {name} · flag {"reproduced" if passed else "did not reproduce"}'
        yield ""
        yield (f'Median single p95 {center[0]/1000:.3f} → {center[1]/1000:.3f} µs. '
               f'Both limits crossed on {flags}/{len(cases)} model medians, '
               f'{orders["original"]}/{n} original-first pairs and {orders["002"]}/{n} pass-002-first pairs.')
        yield ""
        yield "| Model | Single p95 µs (range) | Batch-64 p95 µs | Worker peak MiB |"
        yield "|---|---|---|---|"
        for case in cases:
            rows = [p["pair"] for p in data["pairs"] if p["case"] == case]

            def cell(key):
                def show(worker):
                    v = [(p[worker][key][1]/1000 if key != "peak_rss_bytes" else p[worker][key]/2**20)
                         for p in rows]
                    span = f" ({min(v):.3f}–{max(v):.3f})" if key == "single" else ""
                    return f"{median(v):.3f}{span}"
                return " → ".join(map(show, BUILDS))

            yield f'| {case} | {cell("single")} | {cell("batch")} | {cell("peak_rss_bytes")} |'
    yield ""
    yield ("All 48 processes reproduced their saved cold, single and batch outputs byte for byte. "
           "The 30,720 timed requests include Python prediction or a fresh DMatrix. "
           "The screen requires +25% and +1 µs for single p95. A negative result does not establish "
           "equivalence or explain why another run was slow.")
    yield ""
    yield "[Protocol](latency.md) · [Measurements](latency.json) · [Reproduction](README.md)"


def main(replay, render, description):
    cli = argparse.ArgumentParser(description=description)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--collect", type=resolve)
    mode.add_argument("--input", type=resolve)
    options = ["study", "original", "current"]
    if len(replay.builds) == 3:
        options.append("third")
    for option in options:
        cli.add_argument("--" + option, type=resolve)
    args = cli.parse_args()
    if args.collect and not all(getattr(args, k) for k in options):
        cli.error("collection requires " + ", ".join("--" + k for k in options))
    payload = collect(args, replay) if args.collect else read(args.input or HERE / (replay.name + ".json"))
    validate(payload, replay, published=not (args.collect or args.input))
    text = "\n".join(render(payload)) + "\n"
    if args.collect or args.input:
        print(text, end="")
    else:
        check(text == (HERE / (replay.name + "-scores.md")).read_text(encoding="utf-8"), "latency report drift")
        unit = "pairs" if len(replay.builds) == 2 else "triples"
        print(f'Verified {replay.name}: {len(payload["pairs"])} serving {unit} in all orders')


if __name__ == "__main__":
    main(SINGLES, report, __doc__)
