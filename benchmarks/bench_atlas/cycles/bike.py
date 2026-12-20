"""Paired replay of the two native training flags from pass 001."""
import argparse
import math
import os
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from atlas_paths import resolve
from cycle import THREADS, write
from cycle_records import fingerprint, positive
from evidence import SEEDS, check, read, sha, valid_sha
from ieee_report import minimum_elapsed_ns

STUDY = HERE.parent / "results.json"
BUILDS = ("7ed8b30", "81a7af8")
RECIPES = ("native", "ramps")


def schedule():
    for block in range(4):
        for seed in SEEDS:
            for i, recipe in enumerate(RECIPES):
                order = BUILDS if (block + i) % 2 == 0 else BUILDS[::-1]
                yield block, f"{recipe}-{seed}", order


def binaries(paths):
    return {k: [sha(p / "tabrivet"), sha(p / "examples/atlas_native")] for k, p in paths.items()}


def trial(source, dest, tag, build, base, task):
    import resource
    from collect import run
    from compact import identity
    from refit_compare import trace
    from verify import clock_summary

    def cpu():
        t = resource.getrusage(resource.RUSAGE_CHILDREN)
        return t.ru_utime + t.ru_stime

    recipe = source / (tag + ".yaml")
    start = cpu()
    raw = run(build / "tabrivet", "train", recipe, "--run", dest)
    elapsed = cpu() - start
    check(raw["status"] in ("completed", "early_stopped"), "incomplete fit")
    for key, part in (("train", "fit"), ("validation", "valid")):
        check(raw["inputs"][key]["sha256"] == task["partitions"][part]["csv_sha256"], "input drift")
    fit = dict(selected=raw["best"]["epoch"], epochs=raw["completed_epochs"],
               validation=raw["best"]["metrics"])
    check(fit == {k: base["fit"][k] for k in fit} and sha(recipe) == base["fit"]["recipe_sha256"],
          "fit or recipe changed")
    curve = trace(dest, fit, "rmse")
    check(curve == trace(source / tag, base["fit"], "rmse"), "validation trajectory changed")
    ramps = base["engine"] == "ramps"
    width = task["ramp_input" if ramps else "input"]["width"]
    data = source / "ramps" if ramps else source
    model = dest / "best.safetensors"
    for action in ("score", "serve"):
        result = run(build / "examples/atlas_native", action, data, model, str(width), "0",
                     "--output", dest / f"{action}.bin")
        write(dest / f"{action}.json", result)
    scores = (dest / "score.bin").read_bytes()
    check(len(scores) == 8 * task["partitions"]["test"]["rows"] and
          (dest / "serve.bin").read_bytes() == scores[:8] + scores[:512] * 2, "serving probe")
    check(identity(model) == base["fit"]["content_sha256"]
          and sha(dest / "score.bin") == base["answers_sha256"], "model or prediction changed")
    write(dest / "fit.json", raw)
    return dict(wall_s=raw["wall_s"], cpu_s=elapsed, peak_bytes=raw["peak_rss_bytes"],
                model=identity(model), answers=sha(dest / "score.bin"), selected=fit["selected"],
                trace=fingerprint(curve), serving=clock_summary(result), serve_s=result["wall_s"])


def collect(args):
    os.environ.update(dict.fromkeys(THREADS, "1"))
    from refit import inputs, tag
    from refit_compare import trace

    task = read(STUDY)["main"]["bike"]
    inputs(args.bike, task)
    models = {tag(r): r for r in task["runs"] if r["engine"] in RECIPES}
    builds = dict(zip(BUILDS, (args.original, args.current), strict=True))
    pins = binaries(builds)
    check(len(set(sum(pins.values(), []))) == 4, "expected two different release builds")
    args.collect.mkdir(mode=0o700)
    traces = {k: fingerprint(trace(args.bike / k, r["fit"], "rmse")) for k, r in models.items()}
    pairs = []
    for block, name, order in schedule():
        pair = {}
        for revision in order:
            dest = args.collect / f"{block}-{name}-{revision}"
            pair[revision] = trial(args.bike, dest, name, builds[revision], models[name], task)
        pairs.append(dict(block=block, tag=name, pair=pair))
        print(block, name, "verified", flush=True)
    inputs(args.bike, task)
    check(pins == binaries(builds), "workers changed during collection")
    data = dict(protocol=sha(HERE / "bike.md"), study=sha(STUDY), workers=pins, traces=traces, pairs=pairs)
    validate(data)
    write(args.collect / "results.json", data)
    return data


def validate(data):
    check(data["protocol"] == sha(HERE / "bike.md") and data["study"] == sha(STUDY), "protocol or study")
    pins = data["workers"]
    check(tuple(pins) == BUILDS and all(len(v) == 2 for v in pins.values())
          and len({h for v in pins.values() for h in v if valid_sha(h)}) == 4, "release identities")
    base = {f'{r["engine"]}-{r["seed"]}': r for r in read(STUDY)["main"]["bike"]["runs"]
            if r["engine"] in RECIPES}
    check(data["traces"].keys() == base.keys() and all(map(valid_sha, data["traces"].values())), "traces")
    for row, (block, name, order) in zip(data["pairs"], schedule(), strict=True):
        check((row["block"], row["tag"], tuple(row["pair"])) == (block, name, order), "pair order")
        ref = base[name]
        for r in row["pair"].values():
            check(r["trace"] == data["traces"][name] and r["model"] == ref["fit"]["content_sha256"]
                  and r["selected"] == ref["fit"]["selected"] and r["answers"] == ref["answers_sha256"],
                  "validation, model or prediction drift")
            s = r["serving"]
            check(all(positive(r[k]) for k in ("wall_s", "cpu_s", "peak_bytes", "serve_s"))
                  and all(positive(s[k]) for k in ("first_ns", "load_ns", "peak_rss_bytes")), "cost")
            minimum = s["load_ns"] + s["first_ns"]
            for key, n in (("single_ns", 512), ("batch_ns", 128)):
                a, b, c = s[key]
                check(0 < a <= b <= c < math.inf, "request times")
                minimum += minimum_elapsed_ns(n, s[key])
            check(minimum <= r["serve_s"] * 1e9, "impossible request times")


def crosses(pair):
    before, after = pair
    return after - before >= max(1., .25 * before)


def render(data):
    validate(data)
    yield "# Bike Sharing · paired training replay"
    yield ""
    yield ("Four blocks × three seeds × two recipes, one fresh fit per build in every pair. "
           "All 48 fits matched their original validation curves, selected models, "
           "3,476 test predictions and 129 probe scores. Costs below are medians by seed, "
           "in `7ed8b30` → `81a7af8` order. CPU is training user + system time.")
    for recipe, label in zip(RECIPES, ("Scalar inputs", "Numeric ramps"), strict=True):
        rows = [r for r in data["pairs"] if r["tag"].startswith(recipe + "-")]
        times, costs = [], []
        for seed in SEEDS:
            pairs = [r["pair"] for r in rows if r["tag"] == f"{recipe}-{seed}"]
            by_build = [[p[k] for p in pairs] for k in BUILDS]
            times.append([median(r["wall_s"] for r in v) for v in by_build])

            def cell(fn):
                return " → ".join(f"{median(map(fn, v)):.3f}" for v in by_build)

            costs.append(f'| {seed} | {cell(lambda r: r["wall_s"])} | {cell(lambda r: r["cpu_s"])} '
                         f'| {cell(lambda r: r["peak_bytes"]/2**20)} '
                         f'| {cell(lambda r: r["serving"]["single_ns"][1]/1000)} '
                         f'| {cell(lambda r: r["serving"]["batch_ns"][1]/1000)} '
                         f'| {cell(lambda r: r["serving"]["peak_rss_bytes"]/2**20)} |')
        center = list(map(median, zip(*times)))
        count = sum(map(crosses, times))
        flags = [sum(crosses([r["pair"][k]["wall_s"] for k in BUILDS]) for r in rows
                     if next(iter(r["pair"])) == first) for first in BUILDS]
        found = crosses(center) and count >= 2 and min(flags) >= 4
        yield ""
        yield f'## {label} · flag {"reproduced" if found else "did not reproduce"}'
        yield ""
        yield (f'Median fit {center[0]:.3f} → {center[1]:.3f} s. Both thresholds crossed on {count}/3 '
               f'seeds, {flags[0]}/6 pairs with the original first and {flags[1]}/6 with the newer build first.')
        yield ""
        yield "| Seed | Fit s | CPU s | Fit MiB | Single p95 µs | Batch-64 p95 µs | Serve MiB |"
        yield "|---|---:|---:|---:|---:|---:|---:|"
        yield from costs
    yield ""
    yield ("The [decision rule](bike.md) concerns a large training slowdown. This small shared-host "
           "comparison cannot establish equivalence or isolate a code change. [Paired observations](bike.json)")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--input", type=resolve)
    mode.add_argument("--collect", type=resolve)
    for name in ("bike", "original", "current"):
        cli.add_argument("--" + name, type=resolve)
    args = cli.parse_args()
    if args.collect and not all((args.bike, args.original, args.current)):
        cli.error("collection requires --bike, --original and --current")
    data = collect(args) if args.collect else read(args.input or HERE / "bike.json")
    text = "\n".join(render(data)) + "\n"
    if args.collect or args.input:
        print(text, end="")
    else:
        check(text == (HERE / "bike-scores.md").read_text(encoding="utf-8"), "Bike report drift")
        print("Verified 24 Bike pairs, both orders, model hashes and serving costs")
