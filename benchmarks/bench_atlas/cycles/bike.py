"""Paired replay of the two native training flags from pass 001."""
import argparse
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from atlas_paths import resolve
from cycle import THREADS, write
from cycle_records import fingerprint
from evidence import check, read, sha
from fit_pairs import binaries, costs, decision, schedule, score, train, verify

STUDY = HERE.parent / "results.json"
BUILDS = ("7ed8b30", "81a7af8")
RECIPES = ("native", "ramps")


def trial(source, dest, tag, build, base, task):
    from refit_compare import trace

    record, curve, _ = train(source, dest, tag, build, base, task)
    check(curve == trace(source / tag, base["fit"], "rmse"), "validation trajectory changed")
    data = source / "ramps" if base["engine"] == "ramps" else source
    return record | score(data, dest, build, base, task)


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
    for block, name, order in schedule(BUILDS, RECIPES):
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
    base = {f'{r["engine"]}-{r["seed"]}': r for r in read(STUDY)["main"]["bike"]["runs"]
            if r["engine"] in RECIPES}
    verify(data, BUILDS, RECIPES, base, data["traces"])


def render(data):
    validate(data)
    yield "# Bike Sharing · paired training replay"
    yield ""
    yield ("Four blocks × three seeds × two recipes, one fresh fit per build in every pair. "
           "All 48 fits matched their original validation curves, selected models, "
           "3,476 test predictions and 129 probe scores. Costs below are medians by seed, "
           "in `7ed8b30` → `81a7af8` order. CPU is training user + system time.")
    for recipe, label in zip(RECIPES, ("Scalar inputs", "Numeric ramps"), strict=True):
        found, text, samples = decision(data["pairs"], BUILDS, recipe)
        yield ""
        yield f'## {label} · flag {"reproduced" if found else "did not reproduce"}'
        yield ""
        yield text
        yield ""
        yield from costs(samples)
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
