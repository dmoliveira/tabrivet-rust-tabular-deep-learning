"""Rebuild the two flagged classification splits, or verify their paired fit evidence."""
import argparse
import os
from pathlib import Path
from statistics import mean
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from atlas_paths import resolve
from cycle import THREADS, write
from cycle_records import fingerprint
from evidence import check, read, sha
from fit_pairs import binaries, costs, decision, dense_trial, schedule, verify_dense

STUDY = HERE.parent / "results.json"
PROTOCOL = HERE / "classifiers.md"
BUILDS = ("7ed8b30", "82c5d54")
TASKS = {"ramps": "bank", "native": "har"}
CURVES = "7ee253838c05bc24060a75356bc4de2f2b59a69223b8db5eb757cdf0e9f55a95"


def references():
    main = read(STUDY)["main"]
    return {f'{engine}-{r["seed"]}': (main[name], r) for engine, name in TASKS.items()
            for r in main[name]["runs"] if r["engine"] == engine}


def prepare_inputs(atlas, data, root, refs):
    from collect import write as write_recipe
    from splits import digest, prepare, profiles, recipe

    pinned = profiles(atlas)
    for engine, name in TASKS.items():
        source = root / name
        info = prepare(pinned[name], name, data, source)
        models = [(tag, task, row) for tag, (task, row) in refs.items() if row["engine"] == engine]
        task = models[0][1]
        check(all(info[k] == task[k] for k in ("id", "source_sha256", "partitions", "classes", "primary")),
              "split or source drift")
        for part in info["partitions"]:
            label = part + ".y"
            check(digest(source / label) == task["input"]["hashes"][label], "label drift")
        for tag, _, row in models:
            path = source / (tag + ".yaml")
            write_recipe(path, recipe(info, row["seed"], engine == "ramps"))
            check(sha(path) == row["fit"]["recipe_sha256"], "recipe drift")


def collect(args):
    os.environ.update(dict.fromkeys(THREADS, "1"))
    builds = dict(zip(BUILDS, (args.original, args.current), strict=True))
    pins = binaries(builds)
    check(len(set(sum(pins.values(), []))) == 4, "need independent release builds")
    refs = references()
    args.collect.mkdir(mode=0o700)
    prepare_inputs(args.atlas, args.data or args.atlas / "data", args.collect, refs)
    curves, pairs = {}, []
    for block, tag, order in schedule(BUILDS, TASKS):
        task, base = refs[tag]
        pair = {}
        for key in order:
            dest = args.collect / f"{block}-{tag}-{key}"
            pair[key], curve = dense_trial(args.collect / task["id"], dest, tag, builds[key], task, base)
            check(curves.setdefault(tag, curve) == curve, "validation trajectory changed")
        pairs.append(dict(block=block, tag=tag, pair=pair))
        print(block, tag, "verified", flush=True)
        if len(curves) == len(refs):
            check(fingerprint(curves) == CURVES, "original validation losses changed")
    check(pins == binaries(builds), "workers changed")
    data = dict(protocol=sha(PROTOCOL), study=sha(STUDY), workers=pins, curves=curves, pairs=pairs)
    validate(data)
    write(args.collect / "classifiers.json", data)
    return data


def validate(data, *, published=False):
    check(data.keys() == {"protocol", "study", "workers", "curves", "pairs"}
          and data["protocol"] == sha(PROTOCOL) and data["study"] == sha(STUDY)
          and fingerprint(data["curves"]) == CURVES, "protocol, study or validation curves")
    verify_dense(data, BUILDS, schedule(BUILDS, TASKS), references())
    if published:
        old = read(HERE / "bike.json")["workers"][BUILDS[0]]
        current = read(HERE / "002.json")["manifest"]
        check(current["revision"].startswith(BUILDS[1]) and data["workers"][BUILDS[0]] == old
              and data["workers"][BUILDS[1]] == [current["workers"][k] for k in ("cli", "atlas_native")],
              "different release workers")


def render(data):
    yield "# Bank Marketing and HAR · paired training replay"
    yield ""
    yield ("Four fresh fits per seed per build. Medians in `7ed8b30` → `82c5d54` order, "
           "with the full range of fit times. Loop includes validation and checkpointing. "
           "CPU is child user + system time. RSS is each worker’s high-water mark.")
    for engine, label, metric in (("ramps", "Bank Marketing · ramps", "average precision"),
                                  ("native", "Human Activity Recognition", "macro F1")):
        found, text, samples = decision(data["pairs"], BUILDS, engine)
        yield ""
        yield f'## {label} · flag {"reproduced" if found else "did not reproduce"}'
        yield ""
        yield text
        yield ""
        primary = mean(group[0][0]["primary"] for group in samples.values())
        yield f"Mean test {metric} ↑: {primary:.6f} for both builds across three seeds."
        yield ""
        yield from costs(samples, loop=True)
    yield ""
    yield ("All 48 fits matched the original validation curves and selected models. Across repeats, "
           "that covers 1,000 epoch checks, 287,760 test rows and 6,192 probe rows. "
           "Each fit had 512 timed singles and 128 batches of 64. "
           "Only fit wall enters the decision. Shared-host results cannot establish equivalence "
           "or identify the cause of a slow run.")
    yield ""
    yield "[Decision rule](classifiers.md) · [Measurements](classifiers.json) · [Reproduction](README.md)"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--input", type=resolve)
    mode.add_argument("--collect", type=resolve)
    for option in ("atlas", "data", "original", "current"):
        cli.add_argument("--" + option, type=resolve)
    args = cli.parse_args()
    if args.collect and not all((args.atlas, args.original, args.current)):
        cli.error("collection requires --atlas, --original and --current")
    payload = collect(args) if args.collect else read(args.input or HERE / "classifiers.json")
    validate(payload, published=not (args.collect or args.input))
    text = "\n".join(render(payload)) + "\n"
    if args.collect or args.input:
        print(text, end="")
    else:
        check(text == (HERE / "classifiers-scores.md").read_text(encoding="utf-8"), "classifier report drift")
        print("Verified 24 classifier pairs, six original validation trajectories and both execution orders")
