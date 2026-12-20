"""Train one version on retained inputs. Each version owns its scratch directory."""
import argparse
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import mkdtemp

from collect import CLI, ENV, NATIVE, TREE, dense_fit, digest, run, write
from evidence import HERE, check, read
from refit_report import ARMS, TASKS, trials
from splits import TEXT, recipe, resolve


def inputs(folder, task):
    info = read(folder / "split.json")
    check(all(info[k] == task[k] for k in ("id", "partitions", "classes", "primary")), "split drift")
    for part, data in info["partitions"].items():
        if "csv_sha256" in data:
            check(digest(folder / f"{part}.csv") == data["csv_sha256"], "changed rows")
    for key, root in (("input", folder), ("ramp_input", folder / "ramps")):
        if key in task:
            for name, expected in task[key]["hashes"].items():
                check(digest(root / name) == expected, "changed input matrix or labels")
    for row in task["runs"]:
        base = folder / tag(row)
        check(digest(base / "score.bin") == row["answers_sha256"], "reference predictions")
        if "recipe_sha256" in row["fit"]:
            path = base.with_suffix(".yaml")
            check(digest(path) == row["fit"]["recipe_sha256"] and
                  read(path) == recipe(info, row["seed"], row["engine"] == "ramps"), "recipe drift")
    return info


def tag(row):
    return row["engine"] if row["seed"] is None else f'{row["engine"]}-{row["seed"]}'


def libraries(args):
    ext = "dylib" if sys.platform == "darwin" else "so"
    return {v: path / f"xgboost/lib/libxgboost.{ext}"
            for v, path in [("3.2.0", args.old_xgb), ("3.4.1", args.xgb)]}


def check_libraries(args):
    # The worker reports the fitting version. Probe both scoring libraries
    # independently before the run; a saved UBJ identifies its writer only.
    probe = """
import ctypes, json, sys
lib = ctypes.CDLL(sys.argv[1])
parts = [ctypes.c_int() for _ in range(3)]
lib.XGBoostVersion.restype = None
lib.XGBoostVersion(*(ctypes.byref(v) for v in parts))
print(json.dumps({"version": ".".join(str(v.value) for v in parts)}))
"""
    for expected, lib in libraries(args).items():
        actual = run(sys.executable, "-IB", "-c", probe, lib)
        check(actual["version"] == expected, f"expected XGBoost {expected}, found {actual['version']}")


def manifest(args):
    record = dict(protocol=digest(HERE / "refit.md"), reference=digest(HERE / "results.json"))
    if args.arm == "tree":
        record["libraries"] = {v: digest(p) for v, p in libraries(args).items()}
        check(record["libraries"]["3.2.0"] != record["libraries"]["3.4.1"], "same tree library")
        record["worker"] = digest(TREE)
    elif args.arm == "linear":
        record["worker"] = digest(HERE / "linear.py")
        record["versions"] = {k: version(k) for k in ("scikit-learn", "numpy", "scipy")}
        check(record["versions"]["scikit-learn"] == "1.8.0", "reference sklearn")
    else:
        record.update(cli=digest(CLI), worker=digest(NATIVE),
                      reference_worker=digest(args.reference / "examples" / NATIVE.name))
        check(record["worker"] != record["reference_worker"] and
              record["cli"] != digest(args.reference / CLI.name), "same Rust workers")
    return record


def tree(args, source, dest, shape, seed, *, worker=TREE):
    lib = libraries(args)
    model = dest / "trees.ubj"
    env = dict(ENV, ATLAS_XGBOOST=str(lib["3.2.0"]), ATLAS_XGBOOST_VERSION="3.2.0")
    if not (dest / "fit.json").exists():
        result = run(worker, "fit", source, model, *shape, "--seed", str(seed), env=env)
        check(result["version"] == [3, 2, 0], "unexpected training runtime")
        write(dest / "fit.json", result)
    for name, runtime in (("score", "3.2.0"), ("replay", "3.4.1")):
        if not (dest / f"{name}.json").exists():
            result = run(worker, "score", source, model, *shape, "--output", dest / f"{name}.bin",
                         env=dict(env, ATLAS_XGBOOST=str(lib[runtime]), ATLAS_XGBOOST_VERSION=runtime))
            write(dest / f"{name}.json", result)


def linear(args, folder, dest, shape):
    # Import the common numeric stack before making the isolated wheel visible.
    load = """
import runpy, sys, numpy, scipy
root = sys.argv.pop(1)
if root:
    sys.path.insert(0, root)
import sklearn
versions = (sklearn.__version__, numpy.__version__, scipy.__version__)
if versions != (sys.argv.pop(1), "2.3.5", "1.18.1"):
    sys.exit(f"wrong runtime: {versions}")
runpy.run_path(sys.argv.pop(1), run_name="__main__")
"""
    for action in ("fit", "score", "replay"):
        if (dest / f"{action}.json").exists():
            continue
        wheel, expected = ("", "1.8.0") if action == "replay" else (args.sklearn, "1.7.2")
        result = run(sys.executable, "-IB", "-c", load, wheel, expected, HERE / "linear.py",
                     action, folder, *shape)
        result["runtime"] = expected
        write(dest / f"{action}.json", result)


def native(args, source, folder, dest, info, row, shape):
    text = info["id"] in TEXT
    ramps = row["engine"] == "ramps"
    model = dest / "best.safetensors"
    if not (dest / "fit.json").exists():
        if text:
            dest.mkdir()
            write(dest / "fit.json", run(NATIVE, "fit", source, model, *shape, "--seed", str(row["seed"])))
        else:
            dense_fit(folder, info, row["seed"], ramps)
    if not text:
        check(digest(dest.with_suffix(".yaml")) == row["fit"]["recipe_sha256"], "YAML drift")
    if not (dest / "score.json").exists():
        data = source / "ramps" if ramps else source
        write(dest / "score.json", run(NATIVE, "score", data, model, *shape, "--output", dest / "score.bin"))
    if not (dest / "replay.json").exists():
        if text:
            result = run(args.reference / "examples" / NATIVE.name, "score", source, model,
                         *shape, "--output", dest / "replay.bin")
        else:
            result = run(CLI, "predict", model, source / "test.csv", "--batch-size", "512",
                         "--output", dest / "replay.csv")
        write(dest / "replay.json", result)


def preserve_partial(dest):
    """Only called for an explicitly resumed, stopped worker with matching pins."""
    if not (dest / "fit.json").exists():
        partial = [dest, dest.with_suffix(".yaml")]
    else:
        partial = [dest / f"{action}.{suffix}" for action in ("score", "replay")
                   if not (dest / f"{action}.json").exists() for suffix in ("bin", "csv")]
    partial = [p for p in partial if p.exists()]
    if partial:
        archive = Path(mkdtemp(dir=dest.parent, prefix=f"interrupted-{dest.name}-"))
        for path in partial:
            path.rename(archive / path.name)


def collect(args):
    main = read(HERE / "results.json")["main"]
    pins = manifest(args)
    if args.arm == "tree":
        check_libraries(args)
    for name in args.tasks or TASKS:
        task = main[name]
        source, folder = args.study / name, args.output / args.arm / name
        info = inputs(source, task)
        if folder.exists():
            check(read(folder / "workers.json") == pins, "workers changed during resume")
        else:
            folder.mkdir(parents=True)
            write(folder / "workers.json", pins)
        links = ()
        if args.arm == "linear":
            links = task["input"]["hashes"]
        elif args.arm != "tree" and name not in TEXT:
            links = ("fit.csv", "valid.csv")
        for key in links:
            path = folder / key
            if not path.exists():
                path.symlink_to(source / key)
            check(path.samefile(source / key), "resume inputs changed")
        for row in trials(task, args.arm):
            dest = folder / tag(row)
            if args.resume:
                preserve_partial(dest)
            matrix = task["ramp_input" if row["engine"] == "ramps" else "input"]
            shape = [str(matrix["width"]), str(task["classes"])]
            if args.arm in ("tree", "linear"):
                dest.mkdir(exist_ok=True)
                if args.arm == "tree":
                    tree(args, source, dest, shape, row["seed"])
                else:
                    linear(args, folder, dest, shape)
            else:
                native(args, source, folder, dest, info, row, shape)
            for part in ("score", "replay"):
                check(read(dest / f"{part}.json")["rows"] == info["partitions"]["test"]["rows"],
                      "test length")
            print(args.arm, name, tag(row), "recorded", flush=True)
        check(manifest(args) == pins, "workers changed")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study", type=resolve)
    cli.add_argument("output", type=resolve)
    cli.add_argument("arm", choices=ARMS)
    cli.add_argument("--tasks", nargs="+", choices=TASKS)
    cli.add_argument("--resume", action="store_true", help="archive unfinished files from a stopped worker")
    cli.add_argument("--reference", type=resolve, help="7ed8b30 target/release (Rust arms)")
    cli.add_argument("--sklearn", type=resolve, help="isolated 1.7.2 wheel directory")
    for key in ("old-xgb", "xgb"):
        cli.add_argument("--" + key, type=resolve, help="unpacked XGBoost wheel directory")
    args = cli.parse_args()
    for key in {"tree": ["old_xgb", "xgb"], "linear": ["sklearn"]}.get(args.arm, ["reference"]):
        if not getattr(args, key):
            cli.error(f"{args.arm} needs --{key.replace('_', '-')}")
    collect(args)
