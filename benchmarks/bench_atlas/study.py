"""Run complete, ordered tasks from a read-only Atlas cache. Never replace a measurement."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from collect import CLI, ENV, NATIVE, TREE, digest, read, references, train_native
from extras import EXTRAS, prepare_extra
from splits import METRIC, RAMPS, SCALE, prepare, profiles, require, resolve
from tables import TABLES, prepare_churn, prepare_table
from verify import collect_predictions


def prepare_task(name, atlas, data, folder):
    if name in EXTRAS:
        return prepare_extra(name, data, folder)
    if name in TABLES:
        return prepare_table(name, data, folder)
    if name == "rel":
        return prepare_churn(atlas, data, folder)
    if name in SCALE:
        from sensors import prepare_sensor
        return prepare_sensor(name, data, folder)
    source = "concrete" if name == "mixtures" else name
    return prepare(profiles(atlas)[source], name, data, folder)


def check_trees(args, folders, *, selected=()):
    requested = [arg for seed in selected for arg in ("--seed", str(seed))]
    for version, wheel in (("3.2.0", args.old_xgb), ("3.4.1", args.xgb)):
        subprocess.run([sys.executable, "-B", Path(__file__).with_name("inplace.py"),
                        version, wheel, *folders, *requested], check=True, timeout=900, env=ENV)
        for folder in folders:
            report = read(folder / f"xgb-{version}.json")
            if selected:
                require([c["seed"] for c in report["checks"]] == list(selected), "tree seed order")
            require(all(c["max_abs"] == 0 for c in report["checks"]), "tree version disagreement")


def run_task(args, name, folder):
    info = prepare_task(name, args.atlas, args.data, folder)
    train_native(folder, info)
    references(folder, info)
    collect_predictions(folder, info, args.previous)
    check_trees(args, [folder])
    print(name, "verified", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=resolve, help="local evidence directory")
    parser.add_argument("tasks", nargs="+", choices=[*METRIC, *EXTRAS, *SCALE])
    parser.add_argument("--atlas", type=resolve, default="../BenchAtlas")
    parser.add_argument("--data", type=resolve, help="default: <atlas>/data; accepts @data/ paths")
    parser.add_argument("--previous", type=resolve, required=True, help="previous target/release")
    parser.add_argument("--old-xgb", type=resolve, required=True, help="unpacked 3.2.0 wheel directory")
    parser.add_argument("--xgb", type=resolve, required=True, help="unpacked 3.4.1 wheel directory")
    parser.add_argument("--compact", action="store_true", help="retain only aggregate JSON on disk")
    parser.add_argument("--scratch-parent", type=resolve, help="parent for temporary compact inputs")
    args = parser.parse_args()
    if args.scratch_parent and not args.compact:
        parser.error("--scratch-parent requires --compact")
    args.data = args.data or args.atlas / "data"
    args.root.mkdir(parents=True, exist_ok=True)
    binaries = [CLI, NATIVE, TREE, args.previous / CLI.name, args.previous / "examples" / NATIVE.name,
                Path(os.environ["ATLAS_XGBOOST"])]
    print("worker SHA-256", [digest(p) for p in binaries], flush=True)
    for name in args.tasks:
        dest = args.root / name
        if dest.exists():
            from evidence import extract
            require(all((dest / f"{f}.json").is_file() for f in
                        ("results", "split", "encoded", "xgb-3.2.0", "xgb-3.4.1"))
                    and (name not in RAMPS or (dest / "ramps/encoded.json").is_file()),
                    f"{name}: incomplete run, inspect before resuming")
            require(extract(dest)["id"] == name, f"{name}: wrong task")
            print(name, "already collected", flush=True)
            continue
        if not args.compact:
            run_task(args, name, dest)
            continue
        # Scratch belongs exclusively to this invocation. Preserve all aggregate
        # records (including partial fit reports on error), never copy data rows.
        with TemporaryDirectory(dir=args.scratch_parent or args.root, prefix=f".{name}-") as tmp:
            folder = Path(tmp) / name
            try:
                run_task(args, name, folder)
            finally:
                for path in folder.rglob("*.json"):
                    if path.name in {"results.json", "split.json", "encoded.json", "fit.json",
                                     "score.json", "serve.json", "xgb-3.2.0.json", "xgb-3.4.1.json"}:
                        target = dest / path.relative_to(folder)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(path, target)


if __name__ == "__main__":
    main()
