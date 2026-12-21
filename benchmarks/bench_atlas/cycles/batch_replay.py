"""Collect pass 004 training pairs and three-way serving trials in a private directory."""
from importlib.metadata import version
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

import native_004 as replay
from cycle import THREADS, write
from cycle_clocks import fingerprint, positive
from cycle_guard import MIB, pressure, run as guarded
from evidence import check, read, sha
from fit_pairs import binaries, train
from request_clocks import SCHEDULE, request_clocks

NEWS_MASK = "3bbd91429241b2a095ed07273997ba325679cd3264632fb7e9a35f02a44ac38d"


def runtime():
    return dict(system=[platform.system(), platform.machine()], python=platform.python_version(),
                packages={k: version(k) for k in ("numpy", "pandas", "scipy", "scikit-learn", "duckdb", "h5py")},
                fit_cpu=dict(clock="RUSAGE_CHILDREN", logical_cpus=os.cpu_count()))


def workers(builds):
    return dict(**binaries(builds), tree=[sha(builds["004"] / "examples/atlas_tree"),
                                          sha(Path(os.environ["ATLAS_XGBOOST"]))])


def split(folder, task):
    from splits import digest

    info = read(folder / "split.json")
    check(positive(info.pop("preparation_s")) and fingerprint(info) == replay.SPLITS[task["id"]]
          and info["partitions"] == task["partitions"], "split or schema drift")
    for name, part in task["partitions"].items():
        if "csv_sha256" in part:
            check(digest(folder / (name + ".csv")) == part["csv_sha256"], "CSV drift")
        check(digest(folder / (name + ".y")) == task["input"]["hashes"][name + ".y"], "label drift")
    return info


def inputs(folders, refs):
    from splits import digest

    for name, folder in folders.items():
        task = refs[name + "-42"][0]
        split(folder, task)
        files = {p.name: digest(p) for p in folder.iterdir() if p.suffix in (".ptr", ".col", ".f32", ".y")}
        check(files == task["input"]["hashes"], "encoded data or probe drift")
        if name == "news":
            check(digest(folder / "subset.npy") == NEWS_MASK, "subset drift")


def restore(args, refs, builds):
    from batch_recovery import recover
    from collect import encoded, worker, write as write_recipe
    from splits import recipe

    curves, fits, targets = {}, [], []
    saved, recovery = {}, {}
    if args.recover_fits:
        saved, curves["credit"], recovery["recovered"] = recover(
            args.recover_fits, args.reviewed, args.measure, refs, os.cpu_count())
    # Let each table reader and its allocator exit before starting a fit.
    for name in replay.TREES:
        folder = args.measure / name
        if not saved:
            subprocess.run([sys.executable, "-B", Path(__file__), name, args.data, folder],
                           check=True, timeout=900)
        task, native, _ = refs[name + "-42"]
        info = split(folder, task)
        if not saved:
            write_recipe(folder / "native-42.yaml", recipe(info, 42, False))
        check(sha(folder / "native-42.yaml") == native["fit"]["recipe_sha256"], "recipe drift")

    def fit(name, arm, dest):
        task, native, _ = refs[name + "-42"]
        record, curve, loop = train(args.measure / name, dest, "native-42", builds[arm], native, task)
        check(curves.setdefault(name, curve) == curve, "native validation drift")
        record["loop_s"] = loop
        targets.append((name, arm, dest, record))
        return record

    for block, order in replay.fit_order():
        pair = {}
        for arm in order:
            key = replay.fit_location(block, arm)
            dest = args.measure / key
            if key in saved:
                pair[arm] = saved[key]
                targets.append(("credit", arm, dest, pair[arm]))
            else:
                pair[arm] = fit("credit", arm, dest)
        fits.append(dict(block=block, case="credit-42", pair=pair))
        print("Home Credit", block, "verified", flush=True)
    ieee = fit("ieee", "004", args.measure / "ieee/native-42")

    trees = {}
    for name, pin in replay.TREES.items():
        folder = args.measure / name
        task, _, tree = refs[name + "-42"]
        encoded(folder, read(folder / "split.json"))
        check(read(folder / "encoded.json")["hashes"] == task["input"]["hashes"], "matrix drift")
        dest, model, execute = worker(folder, ("tree", 42))
        dest.mkdir()
        raw = execute("fit")
        write(dest / "fit.json", raw)
        curve = raw["validation_loss"]
        trees[name] = fingerprint(curve)
        ref = tree["fit"]
        check(trees[name] == pin and raw["version"] == ref["version"] == [3, 4, 1]
              and len(curve) == raw["epochs"] == ref["epochs"] and min(curve) == ref["minimum"]
              and curve.index(min(curve)) + 1 == raw["selected"] == ref["selected"]
              and sha(model) == ref["model_sha256"], "restored tree drift")
    # Check every selected native checkpoint, not just the first one used for serving.
    for name, arm, dest, record in targets:
        task, native, _ = refs[name + "-42"]
        output = export(args.measure / name, dest, builds[arm] / "examples/atlas_native",
                        dest / "best.safetensors", task, native)
        record["answers"] = output["answers"]
    return dict(curves=curves, fits=fits, ieee=ieee, trees=trees, **recovery)


def command(exe, action, folder, model, task, ref, dest):
    return [exe, action, folder, model, str(task["input"]["width"]), str(task["classes"]),
            "--seed", str(ref["seed"]), "--output", dest / (action + ".bin")]


def export(folder, dest, exe, model, task, ref):
    import numpy as np
    from collect import run
    from compact import identity
    from verify import quality

    tree = ref["engine"] == "tree"
    pin = sha(model) if tree else identity(model)
    check(pin == ref["fit"]["model_sha256" if tree else "content_sha256"], "selected model drift")
    raw = run(*command(exe, "score", folder, model, task, ref, dest))
    write(dest / "score.json", raw)
    path = dest / "score.bin"
    answers = sha(path)
    check(raw["rows"] == task["partitions"]["test"]["rows"] and answers == ref["answers_sha256"],
          "test export drift")
    values = np.fromfile(path, "<f8").reshape(raw["rows"], max(1, task["classes"]))
    scores = quality(folder, task, ref["engine"], values)
    check(scores == ref["metrics"], "quality drift")
    # Cold row, 64 singles and one batch in the worker's exact serialized order.
    expected = values[:1].tobytes() + values[:64].tobytes() * 2
    (dest / "expected.bin").write_bytes(expected)
    if task["id"] not in replay.TREES:
        check(sha(model.parent / "score.bin") == answers
              and (model.parent / "serve.bin").read_bytes() == expected, "saved predictions drift")
    return dict(model=pin, answers=answers, primary=scores[task["primary"]], served=sha(dest / "expected.bin"))


def summarize(raw):
    batch = raw["batch"]
    return dict(**request_clocks(raw), wall_s=raw["wall_s"], cpu_s=raw["cpu_s"],
                requests=[fingerprint(raw[k]) for k, _ in SCHEDULE],
                batch_total_ns=sum(batch), slowest_seven_ns=sum(sorted(batch)[-7:]))


def measure(args):
    from collect import BIN, fit_worker, run, worker

    root = args.measure
    builds = dict(zip(replay.ARMS[:2], (args.original, args.current), strict=True))
    pins = workers(builds)
    history = read(replay.PASS)["manifest"]
    env = runtime()
    check(BIN == args.current and pins["tree"][1] == history["workers"]["3.4.1"]
          and all(env[k] == history[k] for k in env) and all(os.environ[k] == "1" for k in THREADS)
          and os.environ.get("ATLAS_FIT_CPU") == "1", "runtime, thread or library drift")
    refs = replay.references()
    folders = {k: (root if k in replay.TREES else args.study) / k for k in replay.SPLITS}
    inputs({k: d for k, d in folders.items() if k not in replay.TREES}, refs)
    restored = restore(args, refs, builds)
    inputs(folders, refs)
    jobs, exports, models = {}, {}, {}
    for tag, (task, native, tree) in refs.items():
        folder = folders[task["id"]]
        exports[tag] = {}
        for arm in replay.ARMS:
            ref = tree if arm == "tree" else native
            _, model, _ = worker(folder, (ref["engine"], ref["seed"]))
            exe = args.current / "examples/atlas_tree" if arm == "tree" else builds[arm] / "examples/atlas_native"
            dest = root / f"export-{tag}-{arm}"
            dest.mkdir()
            models[model] = sha(model)
            jobs[tag, arm] = exe, folder, model, task, ref
            exports[tag][arm] = export(folder, dest, exe, model, task, ref)
    print("24 test exports verified", flush=True)

    triples = []
    for block, tag, order in replay.schedule():
        pair = {}
        for arm in order:
            dest = root / f"serve-{block}-{tag}-{arm}"
            dest.mkdir()
            exe, folder, model, task, ref = jobs[tag, arm]
            raw = fit_worker(run, *command(exe, "serve", folder, model, task, ref, dest))
            write(dest / "serve.json", raw)
            served = sha(dest / "serve.bin")
            check(served == exports[tag][arm]["served"], "serving drift")
            pair[arm] = dict(**summarize(raw), served=served)
        triples.append(dict(block=block, case=tag, pair=pair))
        print(block, tag, "verified", flush=True)
    inputs(folders, refs)
    check(pins == workers(builds) and all(sha(p) == h for p, h in models.items()), "worker or model changed")
    write(root / "trials.json", dict(protocol=sha(replay.PROTOCOL), study=sha(replay.STUDY),
                                     pass_004=sha(replay.PASS), runtime=env, workers=pins,
                                     splits=replay.SPLITS, **restored, exports=exports, triples=triples))


def collect(args):
    root = args.collect
    root.mkdir(mode=0o700)
    check(not any(k.startswith("Malloc") for k in os.environ) and "ATLAS_XGBOOST" in os.environ,
          "use the standard allocator and set ATLAS_XGBOOST")
    check(not pressure() and shutil.disk_usage(root).free > 8192*MIB, "insufficient headroom")
    env = dict(os.environ, **dict.fromkeys(THREADS, "1"), ATLAS_BIN=str(args.current), ATLAS_FIT_CPU="1",
               ATLAS_XGBOOST_VERSION="3.4.1")
    cmd = [sys.executable, "-B", replay.HERE / "native_004.py", "--measure", root,
           "--atlas", args.atlas, "--data", args.data or args.atlas / "data", "--study", args.study,
           "--original", args.original, "--current", args.current]
    if args.recover_fits:
        cmd.extend(["--recover-fits", args.recover_fits, "--reviewed", args.reviewed])
    proc = guarded(cmd, root, env, timeout_s=5400, rss_mib=4608, reserve_mib=1024)
    write(root / "process.json", proc)
    check(proc["exit"] == 0 and proc["stop"] is None, str(proc))
    data = dict(process=proc, **read(root / "trials.json"))
    replay.validate(data)
    write(root / "native-004.json", data)
    return data


if __name__ == "__main__":
    from tables import prepare_table
    name, data, folder = sys.argv[1:]
    check(name in replay.TREES, "unexpected scale task")
    prepare_table(name, Path(data), Path(folder))
