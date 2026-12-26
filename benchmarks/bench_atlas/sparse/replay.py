"""Measure staged and direct CSR fits and a longer validation budget on two text corpora."""
import argparse
from importlib.metadata import version
import os
import platform
import shutil
import signal
import sys

from summary import (ARMS, MASKS, PACKAGES, PROTOCOL, STUDY, check, fingerprint, read,
                     schedule, sha, signature, validate)
from atlas_paths import resolve
from cycle import THREADS, write
from cycle_guard import MIB, pressure, run
from request_clocks import request_clocks


def inputs(folder, task):
    info = read(folder / "split.json")
    check(all(info[k] == task[k] for k in ("id", "primary", "outer", "partitions", "source_sha256",
                                          "classes", "test_matching_outer_train", "validation_matching_fit"))
          and info["width"] == task["input"]["width"], "split or feature drift")
    pins = task["input"]["hashes"]
    check(len(pins) == 15 and all(sha(folder / name) == pin for name, pin in pins.items()), "matrix drift")
    mask = sha(folder / "subset.npy")
    check(mask == MASKS[task["id"]], "subset mask")
    for row in task["runs"]:
        label = row["engine"] + (f'-{row["seed"]}' if row["seed"] else "")
        check(sha(folder / label / "score.bin") == row["answers_sha256"], "archived score drift")
    return [signature(task), mask]


def changes(folder, task, seed, values):
    import numpy as np

    y = np.fromfile(folder / "test.y", "<f4")
    mask = np.load(folder / "subset.npy", allow_pickle=False)
    check(mask.shape == y.shape and mask.dtype == bool, "subset rows")
    old = np.fromfile(folder / f"native-{seed}/score.bin", "<f8").reshape(values.shape)
    before, after = old.argmax(1) == y, values.argmax(1) == y

    def count(rows):
        return [int((~before & after & rows).sum()), int((before & ~after & rows).sum())]

    return dict(full=count(True), subset=count(mask))


def trial(worker, folder, task, seed, arm, dest):
    import numpy as np
    from collect import fit_worker, run as invoke
    from compact import identity
    from verify import quality

    dest.mkdir()
    model = dest / "best.safetensors"
    classes = task["classes"]
    args = [folder, model, str(task["input"]["width"]), str(classes)]
    extra = [] if arm == "staged" else ["--direct-csr"]
    if arm == "long":
        extra += ["--epochs", "64"]
    fit = fit_worker(invoke, worker, "fit", *args, "--seed", str(seed), *extra)
    write(dest / "fit.json", fit)
    check(fit["epochs"] == len(fit["validation_loss"]) == ARMS[arm]
          and identity(model) == fit["content_sha256"], "training or save failed")
    results = {}
    for action in ("score", "serve"):
        results[action] = invoke(worker, action, *args, "--output", dest / (action + ".bin"))
        write(dest / (action + ".json"), results[action])
    scores, raw = results["score"], results["serve"]
    values = np.fromfile(dest / "score.bin", "<f8").reshape(-1, classes)
    metrics = quality(folder, task, "native", values)
    check(scores["rows"] == len(values) and identity(model) == fit["content_sha256"], "export or reload")
    probe = dest / "serve.bin"
    check(probe.read_bytes() == values[:1].tobytes() + values[:64].tobytes() * 2, "serving drift")
    record = dict(selected=fit["selected"], losses=fit["validation_loss"], model=fit["content_sha256"],
                  size=model.stat().st_size, answers=sha(dest / "score.bin"), probe=sha(probe), metrics=metrics)
    cost = dict(result=fingerprint(record), wall_s=fit["wall_s"], cpu_s=fit["cpu_s"],
                peak_bytes=fit["peak_rss_bytes"], export_s=scores["wall_s"], serve_s=raw["wall_s"],
                serving=request_clocks(raw), clocks=fingerprint([raw["single"], raw["batch"]]))
    return record, cost, changes(folder, task, seed, values)


def measure(args):
    root = args.measure
    main = read(STUDY)["main"]

    def pins():
        return dict(protocol=sha(PROTOCOL), study=sha(STUDY), worker=sha(args.worker),
                    inputs={k: inputs(args.study / k, main[k]) for k in MASKS})

    original = pins()
    records, trials = {}, []
    for block, name, seed, order in schedule():
        key = f"{name}-{seed}"
        models = records.setdefault(key, {})
        runs = {}
        for arm in order:
            dest = root / f"{block}-{name}-{arm}"
            record, runs[arm], change = trial(args.worker, args.study / name, main[name], seed, arm, dest)
            kind = "long" if arm == "long" else "short"
            check(models.setdefault(kind, record) == record, "unrepeatable curve, model or score")
            if kind == "short":
                ref, = [r for r in main[name]["runs"] if r["engine"] == "native" and r["seed"] == seed]
                check(record["answers"] == ref["answers_sha256"] and record["metrics"] == ref["metrics"]
                      and record["model"] == ref["fit"]["content_sha256"], "16-epoch result drift")
            else:
                check(models.setdefault("changes", change) == change, "unrepeatable class changes")
        trials.append(dict(block=block, task=name, seed=seed, runs=runs))
        print(block, key, "verified", flush=True)
    check(original == pins(), "input or worker changed")
    write(root / "trials.json", dict(**original, system=[platform.system(), platform.machine()],
                                      python=platform.python_version(), packages={k: version(k) for k in PACKAGES},
                                      cpus=os.cpu_count(), records=records, trials=trials))


def collect(args):
    root = args.collect
    root.mkdir(mode=0o700)
    check(not any(k.startswith("Malloc") for k in os.environ) and not pressure()
          and shutil.disk_usage(root).free > 1536*MIB, "allocator or headroom")
    env = dict(os.environ, **dict.fromkeys(THREADS, "1"), ATLAS_FIT_CPU="1")
    cmd = [sys.executable, "-B", __file__, "--measure", root, "--worker", args.worker, "--study", args.study]
    stats = run(cmd, root, env, timeout_s=1800, rss_mib=1024, reserve_mib=1024)
    write(root / "process.json", stats)
    check(stats["exit"] == 0 and stats["stop"] is None, str(stats))
    data = dict(process=stats, **read(root / "trials.json"))
    validate(data)
    write(root / "results.json", data)
    print("Verified 36 sparse fits, 585,576 scored rows and 23,040 timed requests")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--collect", type=resolve)
    mode.add_argument("--measure", type=resolve)
    cli.add_argument("--worker", type=resolve, required=True)
    cli.add_argument("--study", type=resolve, required=True)
    args = cli.parse_args()
    if args.measure:
        measure(args)
    else:
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
        collect(args)
