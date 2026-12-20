"""Compare archived and newly fitted checkpoints. Publish only aggregate diagnostics."""
import argparse
import hashlib
import json
import sys

import numpy as np

from collect import digest, run
from compact import identity
from evidence import HERE, VERSIONS, check, read
from refit import inputs, tag
from refit_report import ARMS, TASKS, bindings, trials, validate, verify_workers
from splits import TEXT, resolve
from verify import compare, quality


def trace(path, fit, metric):
    if "validation_loss" in fit:
        values = fit["validation_loss"]
    else:
        events = map(json.loads, (path / "metrics.jsonl").read_bytes().splitlines())
        epochs = [e for e in events if e["event"] == "epoch"]
        check([e["epoch"] for e in epochs] == list(range(1, len(epochs) + 1)), "epoch order")
        values = [e["validation"][metric] for e in epochs]
        check(min(values) == fit["validation"][metric], "minimum loss")
    check(len(values) == fit["epochs"] and np.isfinite(values).all() and
          values.index(min(values)) + 1 == fit["selected"], "checkpoint selection")
    return values


def trajectory(task, ref, before, after, fit):
    metric = "log_loss" if task["classes"] else "rmse"
    a = trace(before, read(before / "fit.json"), metric)
    b = trace(after, fit, metric)
    base = ref["fit"]
    check(len(a) == base["epochs"] and a.index(min(a)) + 1 == base["selected"] and
          min(a) == (base["minimum"] if "minimum" in base else base["validation"][metric]),
          "archived checkpoint")
    changes = [i for i, (old, new) in enumerate(zip(a, b), 1) if old != new]
    changes.extend(range(min(len(a), len(b)) + 1, max(len(a), len(b)) + 1))
    return dict(epochs=len(b), selected=fit["selected"], minimum=min(b),
                loss_changes=len(changes), first_change=changes[0] if changes else None)


def tree_bytes(xgb, file, width, rounds):
    tree = xgb.Booster(params={"nthread": 1}, model_file=file)
    check(tree.num_boosted_rounds() == rounds and tree.num_features() == width, "tree slice")
    # Both models are written back by the same library, including its version tag.
    return bytes(tree.save_raw(raw_format="ubj"))


def model(task, ref, before, after, fit, xgb):
    engine = ref["engine"]
    base = ref["fit"]
    if engine in ("native", "ramps"):
        key = "content_sha256"
        check(identity(before / "best.safetensors") == base[key], "reference model")
        content = identity(after / "best.safetensors")
        if task["id"] in TEXT:
            check(content == fit[key], "sparse checkpoint")
        else:
            check(digest(after.with_suffix(".yaml")) == fit["recipe_sha256"] == base["recipe_sha256"],
                  "fitted recipe")
            check(read(after / "replay.json")["model_content_sha256"] == content, "CSV checkpoint")
        return {key: content, "same_model": content == base[key]}
    file = "trees.ubj" if engine == "tree" else "model.npz"
    old, new = before / file, after / file
    check(digest(old) == base["model_sha256"], "changed reference model")
    record = dict(model_sha256=digest(new), version=fit["version"])
    if engine == "tree":
        width = task["input"]["width"]
        a = tree_bytes(xgb, old, width, base["selected"])
        b = tree_bytes(xgb, new, width, fit["selected"])
        return dict(**record, same_model=a == b)
    check(fit["model"] == base["model"], "linear estimator changed")
    with np.load(old, allow_pickle=False) as a, np.load(new, allow_pickle=False) as b:
        check(a.files == b.files == ["coef", "intercept"], "linear arrays")
        same = all(a[k].dtype == b[k].dtype and np.array_equal(a[k], b[k]) for k in a.files)
    return dict(**record, same_model=same, n_iter=fit["n_iter"])


def replay(path, task, scores, engine):
    classes = task["classes"]
    if engine in ("native", "ramps") and task["id"] not in TEXT:
        with (path / "replay.csv").open() as handle:
            check(handle.readline().strip().split(",") ==
                  ["prediction", *(f"probability_{i}" for i in range(classes))], "column order")
            other = np.loadtxt(handle, delimiter=",", ndmin=2)
        if classes:
            check(np.array_equal(other[:, 0], other[:, 1:].argmax(1)), "CSV labels")
            other = other[:, 1:]
    else:
        other = np.fromfile(path / "replay.bin", "<f8").reshape(scores.shape)
    result = compare(other, scores, classes)
    result["sha256"] = hashlib.sha256(other.astype("<f8").tobytes()).hexdigest()
    return result


def evaluate(source, folder, task, ref, xgb):
    before, after = source / tag(ref), folder / tag(ref)
    fit = read(after / "fit.json")
    engine, classes = ref["engine"], task["classes"]
    rows = task["partitions"]["test"]["rows"]
    arrays = [np.fromfile(root / "score.bin", "<f8").reshape(rows, max(1, classes))
              for root in (before, after)]
    old, new = arrays
    check(digest(before / "score.bin") == ref["answers_sha256"], "reference digest")
    for action in ("score", "replay"):
        check(read(after / f"{action}.json")["rows"] == rows, "prediction coverage")
    primary = task["primary"]
    check(quality(source, task, engine, old)[primary] == ref["metrics"][primary], "reference score")
    record = dict(engine=engine, seed=ref["seed"], wall_s=fit["wall_s"], peak_rss_bytes=fit["peak_rss_bytes"],
                  primary=quality(source, task, engine, new)[primary], answers_sha256=digest(after / "score.bin"),
                  values_changed=int(np.count_nonzero(new != old)), **compare(new, old, classes),
                  replay=replay(after, task, new, engine), **model(task, ref, before, after, fit, xgb))
    if engine != "linear":
        record.update(trajectory(task, ref, before, after, fit))
    return record


def sampling(args, libraries):
    reports = {}
    script = HERE / "refit_sampling.py"
    for version, wheel, root in zip(VERSIONS, (args.old_xgb, args.xgb),
                                    (args.output / "tree", args.study), strict=True):
        ext = "dylib" if sys.platform == "darwin" else "so"
        check(digest(wheel / f"xgboost/lib/libxgboost.{ext}") == libraries[version], "diagnostic library")
        result = run(sys.executable, "-IB", script, wheel, "--concrete", args.study / "concrete",
                     root / "concrete")
        check(result["version"] == version, "diagnostic runtime")
        reports[version] = result
    a, b = reports.values()
    tiny = {}
    for key, first in a["tiny"].items():
        other = b["tiny"][key]
        tiny[key] = dict(cover=[first["cover"], other["cover"]], delta=other["last"] - first["last"])
    concrete = {}
    for seed, changes in a["concrete"].items():
        concrete[seed] = {}
        for key, first in changes.items():
            other = b["concrete"][seed][key]
            pairs = zip(first["hashes"], other["hashes"], strict=True)
            concrete[seed][key] = dict(cover=[first["cover"], other["cover"]], same=[x == y for x, y in pairs])
    return dict(script=digest(script), tiny=tiny, concrete=concrete)


def pack(args, xgb):
    check(xgb.__version__ == "3.4.1", "tree serialization runtime")
    main = read(HERE / "results.json")["main"]
    workers, tasks = {}, {}
    for name in TASKS:
        source, task = args.study / name, main[name]
        inputs(source, task)
        tasks[name] = {}
        for arm in ARMS:
            folder = args.output / arm / name
            pins = read(folder / "workers.json")
            check(workers.setdefault(arm, pins) == pins, "inconsistent workers")
            tasks[name][arm] = [evaluate(source, folder, task, ref, xgb) for ref in trials(task, arm)]
        print(name, "checked", flush=True)
    verify_workers(workers, args.published)
    routes = {}
    for version, wheel in zip(VERSIONS, (args.old_xgb, args.xgb), strict=True):
        extra = ["--sklearn", args.sklearn] if version == "3.2.0" else []
        result = run(sys.executable, "-IB", HERE / "refit_replay.py", args.study, args.output, wheel, *extra)
        result["bindings"] = bindings(result.pop("tasks"))
        del result["wall_s"]
        routes[version] = result
    data = dict(workers=workers, tasks=tasks, routes=routes,
                sampling=sampling(args, workers["tree"]["libraries"]))
    try:
        validate(data, main, published=args.published)
    except ValueError:
        with (args.output / "refit-discrepancy.json").open("x") as handle:
            json.dump(data, handle, allow_nan=False)
        raise
    with (args.output / "refit.json").open("x") as handle:
        json.dump(data, handle, allow_nan=False, separators=(",", ":"))
        handle.write("\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study", type=resolve)
    cli.add_argument("output", type=resolve)
    cli.add_argument("--published", action="store_true", help="require original host worker identities")
    for key in ("old-xgb", "xgb", "sklearn"):
        cli.add_argument("--" + key, type=resolve, required=True)
    args = cli.parse_args()
    sys.path.insert(0, str(args.xgb))
    import xgboost

    pack(args, xgboost)
