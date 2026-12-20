"""Paired test resampling. Read retained scores; never invoke a model."""
import argparse
import csv
import hashlib

import numpy as np

from collect import write
from compact_report import deployments
from evidence import BASE, HERE, check, read
from sensitivity_report import DRAWS, SLICES, direction, inputs, models, pairs, validate
from splits import PARTS, TEXT, digest, resolve

# test.groups from Bench Atlas 0b742aa, restored from the saved test-order array.
HAR = "63b8c577f4a85431c06bd87f6384608c90a9f72f05c7956dd21255dc63515c07"


def checked(path, pin):
    check(digest(path) == pin, f"{path.name} changed")
    return path


def rows(folder, task, part="test"):
    meta = task["partitions"][part]
    with checked(folder / f"{part}.csv", meta["csv_sha256"]).open(newline="") as f:
        table = list(csv.DictReader(f))
    check(len(table) == meta["rows"], "CSV length")
    return table


def mixtures(folder, task):
    fields = "cement slag ash water plasticiser coarse fine age".split()
    values = {part: [tuple(float(r[k]) for k in fields) for r in rows(folder, task, part)]
              for part in PARTS}
    groups = {k: {v[:-1] for v in table} for k, table in values.items()}
    check(all(len(g) == task["partitions"][k]["groups"] for k, g in groups.items())
          and groups["fit"].isdisjoint(groups["valid"]), "mixture definitions")
    known = set(values["fit"] + values["valid"])
    keys = [v[:-1] for v in values["test"]]
    origin = np.array(["fit" if k in groups["fit"] else "valid" if k in groups["valid"] else "new"
                       for k in keys])
    return keys, origin, np.array([v in known for v in values["test"]])


def units(folder, task):
    name = task["id"]
    n = task["partitions"]["test"]["rows"]
    if name == "har":
        people = np.load(folder / "subjects.npy", allow_pickle=False)
        check(hashlib.sha256("".join(f"{p}\n" for p in people).encode()).hexdigest() == HAR,
              "HAR participant order")
        return people
    if name in TEXT:
        hashes = task["input"]["hashes"]
        offsets, cols, vals = (checked(folder / f"test.{k}", hashes[f"test.{k}"]).read_bytes()
                               for k in ("ptr", "col", "f32"))
        ptr = np.frombuffer(offsets, "<u4").astype(np.int64) * 4
        check(len(ptr) == n + 1 and ptr[0] == 0 and ptr[-1] == len(cols) == len(vals)
              and np.all(np.diff(ptr) >= 0), "CSR layout")
        return ((cols[i:j], vals[i:j]) for i, j in zip(ptr[:-1], ptr[1:]))
    if name == "bike":
        return np.arange(n) // 168
    if name == "fraud":
        times = np.array([float(r["Time"]) for r in rows(folder, task)])
        check(np.all(np.diff(times) >= 0), "unordered transactions")
        return (times - times[0]) // 1800
    if name == "housing":
        return ((float(r["longitude"]) * 4 // 1, float(r["latitude"]) * 4 // 1)
                for r in rows(folder, task))
    if name == "movies":
        return (r["user"] for r in rows(folder, task))
    return range(n)


def scorer(metric, y, prediction):
    """Prepare per-row losses, class pairs or complete score ties once per model."""
    if metric in ("auc", "ap"):
        score = prediction[:, 1]
        order = np.argsort(-score, kind="stable")
        starts = np.r_[0, np.flatnonzero(np.diff(score[order])) + 1]
        labels = y[order].astype(np.int64)

        def ranked(weights):
            sorted_weights = weights[order]
            total = np.add.reduceat(sorted_weights, starts)
            positives = np.add.reduceat(sorted_weights * labels, starts)
            hits = np.cumsum(positives)
            if metric == "ap":
                return (positives * hits / np.maximum(1, np.cumsum(total))).sum() / hits[-1]
            negatives = total - positives
            return (negatives * (hits - positives / 2)).sum() / (hits[-1] * negatives.sum())

        return ranked
    if metric == "macro_f1":
        k = prediction.shape[1]
        cell = y.astype(np.int64) * k + prediction.argmax(axis=1)

        def macro(weights):
            cm = np.bincount(cell, weights=weights, minlength=k * k).reshape(k, k)
            return (2 * cm.diagonal() / np.maximum(1, cm.sum(0) + cm.sum(1))).mean()

        return macro
    if metric == "accuracy":
        values = prediction.argmax(axis=1) == y
    elif metric == "mae":
        values = np.abs(prediction[:, 0] - y)
    else:
        check(metric == "rmse", "unhandled metric")
        values = (prediction[:, 0] - y) ** 2
        return lambda weights: np.sqrt(np.average(values, weights=weights))
    return lambda weights: np.average(values, weights=weights)


def load_scorers(name, task, runs, args, y):
    scorers = {}
    for key, fits in runs.items():
        root = args.widths if key.endswith("32") else args.main
        if key.startswith("expanded"):
            root = args.followup
        scorers[key] = []
        for fit in fits:
            tag = fit["engine"] + (f'-{fit["seed"]}' if fit["seed"] is not None else "")
            path = checked(root / name / tag / "score.bin", fit["answers_sha256"])
            prediction = np.fromfile(path, "<f8").reshape(len(y), max(1, task["classes"]))
            check(np.isfinite(prediction).all(), "nonfinite prediction")
            metric = task["primary"]
            score = scorer(metric, y, prediction)
            check(abs(score(np.ones(len(y), dtype=int)) - fit["metrics"][metric]) <= 1e-10,
                  f"{name} {tag} score drift")
            scorers[key].append(score)
    return scorers


def sample(name, task, runs, args):
    folder = args.main / name
    y = np.fromfile(checked(folder / "test.y", task["input"]["hashes"]["test.y"]), "<f4").astype(float)
    check(len(y) == task["partitions"]["test"]["rows"] and np.isfinite(y).all(), "test labels")
    scorers = load_scorers(name, task, runs, args, y)
    result = {}
    if name in ("concrete", "mixtures"):
        keys, origin, exact = mixtures(folder, task)
        result["slices"] = {}
        for part in SLICES:
            mask = origin == part
            if mask.any():
                errors = {label: [float(score(mask)) for score in scorers[label.removesuffix("64")]]
                          for label in deployments(name)}
                n = len({k for k, take in zip(keys, mask, strict=True) if take})
                result["slices"][part] = dict(rows=int(mask.sum()), exact=int(exact[mask].sum()),
                                              units=n, rmse=errors)
    else:
        keys = units(folder, task)
    lookup = {}
    index = np.fromiter((lookup.setdefault(k, len(lookup)) for k in keys), dtype=np.int64)
    count = len(lookup)
    check(index.shape == y.shape and count > 1, "unit alignment")

    def evaluate(weights):
        return {key: sum(score(weights) for score in fns) / len(fns) for key, fns in scorers.items()}

    base = evaluate(np.ones(len(y), dtype=int))
    rng = np.random.default_rng(20261220 + BASE.index(name))
    series = {k: [] for k in scorers}
    ranked = task["primary"] in ("auc", "ap")
    for _ in range(DRAWS):
        copies = np.bincount(rng.integers(count, size=count), minlength=count)
        weights = copies[index]
        if ranked and (weights[y == 1].sum() == 0 or weights[y == 0].sum() == 0):
            continue
        for k, value in evaluate(weights).items():
            series[k].append(value)
    sign = direction(task["primary"])
    ranges = {}
    for a, b in pairs(name):
        draws = sign * (np.array(series[a]) - series[b])
        low, high = np.quantile(draws, [.025, .975], method="linear")
        ranges[f"{a}-{b}"] = [float(sign * (base[a] - base[b])), float(low), float(high)]
    result.update(units=count, excluded=DRAWS - len(series["tree"]), pairs=ranges)
    return result


def collect(args):
    study, widths = read(HERE / "results.json"), read(HERE / "compact.json")
    data = dict(inputs=inputs(), draws=DRAWS, numpy=np.__version__, tasks={})
    check(data["numpy"] == "2.3.5" and not args.output.exists(), "NumPy version or existing output")
    for name in BASE:
        runs = models(name, study, widths)
        data["tasks"][name] = sample(name, study["main"][name], runs, args)
        print(name, sum(map(len, runs.values())), "score files verified", flush=True)
    validate(data, study, widths)
    write(args.output, data)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("main", "followup", "widths", "output"):
        cli.add_argument(arg, type=resolve)
    collect(cli.parse_args())
