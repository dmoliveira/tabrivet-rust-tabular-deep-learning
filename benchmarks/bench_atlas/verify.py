"""Validate exports before comparing quality or summarizing clocks."""
import json

import numpy as np
import pandas as pd
from sklearn import metrics

from collect import CLI, NATIVE, digest, entries, read, require, run, worker, write
from splits import TEXT


def close(a, b, label):
    require(np.allclose(a, b, atol=1e-12, rtol=1e-12), label)


def ranking(y, score):
    # Accumulate complete tie blocks: precision at each distinct score and
    # half credit for tied positive/negative pairs. Check against sklearn.
    order = np.argsort(-score, kind="stable")
    ends = np.flatnonzero(np.r_[np.diff(score[order]) != 0, True])
    pos = np.cumsum(y[order], dtype=np.int64)[ends]
    neg = ends + 1 - pos
    ap = (np.diff(np.r_[0, pos]) * pos / (ends + 1)).sum() / pos[-1]
    auc = (np.diff(np.r_[0, neg]) * (pos + np.r_[0, pos[:-1]])).sum() / (2 * pos[-1] * neg[-1])
    close(ap, metrics.average_precision_score(y, score), "AP mismatch")
    close(auc, metrics.roc_auc_score(y, score), "AUC mismatch")
    return dict(ap=float(ap), auc=float(auc))


def classification(y, scores, margins=False):
    n, k = scores.shape
    y = y.astype(int)
    pred = scores.argmax(axis=1)
    conf = np.bincount(k * y + pred, minlength=k * k).reshape(k, k)
    accuracy = np.trace(conf) / n
    f1 = 2 * np.diag(conf) / np.maximum(1, conf.sum(0) + conf.sum(1))
    close(accuracy, metrics.accuracy_score(y, pred), "accuracy mismatch")
    close(f1, metrics.f1_score(y, pred, labels=np.arange(k), average=None, zero_division=0), "F1 mismatch")
    report = dict(accuracy=float(accuracy), macro_f1=float(f1.mean()), confusion=conf.tolist())
    if not margins:
        require(np.all((0 <= scores) & (scores <= 1)) and
                np.max(np.abs(scores.sum(1) - 1)) < 1e-6, "probability range or mass")
        loss = -np.log(np.maximum(1e-15, scores[np.arange(n), y])).mean()
        report["log_loss"] = float(loss)
        if k == 2:
            report["brier"] = float(np.mean((scores[:, 1] - y) ** 2))
    if k == 2 and 0 < y.sum() < n:
        report.update(ranking(y, scores[:, 1]))
    return report


def subgroups(folder, y, values, margins):
    """Unweighted error intervals. An observed group is not an independent trial."""
    groups = pd.read_csv(folder / "groups.csv")
    require(list(groups) == ["sex", "race"] and len(groups) == len(y), "Adult group alignment")
    result = {}
    for key in groups:
        for group, ix in groups.groupby(key).indices.items():
            actual, pred = y[ix], values[ix].argmax(1)
            n = len(ix)
            errors = float(np.mean(actual != pred))
            z = 1.96
            center = (errors + z * z / (2 * n)) / (1 + z * z / n)
            half = z * np.sqrt(errors * (1 - errors) / n + (z / (2 * n)) ** 2) / (1 + z * z / n)
            item = dict(rows=n, positives=int(actual.sum()), error=errors,
                        wilson95=[float(center - half), float(center + half)])
            if not margins:
                p = values[ix, 1]
                item.update(mean_probability=float(p.mean()), brier=float(np.mean((p - actual) ** 2)))
            result[f"{key}: {group}"] = item
    return result


def quality(folder, info, engine, values):
    y = np.fromfile(folder / "test.y", "<f4").astype("float64")
    name, k = info["id"], info["classes"]
    require(values.shape == (len(y), max(1, k)) and len(y) == info["partitions"]["test"]["rows"]
            and np.isfinite(values).all() and np.isfinite(y).all(), "invalid output")
    if not k:
        delta = y - values[:, 0]
        rmse = float(np.sqrt(np.mean(delta ** 2)))
        mae = float(np.mean(np.abs(delta)))
        close([rmse, mae], [metrics.root_mean_squared_error(y, values[:, 0]),
                            metrics.mean_absolute_error(y, values[:, 0])], "regression mismatch")
        result = dict(rmse=rmse, mae=mae)
        if name == "rossmann":
            positive = y > 0
            require(positive.any(), "no positive sales")
            pct = delta[positive] / y[positive]
            result.update(rmspe=float(np.sqrt(np.mean(pct ** 2))), scored=int(positive.sum()))
        return result
    require(np.array_equal(y, y.astype(int)) and
            np.bincount(y.astype(int), minlength=k).tolist() == info["partitions"]["test"]["counts"],
            "test label mapping")
    margins = engine == "linear" and name not in TEXT
    result = classification(y, values, margins)
    if name == "porto":
        result["gini"] = 2 * result["auc"] - 1
    if name in TEXT:
        subset = np.load(folder / "subset.npy")
        result["subset"] = dict(rows=int(subset.sum()), **classification(y[subset], values[subset]))
    if name == "har":
        subject = np.load(folder / "subjects.npy")
        scores = [classification(y[subject == s], values[subject == s], margins)["macro_f1"]
                  for s in np.unique(subject)]
        require(len(scores) == 9, "expected nine held-out subjects")
        result["participants"] = dict(mean=float(np.mean(scores)), low=min(scores), high=max(scores))
    if name == "ecg":
        counts = np.array(result["confusion"])
        result["class_recall"] = (counts.diagonal() / counts.sum(1)).tolist()
    if name == "adult":
        result["subgroups"] = subgroups(folder, y, values, margins)
    return result


def compare(a, b, classes):
    require(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(), "invalid comparison")
    changes = int((a.argmax(1) != b.argmax(1)).sum()) if classes else 0
    return dict(max_abs=float(np.max(np.abs(a - b))), decisions_changed=changes,
                outside_tolerance=int((~np.isclose(a, b, rtol=1e-5, atol=1e-6)).sum()))


def check_native(folder, info, entry, previous, values):
    dest, model, _ = worker(folder, entry)
    k = info["classes"]
    if info["id"] in TEXT:
        old = dest / "previous.bin"
        run(previous / "examples" / NATIVE.name, "score", folder, model,
            str(info["width"]), str(k), "--output", old)
        require(digest(old) == digest(dest / "score.bin"), "sparse revision regression")
        return dict(previous_sha256=digest(old))
    for label, cli in [("current", CLI), ("previous", previous / CLI.name)]:
        report = run(cli, "predict", model, folder / "test.csv", "--batch-size", "512",
                     "--output", dest / f"{label}.csv")
        require(report["rows"] == len(values), "CSV dimensions")
    raw = dest / "current.csv"
    require(digest(raw) == digest(dest / "previous.csv"), "CSV revision regression")
    with raw.open() as source:
        expected = ["prediction", *(f"probability_{i}" for i in range(k))]
        require(source.readline().strip().split(",") == expected, "class order")
        csv = np.loadtxt(source, delimiter=",", ndmin=2)
    if k:
        require(np.array_equal(csv[:, 0], csv[:, 1:].argmax(1)), "CSV decisions")
    comparison = compare(csv[:, 1:] if k else csv, values, k)
    require(not comparison["decisions_changed"] and not comparison["outside_tolerance"],
            f"raw vs encoded: {comparison}")
    return dict(previous_sha256=digest(raw), raw_vs_encoded=comparison)


def clock_summary(timing):
    def percentiles(key, n):
        samples = timing[key]
        require(len(samples) == n and min(samples) > 0, "incomplete times")
        return [int(v) for v in np.quantile(samples, [.5, .95, .99], method="inverted_cdf")]

    return dict(peak_rss_bytes=timing["peak_rss_bytes"], first_ns=timing["first_ns"],
                load_ns=timing["load_ns"], single_ns=percentiles("single", 512),
                batch_ns=percentiles("batch", 128))


def record(folder, info, entry, previous):
    engine, seed = entry
    dest, model, _ = worker(folder, entry)
    fit = read(dest / "fit.json")
    k = info["classes"]
    values = np.fromfile(dest / "score.bin", "<f8").reshape(-1, max(1, k))
    scores = quality(folder, info, engine, values)
    probe = np.fromfile(dest / "serve.bin", "<f8").reshape(-1, max(1, k))
    probe_check = compare(probe, values[[0, *range(64), *range(64)]], k)
    require(not probe_check["decisions_changed"], "serving decisions disagree")
    if engine != "linear":
        require(not probe_check["outside_tolerance"], f"serving tolerance: {probe_check}")
    timing = clock_summary(read(dest / "serve.json"))
    if "validation_loss" in fit:
        curve = fit.pop("validation_loss")
        require(len(curve) == fit["epochs"] and int(np.argmin(curve)) + 1 == fit["selected"],
                "bad checkpoint")
        fit["minimum"] = min(curve)
    if engine in ("native", "ramps"):
        with model.open("rb") as f:
            meta = json.loads(f.read(int.from_bytes(f.read(8), "little")))["__metadata__"]
        fit["content_sha256"] = meta["sha256"]
        if info["id"] not in TEXT:
            key = "log_loss" if k else "rmse"
            log = [json.loads(line) for line in (dest / "metrics.jsonl").read_bytes().splitlines()]
            curve = [e["validation"][key] for e in log if e["event"] == "epoch"]
            require(len(curve) == fit["epochs"] and int(np.argmin(curve)) + 1 == fit["selected"]
                    and min(curve) == fit["validation"][key], "native checkpoint")
    else:
        fit["model_sha256"] = digest(model)
    parity = {}
    if previous and engine in ("native", "ramps"):
        parity = check_native(folder, info, entry, previous, values)
    return dict(engine=engine, seed=seed, metrics=scores, fit=fit, serving=timing,
                model_bytes=model.stat().st_size, answers_sha256=digest(dest / "score.bin"),
                probe=probe_check, **parity)


def collect_predictions(folder, info, previous, *, include_ramps=True, native_only=False):
    records = []
    for entry in entries(info["id"], include_ramps=include_ramps):
        if native_only and entry[0] not in ("native", "ramps"):
            continue
        dest, _, execute = worker(folder, entry)
        for action in ("score", "serve"):
            write(dest / f"{action}.json", execute(action))
        records.append(record(folder, info, entry, previous))
    write(folder / "results.json", records)
    return records
