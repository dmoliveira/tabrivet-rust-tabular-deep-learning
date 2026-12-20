"""Check request-shape sensitivity of a frozen Forest Cover ridge classifier."""
import argparse
from fractions import Fraction
import hashlib
import math
import os
from pathlib import Path
import platform
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from atlas_paths import resolve
from cycle import THREADS, write
from evidence import check, read, sha

STUDY = HERE.parent / "results.json"
PROTOCOL = HERE / "margins.md"
BATCHES = (1, 2, 4, 8, 16, 32, 64)
METHODS = ("export", "single32", "batch32", "single64", "batch64")
ROWS, WIDTH, CLASSES = 116_203, 108, 7


def reference():
    task = read(STUDY)["main"]["cover"]
    row, = [r for r in task["runs"] if r["engine"] == "linear"]
    first = read(HERE / "001.json")
    prior, = [r for r in first["main"]["cover"]["runs"] if r["engine"] == "linear"]
    check((task["partitions"]["test"]["rows"], task["input"]["width"], task["classes"])
          == (ROWS, WIDTH, CLASSES) and row["fit"]["model"] == "RidgeClassifier"
          and row["fit"]["model_sha256"] == prior["model"] and row["answers_sha256"] == prior["answers"]
          and row["probe"] == prior["probe"], "different study, model or export")
    return task, row, first["manifest"]


def inputs(task, row):
    return {**{k: task["input"]["hashes"][k] for k in ("test.f32", "test.y", "probe.f32")},
            "linear/model.npz": row["fit"]["model_sha256"], "linear/score.bin": row["answers_sha256"]}


def exact(features, weights, bias):
    # All inputs are finite binary32. Every product fits exactly in binary64
    # (at most 48 significant bits), including products of subnormals.
    row = list(map(float, features))
    return [sum((Fraction.from_float(x * float(w)) for x, w in zip(row, column, strict=True)),
                Fraction.from_float(float(b))) for column, b in zip(weights, bias, strict=True)]


def counts(values, target):
    import numpy as np

    difference = np.abs(values.astype(np.float64) - target)
    return dict(changed=int(np.count_nonzero(difference)), max_abs=float(difference.max()),
                outside=int((difference > 1e-6 + 1e-5 * np.abs(target)).sum()),
                decisions=int((values.argmax(1) != target.argmax(1)).sum()))


def replay(folder):
    os.environ.update(dict.fromkeys(THREADS, "1"))
    import numpy as np
    import sklearn
    from sklearn.linear_model import RidgeClassifier
    from threadpoolctl import threadpool_info
    from margins import diagnose

    task, saved, _ = reference()
    digests = inputs(task, saved)
    for key, pin in digests.items():
        with (folder / key).open("rb") as source:
            check(hashlib.file_digest(source, "sha256").hexdigest() == pin, "input drift")
    x = np.memmap(folder / "test.f32", dtype="<f4", mode="r", shape=(ROWS, WIDTH))
    y = np.fromfile(folder / "test.y", dtype="<f4")
    probe = np.fromfile(folder / "probe.f32", dtype="<f4").reshape(64, WIDTH)
    check(np.array_equal(x[:64], probe) and y.shape == (ROWS,), "probe order or labels")
    with np.load(folder / "linear/model.npz", allow_pickle=False) as model:
        coef, bias = model["coef"], model["intercept"]
    check(coef.shape == (CLASSES, WIDTH) and bias.shape == (CLASSES,)
          and coef.dtype == bias.dtype == x.dtype, "model shape or precision")
    export = np.fromfile(folder / "linear/score.bin", "<f8").reshape(ROWS, CLASSES)
    stored = np.fromfile(folder / "linear/serve.bin", "<f8").reshape(129, CLASSES)
    earlier = diagnose(folder)
    check(earlier["reproduces_saved"], "original NumPy check failed")
    oracle = [exact(row, coef, bias) for row in probe]
    answers = {"export": export}
    shapes = {}
    for bits, dtype in ((32, np.float32), (64, np.float64)):
        clf = RidgeClassifier(solver="lsqr", tol=1e-5)
        clf.n_features_in_ = WIDTH
        clf.coef_, clf.intercept_ = coef.astype(dtype), bias.astype(dtype)
        if bits == 32:
            check(np.array_equal(clf.decision_function(x), export), "different full export")
        case = probe.astype(dtype)
        for n in BATCHES:
            inputs = np.split(case, 64 // n)
            values = np.vstack([clf.decision_function(rows) for rows in inputs])
            direct = np.vstack([rows @ clf.coef_.T + clf.intercept_ for rows in inputs])
            check(np.array_equal(values, direct), "different NumPy and sklearn results")
            errors = [abs(Fraction.from_float(float(z)) - t) for row, truth in zip(values, oracle, strict=True)
                      for z, t in zip(row, truth, strict=True)]
            shapes[f"{bits}/{n}"] = dict(**counts(values, export[:64]), exact_max_abs=float(max(errors)))
        for method, n in (("single", 1), ("batch", 64)):
            out = np.empty((ROWS, CLASSES), dtype=dtype)
            for i in range(0, ROWS, n):
                out[i:i+n] = clf.decision_function(x[i:i+n].astype(dtype, copy=False))
            answers[f"{method}{bits}"] = out
    rebuilt = np.vstack((answers["single32"][:1], answers["single32"][:64], answers["batch32"][:64]))
    check(np.array_equal(stored, rebuilt), "saved probe mismatch")
    original = counts(rebuilt, export[[0, *range(64), *range(64)]])
    summary = {}
    disagree = np.zeros(ROWS, dtype=bool)
    first = export.argmax(1)
    for key, scores in answers.items():
        decisions = scores.argmax(1)
        summary[key] = dict(**counts(scores, export), correct=int((decisions == y).sum()))
        disagree |= decisions != first
    indices = np.flatnonzero(disagree)
    agreement = dict.fromkeys(METHODS, 0)
    ties = 0
    for i in indices:
        truth = exact(x[i], coef, bias)
        best = max(truth)
        ties += int(truth.count(best) > 1)
        for key, scores in answers.items():
            agreement[key] += int(scores[i].argmax() == truth.index(best))
    libraries = sorted({t["internal_api"] for t in threadpool_info() if t["user_api"] == "blas"})
    return dict(study=sha(STUDY), protocol=sha(PROTOCOL), files=digests, original=original,
                python=platform.python_version(), numpy=np.__version__, sklearn=sklearn.__version__,
                system=[platform.system(), platform.machine()], blas=libraries,
                shapes=shapes, summary=summary, disagreements=len(indices), ties=ties, agreement=agreement,
                pairs={str(b): counts(answers[f"single{b}"], answers[f"batch{b}"].astype(np.float64))
                       for b in (32, 64)})


def validate(data):
    task, saved, stamp = reference()
    check(data["study"] == sha(STUDY) and data["protocol"] == sha(PROTOCOL)
          and data["files"] == inputs(task, saved) and data["sklearn"] == stamp["packages"]["scikit-learn"]
          and data["numpy"] == stamp["packages"]["numpy"] and data["python"] == stamp["python"]
          and data["system"] == stamp["system"], "input or runtime identity")
    check(set(data["summary"]) == set(data["agreement"]) == set(METHODS)
          and set(data["shapes"]) == {f"{b}/{n}" for b in (32, 64) for n in BATCHES}
          and set(data["pairs"]) == {"32", "64"}, "shape or precision coverage")

    def verify(row, n):
        check(all(type(row[k]) is int for k in ("changed", "outside", "decisions"))
              and 0 <= row["outside"] <= row["changed"] <= n * CLASSES
              and 0 <= row["decisions"] <= min(n, row["changed"])
              and 0 <= row["max_abs"] < math.inf and (row["max_abs"] == 0) == (row["changed"] == 0)
              and (not row["outside"] or row["max_abs"] > 1e-6), "invalid counts or error")

    original = data["original"]
    verify(original, 129)
    check(saved["probe"] == dict(max_abs=original["max_abs"], decisions_changed=original["decisions"],
                                 outside_tolerance=original["outside"]), "different archived comparison")
    for r in data["shapes"].values():
        verify(r, 64)
        check(0 <= r["exact_max_abs"] < math.inf, "invalid exact comparison")
    a, b = [data["shapes"][k] for k in ("32/1", "32/64")]
    # The cold call duplicates the first single. A mismatch there must also
    # appear among the 64 singles, even though the archive counts it twice.
    check(max(a["max_abs"], b["max_abs"]) == original["max_abs"]
          and all(0 <= original[k] - a[k] - b[k] <= min(limit, a[k]) for k, limit in
                  (("changed", CLASSES), ("outside", CLASSES), ("decisions", 1))), "cold and warm probes")
    changes = data["disagreements"]
    check(type(changes) is int and type(data["ties"]) is int
          and 0 <= data["ties"] <= changes <= ROWS, "disagreement count")
    ref = data["summary"]["export"]
    check(ref["changed"] == 0 and ref["correct"] / ROWS == saved["metrics"]["accuracy"], "export accuracy")
    for key, row in data["summary"].items():
        verify(row, ROWS)
        check(type(row["correct"]) is int and type(data["agreement"][key]) is int
              and 0 <= row["correct"] <= ROWS and abs(row["correct"] - ref["correct"]) <= row["decisions"]
              <= changes and 0 <= data["agreement"][key] <= changes
              and abs(data["agreement"][key] - data["agreement"]["export"]) <= row["decisions"],
              "class decisions or correct count")
    check(changes <= sum(r["decisions"] for r in data["summary"].values()), "disagreement union")
    for bits, row in data["pairs"].items():
        verify(row, ROWS)
        a, b = [data["summary"][k + bits] for k in ("single", "batch")]
        for n, total in ((1, a), (64, b)):
            probe = data["shapes"][f"{bits}/{n}"]
            check(all(probe[k] <= total[k] for k in ("changed", "outside", "decisions", "max_abs")),
                  "probe exceeds full test discrepancy")
        if not b["changed"]:
            check(all(row[k] == a[k] for k in row), "identical batch and export have different comparisons")
        check(abs(a["decisions"] - b["decisions"]) <= row["decisions"] <= min(changes, a["decisions"] + b["decisions"])
              and abs(a["correct"] - b["correct"]) <= row["decisions"]
              and abs(a["changed"] - b["changed"]) <= row["changed"] <= a["changed"] + b["changed"],
              "inconsistent shape comparison")


def report(data):
    validate(data)
    pair = data["pairs"]
    yield "# Forest Cover · does batch size change the predicted class?"
    yield ""
    yield (f'One-row and 64-row requests disagreed on **{pair["32"]["decisions"]:,} of {ROWS:,} rows** '
           f'with float32 and **{pair["64"]["decisions"]:,}** after widening to float64. '
           "The model, inputs and row order were fixed. No retraining or latency comparison.")
    yield ""
    yield ("The original full export and all 129 saved probe outputs reproduced exactly. "
           "The tables compare each path against that float32 export. Outside means the "
           "absolute difference exceeded `1e-6 + 1e-5 × abs(reference)`. Scores are ridge "
           "margins, not probabilities. Argmax picks the first class in a tie.")
    yield ""
    yield "| Path | Changed margins | Outside | Max abs Δ | Changed classes | Correct | Accuracy |"
    yield "|---|---:|---:|---:|---:|---:|---:|"
    for key in METHODS:
        row = data["summary"][key]
        yield (f'| {key} | {row["changed"]:,} | {row["outside"]:,} | {row["max_abs"]:.6g} '
               f'| {row["decisions"]:,} | {row["correct"]:,} | {row["correct"]/ROWS:.7f} |')
    yield ""
    yield (f'Each path scored {ROWS * CLASSES:,} margins. Batch paths kept the final {ROWS%64} rows. '
           f'Comparing singles directly with batches, {pair["32"]["outside"]:,} float32 and '
           f'{pair["64"]["outside"]:,} float64 margins were outside tolerance. The maximum differences '
           f'were {pair["32"]["max_abs"]:.6g} and {pair["64"]["max_abs"]:.6g}, respectively.')
    if data["disagreements"]:
        matches = ", ".join(f'{k} {data["agreement"][k]}' for k in METHODS)
        yield (f'Exact rescoring of the {data["disagreements"]:,} rows where any class differed found '
               f'{data["ties"]} ties for first place. Decisions matching exact arithmetic: {matches}.')
    yield ""
    yield "## First 64 rows · seven classes each"
    yield ""
    yield ("NumPy alone reproduced scikit-learn for every shape below. The last column compares "
           "the result with the exact sum of the saved intercept and 108 products, accumulated as fractions.")
    yield ""
    yield "| Precision | Rows per call | Changed margins | Outside | Max abs Δ vs export | Max abs error vs exact |"
    yield "|---|---:|---:|---:|---:|---:|"
    for bits in (32, 64):
        for n in BATCHES:
            r = data["shapes"][f"{bits}/{n}"]
            yield (f'| float{bits} | {n} | {r["changed"]} | {r["outside"]} | {r["max_abs"]:.6g} '
                   f'| {r["exact_max_abs"]:.6g} |')
    yield ""
    yield (f'Python {data["python"]}, scikit-learn {data["sklearn"]}, NumPy {data["numpy"]}, '
           f'{" ".join(data["system"])}. These results describe one host and one saved classifier. '
           "A successful 64-row decision check alone cannot establish full-test agreement.")
    yield ""
    yield "[Protocol](margins.md) · [Measurements](margins.json) · [Reproduction](README.md)"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cover", type=resolve, help="retained noncompact original cover split")
    cli.add_argument("--output", type=resolve, help="new aggregate JSON, used with --cover")
    cli.add_argument("--input", type=resolve)
    args = cli.parse_args()
    if bool(args.cover) != bool(args.output) or (args.input and args.cover):
        cli.error("use --cover with --output, or --input alone")
    result = replay(args.cover) if args.cover else read(args.input or HERE / "margins.json")
    text = "\n".join(report(result)) + "\n"
    if args.output:
        write(args.output, result)
    if args.cover or args.input:
        print(text, end="")
    else:
        check(text == (HERE / "margins-scores.md").read_text(encoding="utf-8"), "margin report drift")
        print("Verified Forest Cover shape and precision checks across 116,203 rows")
