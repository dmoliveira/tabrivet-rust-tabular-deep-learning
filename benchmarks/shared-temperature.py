"""Fit scikit-learn temperatures on the same frozen native mean probabilities.

From the repository root, after Rust replay:
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --no-project --python 3.12 \
    --with scikit-learn==1.8.0 python -B benchmarks/shared-temperature.py
"""

import argparse
import csv
import gzip
import io
import json
import math
import platform
import struct
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import sklearn
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.utils.multiclass import unique_labels
from sklearn.utils.validation import check_array

LIMIT = 8 << 20
TOL = 1e-12
CLASSES = {"spam": 2, "digits": 10}
# Validation and test pins from xtask/src/compare/paired/ensemble/design.rs.
PINS = {
    "spam": {
        "validation": "61c1d48afa43f41ec87b09bbace4c573be8b7dde59efbbe174c99e6bd57f9d8c",
        "calibration": "0cddce59731829d36e02004a3919662e578b9cbb0dfbaac3d8cabffa91fd2041",
        "test": "a444002a1e8b7e33aa1927292c6ee26f733a2fa4b89fac2ba2314302a68ee69a",
    },
    "digits": {
        "validation": "9abffb4f7141ede8ce3b15653fcd424f59025f773d9db3d20b799d56bfde709e",
        "calibration": "18776aa0befbf5f69ee63d58cd6b04e0beb86e96143a29bca2a2b53405a64df6",
        "test": "2af572f8217fab1f181e0a0fdfe25d5bed2507605513881b2585c1bd5ca4eb80",
    },
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def selected(dataset, line):
    features = line.split(b",")[:-1]
    if dataset == "spam":
        data = struct.pack("<57f", *(float(x) or 0.0 for x in features))
        start = 70
    else:
        data = bytes(map(int, features))
        start = 90
    bucket = int.from_bytes(sha256(data).digest()[:8], "big") % 100
    return start <= bucket < start + 10


def labels(dataset, split):
    source = "validation" if split == "calibration" else "test"
    path = Path("examples") / dataset / f"{source}.csv"
    data = path.read_bytes()
    require(sha256(data).hexdigest() == PINS[dataset][source], f"changed {path}")
    header, *lines = data.splitlines(keepends=True)
    if split == "calibration":
        lines = [line for line in lines if selected(dataset, line)]
        digest = sha256(header + b"".join(lines)).hexdigest()
        require(digest == PINS[dataset][split], f"{dataset}: calibration hash")
        count = 450 if dataset == "spam" else 405
    else:
        count = 855 if dataset == "spam" else 1797
    require(len(lines) == count, f"{dataset}: {split} size")
    return [int(line.rsplit(b",", 1)[1]) for line in lines]


def predictions(text, width, count):
    rows = csv.reader(io.StringIO(text), strict=True)
    header = ["prediction", *(f"probability_{i}" for i in range(width))]
    require(next(rows, None) == header, "wrong prediction columns")
    choices, matrix = [], []
    for i, row in enumerate(rows, 1):
        require(len(row) == width + 1 and i <= count, f"bad CSV row {i}")
        p = list(map(float, row[1:]))
        require(all(0 <= x <= 1 for x in p) and abs(sum(p) - 1) <= TOL,
                f"invalid probabilities at row {i}")
        choices.append(int(row[0]))
        matrix.append(p)
    require(len(matrix) == count, "missing predictions")
    return choices, matrix


class Identity(ClassifierMixin, BaseEstimator):
    """A fitted adapter: column j already contains the probability of class j."""

    def fit(self, X, y):
        self.classes_ = unique_labels(y)
        require(self.classes_.tolist() == list(range(len(X[0]))), "missing class")
        return self

    def predict_proba(self, X):
        return check_array(X, dtype="float64")

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def fit_reference(raw, y):
    model = CalibratedClassifierCV(
        estimator=FrozenEstimator(Identity().fit(raw, y)), method="temperature"
    ).fit(raw, y)
    classifier, = model.calibrated_classifiers_
    calibrator, = classifier.calibrators
    beta = float(calibrator.beta_)
    require(math.exp(-10) <= beta <= math.exp(10), "invalid sklearn beta")
    return model, beta


def check_power(p, actual, beta, row, *, reference=False):
    if reference:
        # sklearn 1.8 takes only the positive binary response, then logs p + eps.
        if len(p) == 2:
            p = [1 - p[1], p[1]]
        logits = [beta * math.log(x + 1e-12) for x in p]
        peak = max(logits)
        weights = [math.exp(x - peak) for x in logits]
    else:
        weights = [x ** beta for x in p]
    total = sum(weights)
    for j, (weight, value) in enumerate(zip(weights, actual, strict=True)):
        require(abs(weight / total - value) <= TOL and
                (reference or p[j] != 0 or value == 0),
                f"{'sklearn' if reference else 'native'} row {row}, class {j}")


def metrics(y, matrix, choices):
    loss = brier = correct = 0
    gaps = [0.0] * 10
    for target, p, choice in zip(y, matrix, choices, strict=True):
        loss -= math.log(max(p[target], 1e-15))
        if len(p) == 2:
            brier += (p[1] - target) ** 2
        else:
            brier += sum((x - (j == target)) ** 2 for j, x in enumerate(p))
        hit = choice == target
        correct += hit
        confidence = p[choice]
        gaps[min(int(10 * confidence), 9)] += confidence - hit
    n = len(y)
    return dict(log_loss=loss / n, brier_score=brier / n, accuracy=correct / n,
                ece=sum(map(abs, gaps)) / n)


def compare(case, split, y, fitted=None):
    width = CLASSES[case["dataset"]]
    params = case["temperature"]["parameters"]
    t = params["temperature"]
    choices, raw = predictions(case[split]["raw"], width, len(y))
    scaled_choices, native = predictions(case[split]["scaled"], width, len(y))
    for i, (p, q, a, b) in enumerate(zip(raw, native, choices, scaled_choices, strict=True), 1):
        require(a == p.index(max(p)) and a == b and q[b] == max(q),
                f"wrong chosen class at row {i}")
        require(t != 1 or p == q, f"nonidentity at row {i}")
        check_power(p, q, 1 / t, i)
    scores = dict(raw=metrics(y, raw, choices), native=metrics(y, native, choices))
    if split == "calibration":
        fit = case["fit"]
        require(params["rows"] == fit["rows"] == len(y), "fit size")
        require(params["calibration_sha256"] == PINS[case["dataset"]][split],
                "wrong calibration split")
        for when, arm in (("before", "raw"), ("after", "native")):
            require(abs(fit[f"log_loss_{when}"] - scores[arm]["log_loss"]) <= TOL,
                    f"wrong fit loss {when}")
        fitted = fit_reference(raw, y)

    model, beta = fitted
    reference = model.predict_proba(raw).tolist()
    for i, (p, q) in enumerate(zip(raw, reference, strict=True), 1):
        check_power(p, q, beta, i, reference=True)
    scores["sklearn"] = metrics(y, reference, [p.index(max(p)) for p in reference])
    scores["max_probability_delta"] = max(
        abs(a - b) for p, q in zip(native, reference) for a, b in zip(p, q)
    )
    return scores, fitted


def run(path):
    require(sklearn.__version__ == "1.8.0", "requires scikit-learn 1.8.0")
    with gzip.open(path, "rb") as stream:
        data = stream.read(LIMIT + 1)
    require(len(data) <= LIMIT, "JSON exceeds 8 MiB")
    study = json.loads(data)
    cases = study["cases"]
    expected = [(d, s) for d in CLASSES for s in (42, 7, 123)]
    require([(c["dataset"], c["seed"]) for c in cases] == expected, "case order")
    require(all((c["test"] is not None) is study["include_test"] for c in cases),
            "inconsistent test exports")
    calibration = {d: labels(d, "calibration") for d in CLASSES}
    results, models = [], []
    for case in cases:
        d = case["dataset"]
        params = case["temperature"]["parameters"]
        t = params["temperature"]
        require(0.25 <= t <= 4 and params["version"] == 2, "invalid native temperature")
        require(params["model_sha256"] == case["training"]["content_sha256"], "wrong model")
        scores, fitted = compare(case, "calibration", calibration[d])
        models.append(fitted)
        results.append(dict(dataset=d, seed=case["seed"], native_temperature=t,
                            sklearn_temperature=1 / fitted[1], calibration=scores))

    # Open held-out files only after all six temperatures are fixed.
    if study["include_test"]:
        test = {d: labels(d, "test") for d in CLASSES}
        for case, result, fitted in zip(cases, results, models, strict=True):
            result["test"], _ = compare(case, "test", test[case["dataset"]], fitted)
    return dict(python=platform.python_version(), sklearn=sklearn.__version__,
                scipy=version("scipy"), numpy=version("numpy"),
                lock_sha256=study["lock_sha256"], cases=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", default="benchmarks/results/shared-temperature.json.gz")
    print(json.dumps(run(parser.parse_args().path), indent=2, allow_nan=False))
