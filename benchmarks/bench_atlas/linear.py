"""Isolated scikit-learn baseline; timers include the Python prediction boundary."""
import json
from pathlib import Path
import resource
import sys
from time import perf_counter_ns

import numpy as np
import scipy.sparse as sp
import sklearn
from sklearn.linear_model import LogisticRegression, Ridge, RidgeClassifier


def matrix(base, width):
    values = np.fromfile(base.with_suffix(".f32"), dtype="<f4")
    if not base.with_suffix(".ptr").exists():
        return values.reshape(-1, width)
    columns = np.fromfile(base.with_suffix(".col"), dtype="<i4")
    offsets = np.fromfile(base.with_suffix(".ptr"), dtype="<i4")
    return sp.csr_matrix((values, columns, offsets), shape=(len(offsets) - 1, width))


def measure(request, x):
    singles = [x[i:i + 1] for i in range(64)]
    start = perf_counter_ns()
    first = request(singles[0])
    cold = perf_counter_ns() - start

    def repeated(inputs, n):
        for i in range(64):
            request(inputs[i % len(inputs)])
        times = []
        for i in range(n):
            item = inputs[i % len(inputs)]
            start = perf_counter_ns()
            result = request(item)
            times.append(perf_counter_ns() - start)
            del result
        return times

    clocks = dict(first_ns=cold, single=repeated(singles, 512), batch=repeated([x], 128))
    return np.concatenate([first, *map(request, singles), request(x)]), clocks


def main(action, directory, width, classes):
    text = directory.name in ("news", "imdb")
    cls = RidgeClassifier if classes else Ridge
    model = (LogisticRegression(max_iter=300, C=1) if text else
             cls(alpha=10 if directory.name == "movies" else 1, solver="lsqr", tol=1e-5))
    folder = directory / "linear"
    path = folder / "model.npz"
    if action == "fit":
        x = matrix(directory / "fit", width)
        y = np.fromfile(directory / "fit.y", dtype="<f4")
        model.fit(x, y)
        if classes and not np.array_equal(model.classes_, np.arange(classes)):
            raise ValueError("class mapping")
        with path.open("xb") as output:
            np.savez(output, coef=model.coef_, intercept=model.intercept_)
        return dict(model=type(model).__name__, n_iter=np.asarray(model.n_iter_).tolist(),
                    version=sklearn.__version__)
    start = perf_counter_ns()
    with np.load(path, allow_pickle=False) as params:
        model.coef_ = params["coef"]
        model.intercept_ = params["intercept"]
    model.n_features_in_ = width
    if text:
        model.classes_ = np.arange(classes)
    load = perf_counter_ns() - start

    def request(x):
        if text:
            return model.predict_proba(x)
        if not classes:
            return model.predict(x).reshape(-1, 1)
        margin = model.decision_function(x)
        return np.column_stack((-margin, margin)) if classes == 2 else margin

    if action == "serve":
        result, info = measure(request, matrix(directory / "probe", width))
        info["load_ns"] = load
    elif action in ("score", "replay"):
        result = request(matrix(directory / "test", width))
        info = dict(rows=len(result))
    else:
        raise ValueError(action)
    with (folder / (action + ".bin")).open("xb") as f:
        result.astype("<f8").tofile(f)
    return info


if __name__ == "__main__":
    operation, root, features, outputs = sys.argv[1:]
    report = main(operation, Path(root), int(features), int(outputs))
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report["peak_rss_bytes"] = peak * (1 if sys.platform == "darwin" else 1024) if peak else None
    print(json.dumps(report))
