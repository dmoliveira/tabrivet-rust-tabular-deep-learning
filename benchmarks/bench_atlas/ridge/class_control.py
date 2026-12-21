"""Float64 RidgeClassifier LSQR worker. Serve the fitted margins, never probabilities."""
import json
from pathlib import Path
import resource
import sys
from time import perf_counter, perf_counter_ns

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evidence import check, read
from linear import RidgeClassifier, matrix, measure, sklearn


def main(action, folder, path, width, classes):
    check(sklearn.__version__ == "1.8.0", "reference version")
    model = RidgeClassifier(alpha=1., solver="lsqr", tol=1e-12, max_iter=4096)
    if action == "fit":
        x = matrix(folder / "fit", width).astype(np.float64)
        y = np.fromfile(folder / "fit.y", "<f4")
        start = perf_counter()
        model.fit(x, y)
        elapsed = perf_counter() - start
        check(np.array_equal(model.classes_, np.arange(classes)), "class mapping")
        weights = np.atleast_2d(model.coef_).tolist()
        biases = np.atleast_1d(model.intercept_).tolist()
        with path.open("x", encoding="utf-8") as out:
            json.dump(list(zip(weights, biases, strict=True)), out, allow_nan=False, separators=(",", ":"))
        return dict(alpha=model.alpha, solver_s=elapsed, iterations=np.atleast_1d(model.n_iter_).tolist())

    start = perf_counter_ns()
    weights, biases = zip(*read(path), strict=True)
    model.coef_ = np.array(weights)
    model.intercept_ = np.array(biases)
    model.n_features_in_ = width
    load = perf_counter_ns() - start

    def predict(x):
        result = model.decision_function(x)
        return np.column_stack((-result, result)) if classes == 2 else result

    if action == "serve":
        margins, stats = measure(predict, matrix(folder / "probe", width).astype(np.float64))
        stats["load_ns"] = load
    elif action == "score":
        margins = predict(matrix(folder / "test", width).astype(np.float64))
        stats = dict(rows=len(margins))
    else:
        raise ValueError(action)
    with (path.parent / f"{action}.bin").open("xb") as out:
        margins.astype("<f8").tofile(out)
    return stats


if __name__ == "__main__":
    action, folder, path, width, classes = sys.argv[1:]
    stats = main(action, Path(folder), Path(path), int(width), int(classes))
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    stats["peak_rss_bytes"] = peak if sys.platform == "darwin" else peak * 1024
    print(json.dumps(stats, allow_nan=False))
