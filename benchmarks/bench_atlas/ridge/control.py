"""Float64 LSQR control for the native ridge study, using the Atlas probes."""
import json
from pathlib import Path
import resource
import sys
from time import perf_counter, perf_counter_ns

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from linear import Ridge, matrix, measure, sklearn


def main(action, directory, path, width):
    if sklearn.__version__ != "1.8.0":
        raise RuntimeError("expected scikit-learn 1.8.0")
    alpha = 10 if directory.name == "movies" else 1
    model = Ridge(alpha=alpha, solver="lsqr", tol=1e-12, max_iter=4096)
    if action == "fit":
        x = matrix(directory / "fit", width).astype(np.float64)
        y = np.fromfile(directory / "fit.y", "<f4").astype(np.float64)
        start = perf_counter()
        model.fit(x, y)
        elapsed = perf_counter() - start
        with path.open("x") as out:
            json.dump([model.coef_.tolist(), model.intercept_], out, allow_nan=False, separators=(",", ":"))
        return dict(alpha=alpha, solver_s=elapsed, iterations=int(model.n_iter_[0]))

    start = perf_counter_ns()
    coefficients, model.intercept_ = json.loads(path.read_bytes())
    model.coef_ = np.array(coefficients)
    model.n_features_in_ = width
    load = perf_counter_ns() - start
    if action == "serve":
        values, stats = measure(model.predict, matrix(directory / "probe", width).astype(np.float64))
        stats["load_ns"] = load
    elif action == "score":
        values = model.predict(matrix(directory / "test", width).astype(np.float64))
        stats = dict(rows=len(values))
    else:
        raise ValueError(action)
    with (path.parent / (action + ".bin")).open("xb") as out:
        values.astype("<f8").tofile(out)
    return stats


if __name__ == "__main__":
    action, folder, model, channels = sys.argv[1:]
    result = main(action, Path(folder), Path(model), int(channels))
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result["peak_rss_bytes"] = rss if sys.platform == "darwin" else rss * 1024
    print(json.dumps(result, allow_nan=False))
