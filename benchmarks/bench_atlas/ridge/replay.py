"""Fit isolated native and LSQR workers; keep only paired aggregates for publication."""
import argparse
import os
from pathlib import Path
import platform
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from cycle import THREADS

os.environ.update(dict.fromkeys(THREADS, "1"))
import numpy as np
import scipy
import sklearn

from atlas_paths import resolve
from collect import run, write
from evidence import check, read, sha
from linear import matrix
from summary import STUDY, TASKS, order, validate
from verify import quality


def inputs(folder, task):
    hashes = task["input"]["hashes"]
    files = {f.name for f in folder.iterdir() if f.suffix in (".f32", ".y", ".ptr", ".col")}
    check(files == hashes.keys() and all(sha(folder / k) == v for k, v in hashes.items()),
          f"{folder.name}: expected the original encoded splits")


def normal_residual(folder, width, params, alpha):
    """Check first-order conditions from the saved parameters using NumPy/SciPy."""
    w, bias = read(params)
    w = np.asarray(w, dtype=np.float64)
    check(w.shape == (width,) and np.isfinite(w).all() and np.isfinite(bias), "invalid weights")
    x = matrix(folder / "fit", width).astype(np.float64)
    y = np.fromfile(folder / "fit.y", "<f4").astype(np.float64)
    errors = y - (x @ w + bias)
    check(abs(errors.mean()) <= 1e-10 * max(1., np.abs(y).max()), "penalized or missing intercept")
    gradient = x.T @ (errors - errors.mean()) - alpha * w
    initial = x.T @ (y - y.mean())
    return float(np.linalg.norm(gradient) / np.linalg.norm(initial))


def request_clocks(raw):
    # Tiny dot products can finish between clock ticks. Never drop such calls.
    result = {key: raw[key] for key in ("peak_rss_bytes", "load_ns", "first_ns")}
    elapsed = raw["load_ns"] + raw["first_ns"]
    for key, n in (("single", 512), ("batch", 128)):
        times = sorted(raw[key])
        check(len(times) == n and all(type(t) is int and t >= 0 for t in times), "request schedule")
        result[key + "_ns"] = [times[(q * n + 99) // 100 - 1] for q in (50, 95, 99)]
        result[key + "_zeros"] = times.count(0)
        elapsed += sum(times)
    check(elapsed <= raw["wall_s"] * 1e9, "impossible request time")
    return result


def trial(binary, folder, task, engine, dest):
    dest.mkdir()
    width = task["input"]["width"]
    model = dest / "model.json"
    for action in ("fit", "score", "serve"):
        if engine == "rust":
            command = [binary, action, folder, model, str(width), "0"]
            if action != "fit":
                command.extend(["--output", dest / f"{action}.bin"])
        else:
            command = [sys.executable, "-IB", HERE / "control.py", action, folder, model, str(width)]
        write(dest / f"{action}.json", run(*command))

    fit, test, serve = (read(dest / f"{name}.json") for name in ("fit", "score", "serve"))
    values = np.fromfile(dest / "score.bin", "<f8")
    check(test["rows"] == len(values) == task["partitions"]["test"]["rows"], "test rows")
    metrics = quality(folder, task, engine, values[:, None])
    outputs = np.fromfile(dest / "serve.bin", "<f8")
    expected = values[[0, *range(64), *range(64)]]
    np.testing.assert_allclose(outputs, expected, rtol=1e-10, atol=1e-10)
    residual = normal_residual(folder, width, model, fit["alpha"])
    identity = dict(model=sha(model), answers=sha(dest / "score.bin"), probe=sha(dest / "serve.bin"),
                    probe_max_abs=float(np.max(np.abs(outputs - expected))), residual=residual,
                    metrics=metrics, **{k: fit[k] for k in ("iterations", "alpha", "relative_residual",
                                                           "workspace") if k in fit})
    clocks = dict(fit_s=fit["wall_s"], solver_s=fit["solver_s"], fit_peak_bytes=fit["peak_rss_bytes"],
                  export_s=test["wall_s"], serve_s=serve["wall_s"], serving=request_clocks(serve))
    return identity, clocks, values


def collect(study, output, binary):
    baseline = read(STUDY)["main"]
    for name in TASKS:
        inputs(study / name, baseline[name])
    output.mkdir(mode=0o700)
    data = dict(study=sha(STUDY), protocol=sha(HERE / "protocol.md"), worker=sha(binary),
                control=sha(HERE / "control.py"), system=[platform.system(), platform.machine()],
                python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                sklearn=sklearn.__version__, tasks={})
    for i, name in enumerate(TASKS):
        task = baseline[name]
        records, trials = {}, []
        for j in range(3):
            pair = output / f"{name}-{j+1}"
            pair.mkdir()
            times, values = {}, {}
            for engine in order(i, j):
                identity, times[engine], values[engine] = trial(binary, study / name, task, engine, pair / engine)
                check(records.setdefault(engine, identity) == identity, f"{name}: nonrepeatable model or scores")
            trials.append(times)
            difference = float(np.max(np.abs(values["rust"] - values["lsqr"])))
            scale = float(max(1., np.max(np.abs(values["lsqr"]))))
            check(difference <= 1e-6 * scale, f"{name}: predictions disagree")
        inputs(study / name, task)
        data["tasks"][name] = dict(records=records, trials=trials, max_abs=difference, scale=scale)
        print(name, "three pairs, maximum absolute error", difference, flush=True)
    check(data["worker"] == sha(binary) and data["control"] == sha(HERE / "control.py"),
          "worker changed during measurement")
    validate(data)
    write(output / "results.json", data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=resolve, help="non-compact main splits")
    parser.add_argument("output", type=resolve, help="new private directory")
    parser.add_argument("binary", type=resolve, help="release atlas_ridge example")
    args = parser.parse_args()
    collect(args.study, args.output, args.binary)
