"""Collect four fixed ridge classification tasks under the full-pass guard."""
import argparse
from importlib.metadata import version
import os
import platform
import shutil
import signal
import sys

from class_summary import CONTROL, HERE, PROTOCOL, STUDY, SUBJECTS, TASKS, order, validate
from atlas_paths import resolve
from cycle import THREADS, write
from cycle_guard import MIB, pressure, run
from cycle_records import fingerprint, signature
from evidence import check, read, sha
from request_clocks import request_clocks


def prepare_har(args, task):
    """Rebuild the channels from the original fit-only encoder, outside fit clocks."""
    from collect import encoded
    from compact import identity
    from splits import prepare, profiles

    folder = args.measure / "har"
    info = prepare(profiles(args.atlas)["har"], "har", args.data or args.atlas / "data", folder)
    check(info["partitions"] == task["partitions"] and info["source_sha256"] == task["source_sha256"],
          "HAR split changed")
    source = args.study / "har"
    check(sha(folder / "subjects.npy") == sha(source / "subjects.npy") == SUBJECTS, "HAR participant order")
    model = "native-42/best.safetensors"
    original, = [r for r in task["runs"] if r["engine"] == "native" and r["seed"] == 42]
    check(identity(source / model) == original["fit"]["content_sha256"], "HAR encoder")
    (folder / model).parent.mkdir()
    shutil.copyfile(source / model, folder / model)
    encoded(folder, info)
    return folder


def residuals(folder, task, model):
    """Independently check each fitted intercept and gradient using the original rows."""
    import numpy as np
    from linear import matrix

    width = task["input"]["width"]
    classes = task["classes"]
    x = matrix(folder / "fit", width).astype(np.float64)
    y = np.fromfile(folder / "fit.y", "<f4")
    counts = task["partitions"]["fit"]["counts"]
    check(len(x) == len(y) == sum(counts) and np.array_equal(y, y.astype(int))
          and np.bincount(y.astype(int), minlength=classes).tolist() == counts, "fit labels")
    normal, biases = [], []
    for k, (coefficients, bias) in zip(range(1 if classes == 2 else 0, classes), read(model), strict=True):
        w = np.asarray(coefficients)
        check(w.shape == (width,) and np.isfinite(w).all() and np.isfinite(bias), "invalid parameters")
        target = np.where(y == k, 1., -1.)
        errors = target - (x @ w + bias)
        gradient = x.T @ (errors - errors.mean()) - w
        initial = x.T @ (target - target.mean())
        normal.append(float(np.linalg.norm(gradient) / np.linalg.norm(initial)))
        biases.append(abs(float(errors.mean())))
    return normal, biases


def trial(worker, folder, task, engine, dest):
    import numpy as np
    from collect import run as invoke
    from verify import quality

    dest.mkdir()
    model = dest / "model.json"
    classes = task["classes"]
    driver = [worker] if engine == "rust" else [sys.executable, "-IB", CONTROL]
    for action in ("fit", "score", "serve"):
        command = [*driver, action, folder, model, str(task["input"]["width"]), str(classes)]
        if action != "fit" and engine == "rust":
            command.extend(["--output", dest / f"{action}.bin"])
        write(dest / f"{action}.json", invoke(*command))
        if action == "fit":
            pin = sha(model)
    fit, score, serve = (read(dest / f"{action}.json") for action in ("fit", "score", "serve"))
    values = np.fromfile(dest / "score.bin", "<f8").reshape(-1, classes)
    check(sha(model) == pin and score["rows"] == len(values) == task["partitions"]["test"]["rows"],
          "restored model or test length")
    metrics = quality(folder, task, "linear", values)
    probes = np.fromfile(dest / "serve.bin", "<f8").reshape(129, classes)
    expected = values[[0, *range(64), *range(64)]]
    np.testing.assert_allclose(probes, expected, atol=1e-10, rtol=1e-10)
    check(np.array_equal(probes.argmax(1), expected.argmax(1)), "within-model decision drift")
    if classes == 2:
        check(np.array_equal(values[:, 0], -values[:, 1]), "binary sign convention")
    normal, biases = residuals(folder, task, model)
    identity = dict(model=pin, answers=sha(dest / "score.bin"), probe=sha(dest / "serve.bin"),
                    probe_max_abs=float(np.max(np.abs(probes - expected))), metrics=metrics,
                    residuals=normal, bias_errors=biases, alpha=fit["alpha"], iterations=fit["iterations"])
    if engine == "rust":
        identity.update(workspace=fit["workspace"], relative_residuals=fit["relative_residuals"])
    costs = dict(fit_s=fit["wall_s"], solver_s=fit["solver_s"], fit_peak_bytes=fit["peak_rss_bytes"],
                 export_s=score["wall_s"], serve_s=serve["wall_s"], serving=request_clocks(serve),
                 clocks=fingerprint([serve["single"], serve["batch"]]))
    return identity, costs, values


def measure(args):
    import numpy as np
    from collect import NATIVE
    from replay import inputs
    from verify import quality

    root = args.measure
    main = read(STUDY)["main"]
    folders = {name: args.study / name for name in TASKS}
    folders["har"] = prepare_har(args, main["har"])

    def pins():
        return dict(worker=sha(args.worker), control=sha(CONTROL), encoder=sha(NATIVE),
                    protocol=sha(PROTOCOL), study=sha(STUDY))

    original = pins()
    data = dict(**original, system=[platform.system(), platform.machine()], python=platform.python_version(),
                packages={p: version(p) for p in ("numpy", "scipy", "pandas", "scikit-learn")}, tasks={})
    for i, name in enumerate(TASKS):
        task, folder = main[name], folders[name]
        inputs(folder, task)
        reference, = [r for r in task["runs"] if r["engine"] == "linear"]
        archived = args.study / name / "linear/score.bin"
        check(sha(archived) == reference["answers_sha256"], "old margin identity")
        old = np.fromfile(archived, "<f8").reshape(-1, task["classes"])
        check(quality(folder, task, "linear", old) == reference["metrics"], "old scores or labels")
        records, trials = {}, []
        for j in range(3):
            pair = root / f"{name}-{j+1}"
            pair.mkdir()
            costs, scores = {}, {}
            for engine in order(i, j):
                record, costs[engine], scores[engine] = trial(args.worker, folder, task, engine, pair / engine)
                check(records.setdefault(engine, record) == record, "nonrepeatable parameters or scores")
            trials.append(costs)
        inputs(folder, task)
        rust, ref = scores["rust"], scores["lsqr"]
        decisions = rust.argmax(1)
        data["tasks"][name] = dict(inputs=signature(task), records=records, trials=trials,
                                   max_abs=float(np.max(np.abs(rust - ref))), scale=max(1., float(np.max(np.abs(ref)))),
                                   changed=int(np.count_nonzero(decisions != ref.argmax(1))),
                                   archived_changed=int(np.count_nonzero(decisions != old.argmax(1))))
        print(name, "three pairs; maximum margin difference", data["tasks"][name]["max_abs"], flush=True)
    check(original == pins(), "workers changed")
    write(root / "pairs.json", data)


def collect(args):
    root = args.collect
    check(not any(k.startswith("Malloc") for k in os.environ), "use the standard allocator")
    root.mkdir(mode=0o700)
    check(not pressure() and shutil.disk_usage(root).free > 1536*MIB, "insufficient headroom")
    command = [sys.executable, "-B", __file__, "--measure", root, "--study", args.study,
               "--worker", args.worker, "--atlas", args.atlas, "--data", args.data or args.atlas / "data"]
    stats = run(command, root, dict(os.environ, **dict.fromkeys(THREADS, "1")),
                timeout_s=5400, rss_mib=4608, reserve_mib=1024)
    write(root / "process.json", stats)
    check(stats["exit"] == 0 and stats["stop"] is None, str(stats))
    data = dict(process=stats, **read(root / "pairs.json"))
    validate(data)
    write(root / "classification.json", data)
    print("Collected 12 paired ridge comparisons")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--measure", type=resolve)
    mode.add_argument("--collect", type=resolve)
    cli.add_argument("--study", required=True, type=resolve)
    cli.add_argument("--worker", required=True, type=resolve)
    cli.add_argument("--atlas", type=resolve, default="../BenchAtlas")
    cli.add_argument("--data", type=resolve)
    args = cli.parse_args()
    if args.measure:
        measure(args)
    else:
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
        collect(args)
