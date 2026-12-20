"""Validate the ridge replay and regenerate quality, cost and parity tables offline."""
import argparse
import math
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from evidence import check, read, sha, valid_sha
from ieee_report import minimum_elapsed_ns
from report import METRICS, NAMES, observations

STUDY = HERE.parent / "results.json"
TASKS = ("movies", "bike", "housing", "concrete", "mixtures", "energy_heat", "energy_cool", "ames")
ENGINES = ("rust", "lsqr")


def order(task, pair):
    return ENGINES if (task + pair) % 2 == 0 else ENGINES[::-1]


def clocks(s):
    check(all(type(s[k]) is int and s[k] > 0 for k in ("peak_rss_bytes", "first_ns", "load_ns")),
          "serving cost")
    for key, n in (("single", 512), ("batch", 128)):
        zeros = s[key + "_zeros"]
        p50, p95, p99 = s[key + "_ns"]
        check(all(type(t) is int for t in (zeros, p50, p95, p99))
              and 0 <= zeros < (95 * n + 99) // 100 and (p50 == 0) == (zeros >= n // 2)
              and 0 <= p50 <= p95 <= p99 and p95 > 0, "request quantiles or unresolved samples")


def validate(data):
    check(data["protocol"] == sha(HERE / "protocol.md") and data["study"] == sha(STUDY)
          and valid_sha(data["worker"]) and data["control"] == sha(HERE / "control.py")
          and data["sklearn"] == "1.8.0", "workers, protocol or reference drift")
    main = read(STUDY)["main"]
    check(tuple(data["tasks"]) == TASKS, "expected all eight regression splits in order")
    for i, (name, task) in enumerate(data["tasks"].items()):
        base = main[name]
        rows = task["records"]
        check(set(rows) == set(ENGINES) and len(task["trials"]) == 3, "paired schedule")
        check(1 <= task["scale"] < math.inf and 0 <= task["max_abs"] <= task["scale"] * 1e-6, name)
        for engine, row in rows.items():
            check(all(valid_sha(row[k]) for k in ("model", "probe", "answers")), "model or output identity")
            check(row["alpha"] == (10 if name == "movies" else 1) and 0 < row["iterations"] <= 4096
                  and 0 <= row["probe_max_abs"] <= 1e-10 * (1 + task["scale"] + task["max_abs"])
                  and 0 <= row["residual"] <= (1.05e-10 if engine == "rust" else 1e-8), "fit or probe")
            m = row["metrics"]
            check(0 <= m["mae"] <= m["rmse"] < math.inf, "invalid test scores")
        native = rows["rust"]
        check(0 <= native["relative_residual"] <= 1e-10
              and abs(native["relative_residual"] - native["residual"]) < 5e-12
              and native["workspace"] == 40 * base["input"]["width"], "solver diagnostics")
        for metric in ("mae", "rmse"):
            ref = rows["lsqr"]["metrics"][metric]
            delta = abs(native["metrics"][metric] - ref)
            check(delta <= 1e-6 * max(1, ref) and delta <= task["max_abs"] + 1e-12 * max(1, ref), metric)
        for j, pair in enumerate(task["trials"]):
            check(tuple(pair) == order(i, j), "pair order")
            for run in pair.values():
                check(0 < run["solver_s"] <= run["fit_s"] < math.inf and 0 < run["export_s"] < math.inf
                      and 0 < run["serve_s"] < math.inf and run["fit_peak_bytes"] > 0, "process cost")
                s = run["serving"]
                clocks(s)
                minimum = (s["load_ns"] + s["first_ns"] + minimum_elapsed_ns(512, s["single_ns"])
                           + minimum_elapsed_ns(128, s["batch_ns"]))
                check(minimum <= 1e9 * run["serve_s"], "impossible request times")
    return main


def paired(task, measure):
    values = [[measure(p[k]) for p in task["trials"]] for k in ENGINES]
    a, b = map(median, values)
    wins = sum(x < y for x, y in zip(*values, strict=True))
    return values, wins, wins >= 2 and a < b


def costs(task, measure, scale=1., decimals=3):
    values, wins, _ = paired(task, measure)
    def fmt(v):
        return f"{v * scale:,.{decimals}f}"
    bounds = [f"{fmt(median(v))} ({fmt(min(v))}–{fmt(max(v))})" for v in values]
    return " / ".join(bounds) + f" · {wins}/3"


def render(data):
    main = validate(data)
    tasks = data["tasks"]
    baseline = {k: {o["engine"]: o["center"][0] for o in observations(main[k])} for k in tasks}

    def error(k, engine):
        return tasks[k]["records"][engine]["metrics"][main[k]["primary"]]

    energy = ("energy_heat", "energy_cool")
    better = sum(error(k, "rust") < min(baseline[k][e] for e in ("native", "tree")) for k in energy)
    losses = sum(error(k, "rust") > baseline[k]["native"] for k in tasks if k not in energy)
    count = sum(main[k]["partitions"]["test"]["rows"] for k in tasks)
    yield "# Native ridge · eight regression splits"
    yield ""
    yield (f"Rust ridge beat both the scalar network and XGBoost on **{better}/2 Energy targets**. "
           f"The scalar network had lower error on {losses}/6 remaining splits. "
           "Both Energy targets share the same three held-out building geometries. "
           "All tests were already known.")
    yield ""
    yield (f"All **{count:,} test predictions** across eight splits agreed with the float64 LSQR control "
           "within the [preset tolerances](protocol.md). Three repeats per engine gave identical "
           "model and prediction hashes within each engine. These repeats measure costs, not uncertainty "
           "over new samples.")
    yield ""
    yield "## Prediction error"
    yield ""
    yield ("Lower is better. The first three columns of scores come from the [original study](../scores.md). "
           "Network and XGBoost 3.4.1 scores are three-seed means. The old ridge control used "
           "float32 LSQR with a looser stopping rule. The last two columns are fresh deterministic fits.")
    yield ""
    yield "| Split | Fit / test | Error | Scalar net | Trees | Old ridge | LSQR f64 | Rust ridge |"
    yield "|---|---:|---|---:|---:|---:|---:|---:|"
    for name, task in tasks.items():
        t = main[name]
        n = " / ".join(f'{t["partitions"][p]["rows"]:,}' for p in ("fit", "test"))
        scores = [baseline[name][k] for k in ("native", "tree", "linear")]
        scores.extend(error(name, k) for k in ("lsqr", "rust"))
        yield (f'| {NAMES[name]} | {n} | {METRICS[t["primary"]]} | '
               + " | ".join(f"{v:,.6f}" for v in scores) + " |")
    yield ""
    yield ("MovieLens uses two-hot CSR and α=10. The seven dense tasks use α=1. "
           "Both solvers fit the original scalar channels with a free intercept. "
           "Bike scores hourly rentals, Housing dollars, Concrete MPa and Ames log prices.")
    yield ""
    yield "## Cost per process"
    yield ""
    exceptions = [NAMES[k] for k, task in tasks.items() if not paired(task, lambda t: t["solver_s"])[2]]
    wins = sum(paired(t, lambda r: r["fit_s"])[2] for t in tasks.values())
    yield (f"Rust took less time from process start through model export on {wins}/8 splits. "
           f"Timing only the solver, Rust met the reduction rule on {len(tasks) - len(exceptions)}/8."
           + (" Exceptions: " + ", ".join(exceptions) + "." if exceptions else ""))
    yield ""
    yield (f'{" ".join(data["system"])}, one thread, Python {data["python"]}, '
           f'NumPy {data["numpy"]}, SciPy {data["scipy"]}, scikit-learn {data["sklearn"]}. '
           "Cells show **Rust / LSQR** medians (min–max) and the number of pairs where Rust was lower. "
           "Count a reduction only with a lower median and at least two wins.")
    yield ""
    yield ("Fit wall includes imports, loading the encoded data and writing the model. Solver time "
           "covers just the fit call, including its internal allocations. RSS is process high-water memory. "
           "Solver workspace counts Rust’s five numeric buffers only.")
    yield ""
    yield "| Split | Solver ms | Fit wall ms | Fit peak MiB |"
    yield "|---|---:|---:|---:|"
    for name, task in tasks.items():
        yield (f'| {NAMES[name]} | {costs(task, lambda r: r["solver_s"], 1000)} '
               f'| {costs(task, lambda r: r["fit_s"], 1000)} '
               f'| {costs(task, lambda r: r["fit_peak_bytes"], 2**-20, 2)} |')
    yield ""
    yield ("Warm p95 is per request, including the Python call for LSQR. Each process timed "
           "512 rotating single rows and 128 batches of 64 after 64 warm-ups per size. "
           "No parsing or file I/O in the request clock.")
    yield ""
    yield "| Split | One row µs | 64 rows µs | Serving peak MiB |"
    yield "|---|---:|---:|---:|"
    for name, task in tasks.items():
        yield (f'| {NAMES[name]} | {costs(task, lambda r: r["serving"]["single_ns"][1], .001)} '
               f'| {costs(task, lambda r: r["serving"]["batch_ns"][1], .001)} '
               f'| {costs(task, lambda r: r["serving"]["peak_rss_bytes"], 2**-20, 2)} |')
    yield ""
    for engine, label in zip(ENGINES, ("Rust", "LSQR"), strict=True):
        runs = [p[engine]["serving"] for task in tasks.values() for p in task["trials"]]
        singles = sum(s["single_zeros"] for s in runs)
        batches = sum(s["batch_zeros"] for s in runs)
        yield (f'* {label}: {singles:,}/{512 * len(runs):,} singles and '
               f'{batches:,}/{128 * len(runs):,} batches measured zero nanoseconds.')
    yield ""
    yield ("The timer could not resolve these calls. All samples count toward the percentiles. "
           "A p95 close to one clock tick cannot resolve smaller differences.")
    yield ""
    yield "## Numerical agreement"
    yield ""
    yield ("The residual is the relative normal-equation residual, recomputed with NumPy/SciPy "
           "from the saved model. Maximum absolute differences are in the original target units.")
    yield ""
    yield "| Split | Columns | Workspace B | Steps Rust / LSQR | Residual Rust / LSQR | Max test difference |"
    yield "|---|---:|---:|---:|---:|---:|"
    for name, task in tasks.items():
        a, b = [task["records"][k] for k in ENGINES]
        yield (f'| {NAMES[name]} | {main[name]["input"]["width"]:,} | {a["workspace"]:,} '
               f'| {a["iterations"]} / {b["iterations"]} | {a["residual"]:.3g} / {b["residual"]:.3g} '
               f'| {task["max_abs"]:.6g} |')
    yield ""
    yield "[Replay instructions](README.md) · [Aggregate measurements](results.json)"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, help="render a private replay")
    args = cli.parse_args()
    text = "\n".join(render(read(args.input or HERE / "results.json"))) + "\n"
    if args.input:
        print(text, end="")
    else:
        check(text == (HERE / "scores.md").read_text(encoding="utf-8"), "ridge summary drift")
        print("Verified 24 pairs (48 fits) and 30,720 timed requests across eight splits")
