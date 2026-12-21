"""Check the ridge classification comparison and rebuild its report offline."""
import argparse
import math
from pathlib import Path
from statistics import mean

from summary import ENGINES, HERE, METRICS, NAMES, STUDY, costs, order, paired
from cycle_guard import MIB
from cycle_records import positive, signature
from evidence import check, read, sha, valid_sha
from request_clocks import clocks

PROTOCOL = HERE / "classification.md"
CONTROL = HERE / "class_control.py"
TASKS = ("cancer", "har", "bank", "ecg")
SUBJECTS = "533a077ec7167a3aa8f43f086897fc6a7bfd3c61d3fa8a6894f50c95562b3da3"
PUBLISHED = "831a4ef2d83a3e108e951817e39e8041f6fc922f36b7ab21e72e6760241e7dfd"


def nonnegative(value):
    return type(value) in (float, int) and 0 <= value < math.inf


def validate_metrics(metrics, task):
    classes = task["classes"]
    fields = {"accuracy", "macro_f1", "confusion"}
    if classes == 2:
        fields.update(("auc", "ap"))
    if task["id"] == "har":
        fields.add("participants")
    if task["id"] == "ecg":
        fields.add("class_recall")
    check(metrics.keys() == fields, "metric schedule")
    conf = metrics["confusion"]
    expected = task["partitions"]["test"]["counts"]
    check(len(conf) == classes and all(len(row) == classes for row in conf)
          and all(type(v) is int and v >= 0 for row in conf for v in row)
          and list(map(sum, conf)) == expected, "class counts")
    diagonal = [row[i] for i, row in enumerate(conf)]
    f1 = [2 * v / (n + sum(col)) for v, n, col in zip(diagonal, expected, zip(*conf), strict=True)]
    check(all(nonnegative(metrics[k]) and metrics[k] <= 1 for k in ("accuracy", "macro_f1"))
          and metrics["accuracy"] == sum(diagonal) / sum(expected)
          and abs(metrics["macro_f1"] - mean(f1)) < 1e-12, "classification scores")
    if classes == 2:
        check(all(nonnegative(metrics[k]) and metrics[k] <= 1 for k in ("ap", "auc")), "ranking scores")
    if "class_recall" in metrics:
        check(all(map(nonnegative, metrics["class_recall"]))
              and metrics["class_recall"] == [v/n for v, n in zip(diagonal, expected, strict=True)], "ECG recall")
    if "participants" in metrics:
        p = metrics["participants"]
        check(p.keys() == {"mean", "low", "high"} and all(map(nonnegative, p.values()))
              and p["low"] <= p["mean"] <= p["high"] <= 1
              and 8*p["low"] + p["high"] - 1e-12 <= 9*p["mean"] <= p["low"] + 8*p["high"] + 1e-12,
              "HAR participant scores")


def validate_record(row, engine, task, bound):
    fields = {"model", "answers", "probe", "probe_max_abs", "metrics", "residuals", "bias_errors",
              "iterations", "alpha"}
    if engine == "rust":
        fields.update(("workspace", "relative_residuals"))
    check(row.keys() == fields and positive(row["alpha"]) and row["alpha"] == 1
          and all(valid_sha(row[k]) for k in ("model", "answers", "probe"))
          and nonnegative(row["probe_max_abs"]) and row["probe_max_abs"] <= 1e-10 * (1 + bound),
          "model, objective or probe")
    n = 1 if task["classes"] == 2 else task["classes"]
    check(len(row["iterations"]) == n and all(type(v) is int and 0 < v < 4096 for v in row["iterations"])
          and all(len(row[k]) == n and all(map(nonnegative, row[k])) for k in ("bias_errors", "residuals")),
          "classifier count or convergence")
    if engine == "rust":
        check(type(row["workspace"]) is int and row["workspace"] == (4 + n)*8*task["input"]["width"] + 48*n <= MIB,
              "numeric workspace on 64-bit host")
        check(len(row["relative_residuals"]) == n and all(
            nonnegative(r) and r <= 1e-10 and abs(r - v) < 5e-12
            for r, v in zip(row["relative_residuals"], row["residuals"], strict=True)), "native convergence")
    validate_metrics(row["metrics"], task)


def validate_cost(row, seen):
    check(row.keys() == {"fit_s", "solver_s", "fit_peak_bytes", "export_s", "serve_s", "serving", "clocks"}
          and all(positive(row[k]) for k in ("fit_s", "solver_s", "export_s", "serve_s"))
          and row["solver_s"] <= row["fit_s"] and type(row["fit_peak_bytes"]) is int and row["fit_peak_bytes"] > 0
          and valid_sha(row["clocks"]) and row["clocks"] not in seen, "cost or repeated process")
    seen.add(row["clocks"])
    s = row["serving"]
    check(s.keys() == {"first_ns", "load_ns", "peak_rss_bytes", "single_ns", "batch_ns",
                       "single_zeros", "batch_zeros"}, "serving fields")
    check(clocks(s) <= row["serve_s"] * 1e9, "serving wall")
    return row["fit_s"] + row["export_s"] + row["serve_s"]


def validate(data):
    meta = read(HERE.parent / "cycles/002.json")["manifest"]
    check(data.keys() == {"worker", "encoder", "control", "protocol", "study", "system", "python", "packages",
                          "tasks", "process"}
          and data["protocol"] == sha(PROTOCOL) and data["study"] == sha(STUDY) and data["control"] == sha(CONTROL)
          and valid_sha(data["worker"]) and valid_sha(data["encoder"]) and data["worker"] != data["encoder"]
          and tuple(data["tasks"]) == TASKS and data["system"] == meta["system"] and data["python"] == meta["python"]
          and data["packages"] == {p: meta["packages"][p] for p in ("numpy", "scipy", "pandas", "scikit-learn")},
          "schedule, environment or pins")
    main = read(STUDY)["main"]
    seen, elapsed = set(), 0.
    for i, (key, task) in enumerate(data["tasks"].items()):
        source = main[key]
        check(task.keys() == {"inputs", "records", "trials", "max_abs", "scale", "changed", "archived_changed"}
              and task["inputs"] == signature(source) and len(task["trials"]) == 3
              and task["records"].keys() == set(ENGINES)
              and positive(task["scale"]) and task["scale"] >= 1 and nonnegative(task["max_abs"]),
              "input or comparison")
        for engine, row in task["records"].items():
            validate_record(row, engine, source, task["scale"] + task["max_abs"])
        a = task["records"]["rust"]["metrics"]["confusion"]
        old, = [r for r in source["runs"] if r["engine"] == "linear"]
        for field, other in (("changed", task["records"]["lsqr"]), ("archived_changed", old)):
            b = other["metrics"]["confusion"]
            # In each true class, the two predictions must coincide wherever
            # their counts for a label cannot fit on disjoint sets of rows.
            lower = upper = 0
            for x, y in zip(a, b, strict=True):
                n = sum(x)
                lower += sum(max(0, v-w) for v, w in zip(x, y, strict=True))
                upper += n - sum(max(0, v+w-n) for v, w in zip(x, y, strict=True))
            check(type(task[field]) is int and lower <= task[field] <= upper, "decision changes")
        for j, pair in enumerate(task["trials"]):
            check(tuple(pair) == order(i, j), "process order")
            elapsed += sum(validate_cost(row, seen) for row in pair.values())
    proc = data["process"]
    check(proc.keys() == {"exit", "stop", "wall_s", "samples", "sampled_group_bytes", "minimum_free_bytes"}
          and all(type(proc[k]) is int for k in ("exit", "samples", "sampled_group_bytes", "minimum_free_bytes"))
          and proc["exit"] == 0 and proc["stop"] is None and positive(proc["wall_s"]) and elapsed <= proc["wall_s"] <= 5402
          and proc["samples"] > 0 and 0 < proc["sampled_group_bytes"] < 4608*MIB
          and proc["minimum_free_bytes"] >= 1024*MIB, "process guard")
    return main


def parity(task, metric):
    a, b = (task["records"][k] for k in ENGINES)
    return (task["changed"] == 0 and task["max_abs"] <= 1e-6 * task["scale"]
            and abs(a["metrics"][metric] - b["metrics"][metric]) <= 1e-6
            and max(a["residuals"]) <= 1.05e-10 and max(b["residuals"]) <= 1e-8
            and max(a["bias_errors"] + b["bias_errors"]) <= 1e-10)


def render(data):
    main = validate(data)
    tasks = data["tasks"]
    primary = {k: main[k]["primary"] for k in TASKS}
    passed = {k: parity(t, primary[k]) for k, t in tasks.items()}
    scores = {}
    for key, task in tasks.items():
        metric = primary[key]
        scores[key] = [mean(r["metrics"][metric] for r in main[key]["runs"] if r["engine"] == e)
                       for e in ("native", "tree", "linear")]
        scores[key].extend(task["records"][e]["metrics"][metric] for e in ("lsqr", "rust"))
    met = all(passed.values()) and all(scores[k][-1] > max(scores[k][:2]) for k in ("cancer", "har"))
    yield "# Native ridge · four classification splits"
    yield ""
    yield ("**Rust ridge beat the scalar network and XGBoost on Cancer and HAR.**" if met else
           "**The four-split parity and quality rule was not met.**")
    yield (f'The two float64 solvers met the [agreement rule](classification.md) on {sum(passed.values())}/4 '
           "tasks. The comparison covers 16,604 test rows and 58,496 class margins. "
           "These holdouts were already known. Repeats measure costs, not generalization.")
    yield ""
    yield "| Task | Metric | Scalar net | XGBoost | Old ridge | LSQR f64 | Rust ridge | Rust accuracy |"
    yield "|---|---|---:|---:|---:|---:|---:|---:|"
    for key, task in tasks.items():
        cells = " | ".join(f"{v:.6f}" for v in scores[key])
        yield (f'| {NAMES[key]} | {METRICS[primary[key]]} | {cells} | '
               f'{task["records"]["rust"]["metrics"]["accuracy"]:.6f} |')
    yield ""
    yield ("The first two scores are [three-seed means](../scores.md). Old ridge used float32 LSQR "
           "at tolerance 1e-5. All ridge models have a free intercept and α=1. Margins are not probabilities.")
    yield ""
    if all(scores[k][1] > scores[k][-1] for k in ("bank", "ecg")):
        yield "XGBoost scored higher on Bank and ECG5000."
        yield ""
    p = tasks["har"]["records"]["rust"]["metrics"]["participants"]
    recall = tasks["ecg"]["records"]["rust"]["metrics"]["class_recall"]
    yield (f'Across nine held-out HAR participants, Rust macro-F1 averaged {p["mean"]:.6f} '
           f'({p["low"]:.6f}–{p["high"]:.6f}). ECG recalls in ID order: '
           + ", ".join(f"{v:.4f}" for v in recall) + ". The final class had just one fit example.")
    yield ""
    yield "## Numerical checks"
    yield ""
    yield "| Task | Max margin gap | Class changes vs LSQR / old | Worst residual Rust / LSQR | Rust buffers KiB | Pass? |"
    yield "|---|---:|---:|---:|---:|---|"
    for k, t in tasks.items():
        a, b = (t["records"][e] for e in ENGINES)
        yield (f'| {NAMES[k]} | {t["max_abs"]:.3g} | {t["changed"]} / {t["archived_changed"]} | '
               f'{max(a["residuals"]):.3g} / {max(b["residuals"]):.3g} | {a["workspace"]/1024:.2f} | '
               f'{"Yes" if passed[k] else "No"} |')
    yield ""
    bias = max(max(r["bias_errors"]) for t in tasks.values() for r in t["records"].values())
    yield ("Residuals are recomputed from saved parameters. The largest absolute mean training error "
           f"was {bias:.3g}. The last column compares Rust to fresh LSQR. The older model is context only. "
           "Buffers exclude inputs and allocator overhead.")
    yield ""
    yield "## Cost per process"
    yield ""
    measures = [
        ("Fit ms", lambda r: r["fit_s"], 1000),
        ("Solver ms", lambda r: r["solver_s"], 1000),
        ("Fit MiB", lambda r: r["fit_peak_bytes"], 1/MIB),
        ("One p95 µs", lambda r: r["serving"]["single_ns"][1], .001),
        ("Batch-64 p95 µs", lambda r: r["serving"]["batch_ns"][1], .001),
        ("Serve MiB", lambda r: r["serving"]["peak_rss_bytes"], 1/MIB),
        ("Load + first µs", lambda r: r["serving"]["load_ns"] + r["serving"]["first_ns"], .001),
        ("Test export ms", lambda r: r["export_s"], 1000),
    ]

    def reductions(i):
        return sum(paired(t, measures[i][1])[2] for t in tasks.values())

    yield (f"Rust took less time for the whole fit on {reductions(0)}/4 splits and for the solver alone "
           f"on {reductions(1)}/4. It had lower single-row p95 on {reductions(3)}/4 and lower batch p95 "
           f"on {reductions(4)}/4. A reduction requires a lower median and at least two paired wins.")
    yield ""
    yield ("Cells show Rust / scikit-learn 1.8.0 medians (ranges) and Rust wins out of three matched pairs. "
           "Fit includes startup, reading the encoded rows and saving the model. Solver clocks exclude those "
           "steps. Memory is each process’s high-water RSS.")
    yield ""
    for section in (measures[:3], measures[3:6]):
        yield "| Task | " + " | ".join(m[0] for m in section) + " |"
        yield "|---|---|---|---|"
        for k, task in tasks.items():
            cells = [costs(task, f, scale) for _, f, scale in section]
            yield f'| {NAMES[k]} | {" | ".join(cells)} |'
        yield ""
    yield ("Load + first adds model restoration and the first prediction within each serving process. "
           "It excludes startup and preparing probes. Test export times the whole separate scoring process. "
           "Serving includes Python calls for LSQR. Warm p95 uses nearest ranks after 64 warm-ups per size.")
    yield ""
    yield "| Task | Load + first µs | Test export ms | Unresolved singles / batches (Rust · LSQR) |"
    yield "|---|---|---|---|"
    unresolved = [0, 0]
    for key, task in tasks.items():
        cells = [costs(task, f, scale) for _, f, scale in measures[6:]]
        counts = []
        for engine in ENGINES:
            zeros = [sum(p[engine]["serving"][size + "_zeros"] for p in task["trials"])
                     for size in ("single", "batch")]
            counts.append(f"{zeros[0]} / {zeros[1]}")
            unresolved = [a + b for a, b in zip(unresolved, zeros, strict=True)]
        yield f'| {NAMES[key]} | {" | ".join(cells)} | {" · ".join(counts)} |'
    yield ""
    yield (f'One thread, {" ".join(data["system"])}, Python {data["python"]}. '
           f'Of 12,288 timed singles and 3,072 batches, {unresolved[0]:,} and {unresolved[1]:,} respectively '
           "recorded zero ticks. All are included. The timer cannot distinguish costs below a tick.")
    yield ""
    p = data["process"]
    yield (f'Collection took {p["wall_s"]:.3f} s, including preparation, the workers and verification. '
           f'Peak sampled group RSS was {p["sampled_group_bytes"]/MIB:.2f} MiB over {p["samples"]} samples. '
           "Sampling can miss short peaks.")
    yield ""
    yield "[Protocol](classification.md) · [Aggregates](classification.json) · [Reproduction](README.md)"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path)
    args = cli.parse_args()
    if not args.input:
        check(sha(HERE / "classification.json") == PUBLISHED, "changed published measurements")
    data = read(args.input or HERE / "classification.json")
    text = "\n".join(render(data)) + "\n"
    if args.input:
        print(text, end="")
    else:
        check(text == (HERE / "classification-scores.md").read_text(encoding="utf-8"), "classifier report drift")
        print("Verified four ridge classification comparisons, 24 fits and all paired cost tables")
