"""Check the ridge classification comparison and rebuild its report offline."""
import argparse
import math
from pathlib import Path
from statistics import mean

from summary import ENGINES, HERE, METRICS, NAMES, STUDY, costs, order
from cycle_guard import MIB
from cycle_records import positive, signature
from evidence import check, read, sha, valid_sha
from request_clocks import clocks

PROTOCOL = HERE / "classification.md"
CONTROL = HERE / "class_control.py"
TASKS = ("cancer", "har", "bank", "ecg")
SUBJECTS = "533a077ec7167a3aa8f43f086897fc6a7bfd3c61d3fa8a6894f50c95562b3da3"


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
    check(metrics["accuracy"] == sum(diagonal) / sum(expected)
          and abs(metrics["macro_f1"] - mean(f1)) < 1e-12, "classification scores")
    if classes == 2:
        check(all(0 <= metrics[k] <= 1 for k in ("ap", "auc")), "ranking scores")
    if "class_recall" in metrics:
        check(metrics["class_recall"] == [v/n for v, n in zip(diagonal, expected, strict=True)], "ECG recall")
    if "participants" in metrics:
        p = metrics["participants"]
        check(p.keys() == {"mean", "low", "high"} and 0 <= p["low"] <= p["mean"] <= p["high"] <= 1,
              "HAR participant scores")


def validate_record(row, engine, task, bound):
    fields = {"model", "answers", "probe", "probe_max_abs", "metrics", "residuals", "bias_errors",
              "iterations", "alpha"}
    if engine == "rust":
        fields.update(("workspace", "relative_residuals"))
    check(row.keys() == fields and row["alpha"] == 1 and all(valid_sha(row[k]) for k in ("model", "answers", "probe"))
          and 0 <= row["probe_max_abs"] <= 1e-10 * (1 + bound), "model, objective or probe")
    n = 1 if task["classes"] == 2 else task["classes"]
    check(len(row["iterations"]) == n and all(type(v) is int and 0 < v < 4096 for v in row["iterations"])
          and all(len(row[k]) == n and all(0 <= v < math.inf for v in row[k]) for k in ("bias_errors", "residuals")),
          "classifier count or convergence")
    if engine == "rust":
        check(row["workspace"] == (4 + n)*8*task["input"]["width"] + 48*n <= MIB,
              "numeric workspace on 64-bit host")
        check(len(row["relative_residuals"]) == n and all(
            0 <= r <= 1e-10 and abs(r - v) < 5e-12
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
              and 1 <= task["scale"] < math.inf and 0 <= task["max_abs"] < math.inf, "input or comparison")
        for engine, row in task["records"].items():
            validate_record(row, engine, source, task["scale"] + task["max_abs"])
        a = task["records"]["rust"]["metrics"]["confusion"]
        old, = [r for r in source["runs"] if r["engine"] == "linear"]
        for field, other in (("changed", task["records"]["lsqr"]), ("archived_changed", old)):
            b = other["metrics"]["confusion"]
            lower = sum(abs(v-w) for x, y in zip(a, b) for v, w in zip(x, y)) // 2
            check(type(task[field]) is int and lower <= task[field] <= source["partitions"]["test"]["rows"],
                  "decision changes")
        for j, pair in enumerate(task["trials"]):
            check(tuple(pair) == order(i, j), "process order")
            elapsed += sum(validate_cost(row, seen) for row in pair.values())
    proc = data["process"]
    check(proc.keys() == {"exit", "stop", "wall_s", "samples", "sampled_group_bytes", "minimum_free_bytes"}
          and proc["exit"] == 0 and proc["stop"] is None and elapsed <= proc["wall_s"] <= 5402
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
    yield ("**Rust ridge beat both archived models on Cancer and HAR.**" if met else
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
    yield ("Residuals are recomputed from saved parameters. The last column compares Rust to fresh LSQR. "
           "The older model is context only. Buffers exclude inputs and allocator overhead.")
    yield ""
    yield "## Cost per process"
    yield ""
    yield ("Rust / scikit-learn 1.8.0: medians (ranges) and Rust wins out of three matched pairs. "
           "A cost reduction requires a lower median and two wins. Fit includes startup and saving. "
           "Solver clocks exclude both. Serving includes Python calls for LSQR. All inputs are pre-encoded.")
    yield ""
    measures = [
        ("Fit ms", lambda r: r["fit_s"], 1000),
        ("Solver ms", lambda r: r["solver_s"], 1000),
        ("Fit MiB", lambda r: r["fit_peak_bytes"], 1/MIB),
        ("One p95 µs", lambda r: r["serving"]["single_ns"][1], .001),
        ("Batch-64 p95 µs", lambda r: r["serving"]["batch_ns"][1], .001),
        ("Serve MiB", lambda r: r["serving"]["peak_rss_bytes"], 1/MIB),
    ]
    for section in (measures[:3], measures[3:]):
        yield "| Task | " + " | ".join(m[0] for m in section) + " |"
        yield "|---|---|---|---|"
        for k, task in tasks.items():
            cells = [costs(task, f, scale) for _, f, scale in section]
            yield f'| {NAMES[k]} | {" | ".join(cells)} |'
        yield ""
    unresolved = [sum(r["serving"][size + "_zeros"] for t in tasks.values() for pair in t["trials"]
                      for r in pair.values()) for size in ("single", "batch")]
    yield (f'One thread, {" ".join(data["system"])}, Python {data["python"]}. '
           f'Of 12,288 timed singles and 3,072 batches, {unresolved[0]} and {unresolved[1]} respectively '
           "recorded zero ticks. All are included; zero means unresolved.")
    yield ""
    yield "[Protocol](classification.md) · [Aggregates](classification.json) · [Reproduction](README.md)"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path)
    args = cli.parse_args()
    data = read(args.input or HERE / "classification.json")
    text = "\n".join(render(data)) + "\n"
    if args.input:
        print(text, end="")
    else:
        check(text == (HERE / "classification-scores.md").read_text(encoding="utf-8"), "classifier report drift")
        print("Verified four ridge classification comparisons, 24 fits and all paired cost tables")
