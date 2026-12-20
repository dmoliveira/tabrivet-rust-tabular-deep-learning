"""Check paired test-set sensitivity against the published scores, without the datasets."""
import argparse
from math import isclose, isfinite, sqrt
from pathlib import Path
from statistics import mean

from compact_report import MODELS, TASKS, deployments, model_rows
from evidence import BASE, FOLLOW, HERE, RAMPS, SEEDS, check, read, sha
from report import METRICS, NAMES, TEST_UNITS

DRAWS = 2000
SLICES = {"fit": "In fit", "valid": "Validation only", "new": "New"}


def inputs():
    return {file: sha(HERE / file) for file in ("sensitivity.md", "results.json", "compact.json")}


def models(name, study, widths):
    task = study["main"][name]
    runs = {}
    for r in task["runs"]:
        runs.setdefault(r["engine"], []).append(r)
    if name in TASKS:
        for key in deployments(name):
            if key.endswith("32"):
                runs[key] = model_rows(task, widths["tasks"][name], key)
    if name in FOLLOW:
        follow = study["followup"][name]
        check(follow["partitions"]["test"]["ordered_ids_sha256"] ==
              task["partitions"]["test"]["ordered_ids_sha256"] and
              follow["input"]["hashes"]["test.y"] == task["input"]["hashes"]["test.y"],
              "follow-up row order")
        for key, engine in (("expanded", "native"), ("expanded_tree", "tree")):
            runs[key] = [r for r in follow["runs"] if r["engine"] == engine]
    for key, rows in runs.items():
        check([r["seed"] for r in rows] == ([None] if key == "linear" else SEEDS), "seed order")
    return runs


def pairs(name):
    yield "native", "tree"
    yield "native", "linear"
    if name in RAMPS:
        yield "ramps", "tree"
        yield "ramps", "native"
    if name in TASKS:
        for key in deployments(name):
            if key.endswith("32"):
                yield key, "tree"
    if name in FOLLOW:
        yield "expanded", "expanded_tree"


def direction(metric):
    return 1 if METRICS[metric].endswith("↑") else -1


def check_slices(name, task, runs, slices):
    test = task["partitions"]["test"]
    check(list(slices) == (list(SLICES) if name == "concrete" else ["new"]), "mixture coverage")
    check(sum(s["rows"] for s in slices.values()) == test["rows"]
          and sum(s["units"] for s in slices.values()) == test["groups"]
          and sum(s["exact"] for s in slices.values()) == task["test_matching_outer_train"]
          and slices["new"]["exact"] == 0, "mixture accounting")
    keys = deployments(name)
    for s in slices.values():
        check(0 < s["units"] <= s["rows"] and 0 <= s["exact"] <= s["rows"]
              and list(s["rmse"]) == keys, "mixture counts or models")
    for key in keys:
        errors = [s["rmse"][key] for s in slices.values()]
        check(all(len(row) == len(SEEDS) and all(x >= 0 for x in row) for row in errors), "RMSE")
        for i, r in enumerate(runs[key.removesuffix("64")]):
            total = sum(s["rows"] * s["rmse"][key][i] ** 2 for s in slices.values())
            check(isclose(sqrt(total / test["rows"]), r["metrics"]["rmse"], abs_tol=1e-10, rel_tol=0),
                  "mixture scores do not recover the complete test")


def validate(data, study, widths):
    check(data["inputs"] == inputs() and data["draws"] == DRAWS and data["numpy"] == "2.3.5"
          and list(data["tasks"]) == BASE, "sensitivity inputs or schedule")
    for name, result in data["tasks"].items():
        task = study["main"][name]
        runs = models(name, study, widths)
        test, metric = task["partitions"]["test"], task["primary"]
        check(1 < result["units"] <= test["rows"] and
              (name in TEST_UNITS or result["units"] == test["rows"]) and
              result["units"] == test.get("groups", result["units"]), "unit count")
        check(0 <= result["excluded"] < DRAWS and
              (metric in ("auc", "ap") or result["excluded"] == 0), "excluded draws")
        if name in ("concrete", "mixtures"):
            check_slices(name, task, runs, result["slices"])
        check(list(result["pairs"]) == [f"{a}-{b}" for a, b in pairs(name)], "missing comparison")
        scores = {k: mean(r["metrics"][metric] for r in rows) for k, rows in runs.items()}
        for a, b in pairs(name):
            value, low, high = result["pairs"][f"{a}-{b}"]
            check(isclose(value, direction(metric) * (scores[a] - scores[b]), abs_tol=1e-10, rel_tol=0)
                  and isfinite(low) and isfinite(high) and low <= high, "paired range")
            if task["classes"]:
                check(-1 <= low <= high <= 1, "classification range")


def interval(result, key):
    value, low, high = result["pairs"][key]
    digits = 2 if abs(value) >= 1000 else 5
    return f"{value:+,.{digits}f} [{low:+,.{digits}f}, {high:+,.{digits}f}]"


def report(data, study, widths):
    validate(data, study, widths)
    tasks = data["tasks"]
    yield "# How much does the test sample matter?"
    yield ""
    yield "[Method](sensitivity.md) · [Aggregates](sensitivity.json) · [Original scores](scores.md) · [Replay](README.md)"
    yield ""
    yield "**Positive favors TabRivet**, including for errors: +2 MAE means two fewer units of error."
    yield "Each cell shows the difference in mean test scores and the middle 95% of paired bootstrap"
    yield "differences. A range spanning zero leaves the ordering uncertain. These are descriptive"
    yield "ranges for fixed models, not confidence guarantees for new fits or new populations."
    yield ""
    yield "## Original recipe"
    yield ""
    yield "Within each split all engines and seeds use the same 2,000 resamples of whole test units."
    yield "Skip draws with one label for AP and AUC. The arrows refer to the underlying metric."
    yield ""
    yield "| Split | Metric | Units | Skipped | vs XGBoost | vs sklearn |"
    yield "|---|---|---:|---:|---:|---:|"
    for name, t in tasks.items():
        m = study["main"][name]["primary"]
        yield (f'| {NAMES[name]} | {METRICS[m]} | {t["units"]:,} {TEST_UNITS.get(name, "rows")} '
               f'| {t["excluded"]} | {interval(t, "native-tree")} | {interval(t, "native-linear")} |')
    yield ""
    yield "## Six original ramp comparisons"
    yield ""
    yield "| Split | Metric | vs XGBoost | vs original TabRivet |"
    yield "|---|---|---:|---:|"
    for name, t in tasks.items():
        if name in RAMPS:
            m = study["main"][name]["primary"]
            yield (f'| {NAMES[name]} | {METRICS[m]} | {interval(t, "ramps-tree")} '
                   f'| {interval(t, "ramps-native")} |')
    yield ""
    yield "## Exploratory comparisons on known tests"
    yield ""
    yield "The 32-unit networks use the original tree controls. Expanded uses the refitted"
    yield "trees with the [same extra inputs](followup.md). Ramps change the neural encoding."
    yield ""
    yield "| Split | Metric | Recipe | vs XGBoost |"
    yield "|---|---|---|---:|"
    for name, t in tasks.items():
        m = study["main"][name]["primary"]
        for a, b in pairs(name):
            if a.endswith("32") or a == "expanded":
                delta = interval(t, f"{a}-{b}")
                yield f'| {NAMES[name]} | {METRICS[m]} | {MODELS.get(a, "Expanded")} | {delta} |'
    yield ""
    yield "## Which mixtures did the models see?"
    yield ""
    yield "Mean RMSE ↓ in MPa across three seeds. A mixture ignores age. Exact matches also"
    yield "require the same age. The grouped test uses a different split of the same 1,030 rows."
    yield ""
    yield "| Split | Mixture | Rows | Mixtures | Exact | XGBoost | Scalar 64 | Scalar 32 | Ramps 64 | Ramps 32 |"
    yield "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    for name in ("concrete", "mixtures"):
        for key, s in tasks[name]["slices"].items():
            values = " | ".join(f"{mean(v):.5f}" for v in s["rmse"].values())
            yield (f'| {NAMES[name]} | {SLICES[key]} | {s["rows"]} | {s["units"]} '
                   f'| {s["exact"]} | {values} |')


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    cli.add_argument("--input", type=Path, help="show a private replay")
    args = cli.parse_args()
    records = read(args.input or HERE / "sensitivity.json")
    text = "\n".join(report(records, read(HERE / "results.json"), read(HERE / "compact.json"))) + "\n"
    path = HERE / "sensitivity-scores.md"
    if args.input:
        print(text, end="")
    elif args.write:
        path.write_text(text, encoding="utf-8")
    else:
        check(path.read_text(encoding="utf-8") == text, "stale sensitivity report")
        print("Paired differences, test units and mixture RMSE totals verified")
