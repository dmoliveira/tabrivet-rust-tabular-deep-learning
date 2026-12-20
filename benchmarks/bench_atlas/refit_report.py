"""Offline validation and summary of the cross-version training study."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median, pstdev

from evidence import EXTRA, HERE, SEEDS, VERSIONS, check, exact, read, sha, valid_sha
from report import METRICS, NAMES, score
from sensitivity_report import interval

TASKS = ["cancer", "bank", "news", "imdb", "movies", "bike", "housing", "concrete", "mixtures",
         *EXTRA, "olist"]
ARMS = {"previous": "TabRivet 5e70b7e", "current": "TabRivet 6da4a14",
        "tree": "XGBoost 3.2.0", "linear": "scikit-learn 1.7.2"}


def trials(task, arm):
    engines = {arm} if arm in ("tree", "linear") else {"native", "ramps"}
    return [r for r in task["runs"] if r["engine"] in engines]


def verify_workers(workers, published):
    check(list(workers) == list(ARMS), "worker schedule")
    protocol, reference = sha(HERE / "refit.md"), sha(HERE / "results.json")
    for pins in workers.values():
        check(pins["protocol"] == protocol and pins["reference"] == reference and
              valid_sha(pins["worker"]), "protocol, study or worker identity")
    old, new, tree, linear = workers.values()
    check(old["reference_worker"] == new["reference_worker"] and
          len({old["worker"], new["worker"], old["reference_worker"]}) == 3 and
          valid_sha(old["reference_worker"]) and old["cli"] != new["cli"] and
          all(valid_sha(x["cli"]) for x in (old, new)), "Rust build identity")
    libs = tree["libraries"]
    check(list(libs) == ["3.2.0", "3.4.1"] and len(set(libs.values())) == 2 and
          all(map(valid_sha, libs.values())), "XGBoost runtime identity")
    check(linear["worker"] == sha(HERE / "linear.py") and
          linear["versions"] == {"scikit-learn": "1.8.0", "numpy": "2.3.5", "scipy": "1.18.1"},
          "linear worker or dependencies")
    if published:
        pins = read(HERE / "compact.json")["workers"]
        check(old["cli"] == pins["previous"] and old["reference_worker"] == pins["original"]
              and new["worker"] == pins["optimized"]
              and old["worker"] == "f7691b4c0d8bbe21f9335758ba19de171da6e88e2b200a82e69fc7d6144426c7"
              and new["cli"] == "9b0273b19e6fb0998b2ca02697a26fcd5826f3923be7144dee25855a6235b8ab"
              and tree["worker"] == "2760791f7371e7137dd6a2266115affae99aa4ed90b977f7474851d7cc4bfa72"
              and libs == read(HERE / "direct.json")["libraries"], "published workers")


def bindings(tasks):
    return hashlib.sha256(json.dumps(tasks, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def verify_routes(data):
    def pair(row):
        return [row["model_sha256"], row["answers_sha256"]]

    expected = bindings({name: dict(tree={str(r["seed"]): pair(r) for r in g["tree"]},
                                    linear=pair(g["linear"][0])) for name, g in data["tasks"].items()})
    for version, sklearn in zip(VERSIONS, ("1.7.2", "1.8.0"), strict=True):
        route = data["routes"][version]
        check(route["version"] == version and route["library"] == data["workers"]["tree"]["libraries"][version]
              and route["sklearn"] == sklearn and route["numpy"] == "2.3.5" and route["scipy"] == "1.18.1"
              and route["bindings"] == expected, "independent runtime or checkpoint replay")


def verify_sampling(data):
    check(data["script"] == sha(HERE / "refit_sampling.py"), "sampling check changed")
    tiny = data["tiny"]
    check(tiny["1.0"] == dict(cover=[[1, 2, 3]] * 2, delta=0) and
          all(len(seq) == 3 and all(0 <= v <= i for i, v in enumerate(seq, 1))
              for seq in tiny["0.9"]["cover"]) and len(tiny["0.9"]["cover"]) == 2 and
          math.isfinite(tiny["0.9"]["delta"]), "small sampling check")
    check(list(data["concrete"]) == list(map(str, SEEDS)), "sampling seeds")
    for group in data["concrete"].values():
        check(list(group) == ["full", "rows", "columns", "both"], "sampling variants")
        for key, r in group.items():
            check(len(r["same"]) == 5 and all(type(v) is bool for v in r["same"])
                  and len(r["cover"]) == 2 and all(0 < c <= 696 for c in r["cover"])
                  and (key in ("rows", "both") or r["cover"] == [696, 696]), "diagnostic coverage")


def verify_row(task, row, ref):
    engine, base = ref["engine"], ref["fit"]
    n, k = task["partitions"]["test"]["rows"], task["classes"]
    same = row["answers_sha256"] == ref["answers_sha256"]
    changed = row["values_changed"]
    check(row["engine"] == engine and row["seed"] == ref["seed"] and type(row["same_model"]) is bool
          and valid_sha(row["answers_sha256"]) and 0 < row["wall_s"] < math.inf and
          row["peak_rss_bytes"] > 0, "refit record")
    check(0 <= row["primary"] < math.inf and (not k or row["primary"] <= 1) and
          (changed or row["primary"] == ref["metrics"][task["primary"]]), "primary score")
    check(0 <= row["outside_tolerance"] <= changed <= n * max(1, k)
          and 0 <= row["decisions_changed"] <= (min(n, changed) if k else 0)
          and 0 <= row["max_abs"] < math.inf and (row["max_abs"] == 0) == (changed == 0)
          and (not same or not changed), "invalid prediction differences")
    check(exact(row["replay"]) and row["replay"]["sha256"] == row["answers_sha256"],
          "refitted model replay drift")
    if engine in ("native", "ramps"):
        check(valid_sha(row["content_sha256"]) and
              row["same_model"] == (row["content_sha256"] == base["content_sha256"]), "Rust model")
    else:
        check(valid_sha(row["model_sha256"]) and row["version"] ==
              ("1.7.2" if engine == "linear" else [3, 2, 0]), "reference library")
    if engine == "linear":
        check(len(row["n_iter"]) == len(base["n_iter"]) and min(row["n_iter"]) > 0, "linear iterations")
        return
    metric = "log_loss" if k else "rmse"
    minimum = base["minimum"] if "minimum" in base else base["validation"][metric]
    epochs, changes, first = row["epochs"], row["loss_changes"], row["first_change"]
    length = max(base["epochs"], epochs)
    check(1 <= row["selected"] <= epochs <= (200 if engine == "tree" else 80)
          and 0 <= row["minimum"] < math.inf and abs(epochs - base["epochs"]) <= changes <= length,
          "checkpoint range")
    if changes:
        check(1 <= first <= min(length - changes + 1, min(epochs, base["epochs"]) + 1), "first change")
    else:
        check(first is None and row["selected"] == base["selected"] and row["minimum"] == minimum,
              "checkpoint differs with unchanged losses")


def validate(data, main, *, published=False):
    verify_workers(data["workers"], published)
    verify_sampling(data["sampling"])
    check(list(data["tasks"]) == TASKS, "refit split schedule")
    count = 0
    for name, arms in data["tasks"].items():
        task = main[name]
        check(list(arms) == list(ARMS), "missing version")
        for arm, runs in arms.items():
            for row, ref in zip(runs, trials(task, arm), strict=True):
                verify_row(task, row, ref)
                if published and arm != "tree":
                    # The public chart draws a single series for these versions.
                    check(row["answers_sha256"] == ref["answers_sha256"] and row["same_model"]
                          and not row.get("loss_changes") and row.get("n_iter") == ref["fit"].get("n_iter"),
                          "versions shown together must match")
                count += 1
    check(count == 184, "incomplete schedule")
    verify_routes(data)


def pairs(data, main, arm):
    for name, group in data["tasks"].items():
        task = main[name]
        for row, ref in zip(group[arm], trials(task, arm), strict=True):
            yield task, row, ref


def chart(data, main, compact):
    result = {}
    for name, group in data["tasks"].items():
        task = main[name]
        metric = task["primary"]
        trees = trials(task, "tree")
        scores = {"XGBoost 3.2.0": [r["primary"] for r in group["tree"]],
                  "XGBoost 3.4.1": [r["metrics"][metric] for r in trees]}
        for key, title in (("native", "TabRivet"), ("ramps", "Ramps 64"), ("linear", "scikit-learn")):
            values = [r["metrics"][metric] for r in task["runs"] if r["engine"] == key]
            if values:
                scores[title] = values
        if name in ("concrete", "mixtures"):
            scores["Ramps 32"] = [r["metrics"][metric] for r in compact["tasks"][name]["fits"]
                                  if r["engine"] == "ramps"]
        field = "decisions_changed" if task["classes"] else "values_changed"
        result[name] = dict(label=NAMES[name], metric=METRICS[metric], rows=task["partitions"]["test"]["rows"],
                            scores=scores, changes=[r[field] for r in group["tree"]],
                            rounds=[[r["selected"], b["fit"]["selected"]]
                                    for r, b in zip(group["tree"], trees, strict=True)])
    return result


def summary(data, main):
    yield "| Refit | Reference | Fits | Same model | Same loss trace | Same selection | Exact test files | Test rows × fits |"
    yield "|---|---|---:|---:|---:|---:|---:|---:|"
    references = dict(previous="7ed8b30", current="7ed8b30", tree="3.4.1", linear="1.8.0")
    for arm, title in ARMS.items():
        runs = list(pairs(data, main, arm))
        identical = sum(r["answers_sha256"] == b["answers_sha256"] for _, r, b in runs)
        models = sum(r["same_model"] for _, r, _ in runs)
        rows = sum(t["partitions"]["test"]["rows"] for t, _, _ in runs)
        traces = selected = "—"
        if arm != "linear":
            traces = sum(not r["loss_changes"] for _, r, _ in runs)
            selected = sum(r["selected"] == b["fit"]["selected"] for _, r, b in runs)
        yield f"| {title} | {references[arm]} | {len(runs)} | {models} | {traces} | {selected} | {identical} | {rows:,} |"
    yield ""
    yield "Model equality uses SafeTensors content digests, UBJ re-exports under one XGBoost"
    yield "runtime (3.4.1), or equal coefficient and intercept arrays with matching dtypes."
    yield "Selection means the same earliest minimum validation epoch or round. Linear fits"
    iterations = sum(r["n_iter"] == b["fit"]["n_iter"] for _, r, b in pairs(data, main, "linear"))
    yield f"have no selection step. Iteration counts matched on {iterations}/16."
    yield ""
    yield "For each **new** model, a second scoring route reproduced the complete test output."
    yield "We compared CSV to encoded predictions for dense and mixed Rust models, replayed"
    yield "the sparse text models under 7ed8b30, and loaded the older trees and linear arrays"
    yield "under 3.4.1 and 1.8.0 respectively. We also verified the imported library versions,"
    yield "rescored the refitted tree and linear checkpoints with both versions and independently"
    yield "recreated each tree model’s first boosting round from its declared seed."


def tree_results(data, main, view):
    runs = list(pairs(data, main, "tree"))
    count = sum(t["partitions"]["test"]["rows"] for t, _, _ in runs if t["classes"])
    changes = sum(r["decisions_changed"] for _, r, _ in runs)
    affected = sum(r["first_change"] == 1 for _, r, _ in runs)
    selected = sum(r["selected"] != b["fit"]["selected"] for _, r, b in runs)
    values = sum(t["partitions"]["test"]["rows"] * max(1, t["classes"]) for t, _, _ in runs)
    changed = sum(r["values_changed"] for _, r, _ in runs)
    outside = sum(r["outside_tolerance"] for _, r, _ in runs)
    yield f"Validation loss differed from round one on **{affected}/{len(runs)}** pairs, and"
    yield f"the selected round changed on **{selected}/{len(runs)}**. Of {values:,} individual"
    yield f"test outputs, {changed:,} changed and {outside:,} exceeded the tolerance below."
    yield f"**{changes:,} of {count:,}** classification decisions changed ({changes/count:.2%})."
    yield "Each row counts once per seed. Regression predictions have no class decision."
    yield ""
    yield "| Split | Score | 3.2.0 | 3.4.1 | 3.4.1 wins | Changed classes | Outside tolerance | Largest absolute change |"
    yield "|---|---|---:|---:|---:|---:|---:|---:|"
    for name, item in view.items():
        runs = data["tasks"][name]["tree"]
        before, after = (item["scores"][f"XGBoost {v}"] for v in VERSIONS)
        direction = 1 if main[name]["classes"] else -1
        wins = sum(direction * (b - a) > 0 for a, b in zip(before, after, strict=True))
        decisions = f'{sum(item["changes"]):,}' if direction == 1 else "—"
        outside = sum(r["outside_tolerance"] for r in runs)
        largest = max(r["max_abs"] for r in runs)
        yield (f'| {item["label"]} | {item["metric"]} | {spread(before)} | {spread(after)} | {wins}/{len(runs)} '
               f'| {decisions} | {outside:,} | {largest:.6g} |')
    yield ""
    yield "Numbers are mean ± population SD. Wins pair the same seed. Outside tolerance counts"
    yield "individual output values, including each probability column, with absolute difference"
    yield "above `1e-6 + 1e-5 × |3.4.1 score|`. This measures change, not error against the target."
    yield ""
    yield "### Does the Concrete comparison depend on the tree version?"
    yield ""
    yield "Retrospective comparison with the [previously measured 32-unit network](compact-scores.md)."
    yield "No new width tuning. Lower RMSE in MPa is better."
    yield ""
    yield "| Split | Ramps 32 | XGBoost | Tree RMSE | Ramps 32 seed wins |"
    yield "|---|---:|---|---:|---:|"
    for name in ("concrete", "mixtures"):
        item = view[name]
        net = item["scores"]["Ramps 32"]
        for version in ("3.2.0", "3.4.1"):
            trees = item["scores"]["XGBoost " + version]
            wins = sum(a < b for a, b in zip(net, trees, strict=True))
            yield f'| {item["label"]} | {mean(net):.5f} | {version} | {mean(trees):.5f} | {wins}/3 |'
    ranges = read(HERE / "sensitivity.json")["tasks"]
    yield ""
    yield "For the original **3.4.1** comparison, the [paired test resamples](sensitivity-scores.md)"
    yield "give the Ramps 32 advantage in MPa (tree RMSE minus network RMSE, middle 95% in brackets):"
    yield f'{interval(ranges["concrete"], "ramps32-tree")} on random rows and'
    yield f'{interval(ranges["mixtures"], "ramps32-tree")} on unseen mixtures.'
    yield "Both ranges include zero. These resamples used fixed models and do not cover 3.2.0."


def spread(values):
    value = mean(values)
    digits = 2 if value >= 1000 else 5
    return score(value) + (f" ± {pstdev(values):,.{digits}f}" if len(values) > 1 else "")


def diagnostic(study):
    case = study["tiny"]["0.9"]
    a, b = [seq[-1] for seq in case["cover"]]
    yield "## Isolating the sampling change"
    yield ""
    yield "Post-hoc diagnostic. Fit one CPU histogram tree to a single column `x = y = [0, 1, 2]`,"
    yield f"seed 42, all columns. At 90% row sampling, root cover was **{a} vs {b}** (3.2.0 vs 3.4.1)."
    yield "Here cover counts sampled rows, without identifying which rows were drawn."
    yield f"The prediction at x = 2 changed by {case['delta']:+.7f} (3.4.1 minus 3.2.0)."
    yield "With all rows included, both root covers were three and the final prediction matched."
    yield ""
    yield "Next, vary one sampling parameter at a time on the 696 Concrete fit rows. For each"
    yield "seed, compare all 128 **validation** predictions after each of five rounds. Both"
    yield "90% settings together reproduced the corresponding saved tree prefixes in Python."
    yield ""
    yield "| Rows | Columns | Round-one cover, seed 42 (3.2.0 / 3.4.1) | Matching validation vectors |"
    yield "|---:|---:|---:|---:|"
    for key, rows, cols in (("full", 100, 100), ("rows", 90, 100), ("columns", 100, 90), ("both", 90, 90)):
        group = study["concrete"]
        a, b = group["42"][key]["cover"]
        matches = sum(sum(g[key]["same"]) for g in group.values())
        yield f"| {rows}% | {cols}% | {a} / {b} | {matches}/15 |"
    yield ""
    yield "XGBoost [changed how it manages random state](https://github.com/dmlc/xgboost/pull/12043)"
    yield "and [serializes it](https://github.com/dmlc/xgboost/pull/12083). See the CPU sampling"
    yield "paths in [3.2.0](https://github.com/dmlc/xgboost/blob/v3.2.0/src/tree/hist/sampler.cc#L22)"
    yield "and [3.4.1](https://github.com/dmlc/xgboost/blob/v3.4.1/src/tree/hist/sampler.cc#L201)."
    yield "A matched seed need not produce matched subsamples. These controls isolate a"
    yield "difference on this host; they do not assign every score change to one upstream commit."


def report(data, main, view):
    yield "# Does retraining change the predictions?"
    yield ""
    yield "[Protocol](refit.md) · [Aggregates](refit.json) · [Replay](README.md#replay-version-changes)"
    yield ""
    yield "184 fresh fits on the 16 splits with complete retained inputs. Original seeds 42,"
    yield "7 and 123, except Olist (42) and the deterministic linear controls. The reference"
    yield "fits come from the [original screen](scores.md). This subset shares source rows"
    yield "between the two Concrete splits and between the two Energy targets."
    yield ""
    yield from summary(data, main)
    yield ""
    yield "## XGBoost after retraining"
    yield ""
    yield from tree_results(data, main, view)
    yield ""
    yield from diagnostic(data["sampling"])
    yield ""
    yield "## Refit costs and test scores"
    yield ""
    yield "One compute thread per process. Different jobs shared the host. Wall time includes"
    yield "startup, reading and saving; peak RSS includes libraries. Dense Rust fits also read"
    yield "CSV, fit preprocessing and write checkpoints. Costs are medians, not paired speed"
    yield "comparisons. For response time see the [separate saved-tree study](direct.md)."
    for arm, label in ARMS.items():
        yield ""
        yield f"### {label}"
        yield ""
        yield "| Split | Metric | Reference | Refit | Exact files | Fit s | Peak MiB |"
        yield "|---|---|---:|---:|---:|---:|---:|"
        for name, group in data["tasks"].items():
            task = main[name]
            metric = task["primary"]
            for engine in dict.fromkeys(r["engine"] for r in group[arm]):
                label = NAMES[name] + (" + ramps" if engine == "ramps" else "")
                base = [r for r in task["runs"] if r["engine"] == engine]
                new = [r for r in group[arm] if r["engine"] == engine]
                count = sum(a["answers_sha256"] == b["answers_sha256"] for a, b in zip(base, new, strict=True))
                yield (f'| {label} | {METRICS[metric]} | {spread([r["metrics"][metric] for r in base])} '
                       f'| {spread([r["primary"] for r in new])} | {count}/{len(new)} '
                       f'| {median(r["wall_s"] for r in new):.3f} | {median(r["peak_rss_bytes"] for r in new)/2**20:.2f} |')


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, help="print a private replay")
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    main = read(HERE / "results.json")["main"]
    study = read(args.input or HERE / "refit.json")
    validate(study, main, published=not args.input)
    view = chart(study, main, read(HERE / "compact.json"))
    text = "\n".join(report(study, main, view)) + "\n"
    if args.input:
        print(text, end="")
    else:
        files = {HERE / "refit-scores.md": text, HERE.parents[1] / "design/bench-refit.json":
                 json.dumps(view, allow_nan=False, separators=(",", ":")) + "\n"}
        for path, output in files.items():
            if args.write:
                path.write_text(output, encoding="utf-8")
            else:
                check(path.read_text(encoding="utf-8") == output, f"stale {path.name}")
        print("Version refits: 184 records, model replays, sampling diagnostics and chart verified")
