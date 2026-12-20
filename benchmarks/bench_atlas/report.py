"""Rebuild (or check) the manual, resource tables and interactive chart without datasets."""
import argparse
import json
from pathlib import Path
from statistics import mean, median, pstdev

from companions import OTHER, validate_companions
from evidence import BASE, EXTRA, FOLLOW, HERE, RAMPS, SCALE, SEEDS, VERSIONS, check, read, validate

DESIGN = HERE.parents[1] / "design"
NAMES = {
    "cancer": "Cancer", "bank": "Bank", "fraud": "Card fraud", "cover": "Forest Cover",
    "fashion": "Fashion-MNIST", "har": "HAR", "news": "20 Newsgroups", "imdb": "IMDb",
    "movies": "MovieLens 100K", "bike": "Bike Sharing", "housing": "Housing",
    "concrete": "Concrete · random", "mixtures": "Concrete · grouped", "adult": "Adult",
    "ecg": "ECG5000", "energy_heat": "Energy · heating", "energy_cool": "Energy · cooling",
    "ames": "Ames · log price", "mol": "MolHIV", "credit": "Home Credit",
    "santander": "Santander", "porto": "Porto Seguro", "ieee": "IEEE-CIS", "rossmann": "Rossmann",
    "olist": "Olist", "taxi": "Yellow Taxi", "rel": "RelBench churn", "cifar": "CIFAR-10",
    "arxiv": "OGBN-Arxiv", **{f"esc{i}": f"ESC-50 · fold {i}" for i in range(1, 6)},
}
METRICS = dict(accuracy="Accuracy ↑", macro_f1="Macro-F1 ↑", auc="ROC-AUC ↑", ap="AP ↑",
               gini="Gini ↑", mae="MAE ↓", rmse="RMSE ↓", rmspe="RMSPE ↓")
ENGINES = dict(native="TabRivet", ramps="TabRivet + ramps", tree="XGBoost", linear="sklearn")
TEST_UNITS = {
    "fraud": "half-hour blocks", "har": "participants", "movies": "users", "bike": "blocks of up to 168 hours",
    "housing": "quarter-degree tiles", "news": "distinct vectors", "imdb": "distinct vectors",
    "concrete": "mixtures", "mixtures": "mixtures",
}
GROUPS = [("Prepared exports and grouped Concrete", BASE), ("Additional three-seed tasks", EXTRA),
          ("Scale screen · one seed", SCALE), ("Exploratory follow-up · known tests", FOLLOW)]


def observations(task):
    rows = []
    for engine in ENGINES:
        runs = [r for r in task["runs"] if r["engine"] == engine]
        if not runs:
            continue
        check([r["seed"] for r in runs] == ([None] if engine == "linear" else SEEDS[:len(runs)]),
              "seed order")
        series = []
        for run in runs:
            metrics, serve, fit = run["metrics"], run["serving"], run["fit"]
            values = [metrics[task["primary"]], metrics.get("accuracy"), metrics.get("log_loss"),
                      fit["wall_s"], fit["peak_rss_bytes"] / 2**20, serve["peak_rss_bytes"] / 2**20,
                      run["model_bytes"] / 1024, serve["load_ns"] / 1000, serve["first_ns"] / 1000,
                      *(ns / 1000 for ns in serve["single_ns"] + serve["batch_ns"])]
            series.append(values)
        center = [None if col[0] is None else (mean if i < 3 else median)(col)
                  for i, col in enumerate(zip(*series))]
        rows.append(dict(engine=engine, values=series, center=center,
                         sd=pstdev(v[0] for v in series) if len(series) > 1 else None,
                         flagged=any(r["probe"]["outside_tolerance"] for r in runs)))
    return rows


def score(value):
    return "—" if value is None else f"{value:,.2f}" if value >= 1000 else f"{value:.5f}"


def detail(row):
    value, sd = row["center"][0], row["sd"]
    return score(value) + (f" ± {score(sd)}" if sd is not None else "")


def wins(task, a, b):
    sign = 1 if METRICS[task["primary"]].endswith("↑") else -1
    return sum(sign * (x[0] - y[0]) > 0 for x, y in zip(a["values"], b["values"], strict=True))


def direct_rows(records):
    """Only serving cost columns apply to the separate in-place replay."""
    for version in reversed(VERSIONS):
        values = [[None] * 5 + [r["peak_rss_bytes"] / 2**20, None, None, r["first_ns"] / 1000]
                  + [n / 1000 for n in r["single_ns"] + r["batch_ns"]]
                  for r in records if r["runtime"] == version]
        check(len(values) == 3, "in-place seeds")
        yield dict(engine=version, values=values, flagged=False, sd=None,
                   center=[median(v) if v[0] is not None else None for v in zip(*values)])


def triple(values):
    return " / ".join(f"{v:.3f}" for v in values)


def direct_table(direct):
    yield "## In-place requests"
    yield ""
    yield "[CPU C API](direct.md) · [78 worker records](direct.json). Identical tree models and"
    yield "probe rows to the prepared comparison. No DMatrix per request. Both versions"
    yield "matched the original tree outputs on every call. Times are median µs per"
    yield "request. The original paths and in-place paths ran under different host loads."
    yield "Do not infer a version speedup from this table."
    yield ""
    yield "| Task | XGBoost in-place | Peak MiB | Cold µs | 1 row p50 / p95 / p99 | 64 rows p50 / p95 / p99 |"
    yield "|---|---|---:|---:|---:|---:|"
    for name, records in direct.items():
        for row in direct_rows(records):
            center = row["center"]
            yield (f'| {NAMES[name]} | {row["engine"]} | {center[5]:.2f} | {center[8]:.3f} '
                   f'| {triple(center[9:12])} | {triple(center[12:])} |')


def higgs_table():
    folder = HERE.parent / "atlas_higgs"
    pilots = read(folder / "results.json")["engines"]
    dense = read(folder / "dense.json")
    run = dense["run"]
    m, fit, serve = run["metrics"], run["fit"], run["serving"]
    yield "## HIGGS dense follow-up"
    yield ""
    yield "Same 10,000,000 / 500,000 / 500,000 rows and seed 42. The [pilot](../atlas_higgs/)"
    yield "timed training on prepared inputs and recorded peak RSS across the whole worker."
    yield "The [dense follow-up](../atlas_higgs/dense.md) used four passes and a known test."
    yield "Its fit includes CSV scans and checkpoint I/O; peak RSS covers the Rust trainer only."
    yield "Compare quality on the same test, not speed or memory at equal compute."
    yield ""
    yield "| Worker | ROC-AUC ↑ | Accuracy ↑ | Log loss ↓ | Fit s | Peak MiB |"
    yield "|---|---:|---:|---:|---:|---:|"
    for key, label in (("tabrivet", "TabRivet CSR"), ("xgboost", "XGBoost"), ("sklearn", "sklearn MLP")):
        r = pilots[key]
        yield (f'| {label} | {r["roc_auc"]:.5f} | {r["accuracy"]:.5f} | {r["logloss"]:.5f} '
               f'| {r["fit_s"]:.2f} | {r["peak_rss_bytes"] / 2**20:,.2f} |')
    yield (f'| TabRivet dense · exploratory | {m["auc"]:.5f} | {m["accuracy"]:.5f} | {m["log_loss"]:.5f} '
           f'| {fit["wall_s"]:.2f} | {fit["peak_rss_bytes"] / 2**20:.2f} |')
    yield ""
    yield (f'[Dense run](../atlas_higgs/dense.json): {dense["preparation_s"]:.2f} s for preparation, '
           f'{dense["encoding"]["wall_s"]:.2f} s for separate test encoding. '
           f'Serving: {serve["peak_rss_bytes"] / 2**20:.2f} MiB peak, '
           f'{serve["load_ns"]/1000:.3f} µs load, {serve["first_ns"]/1000:.3f} µs cold call. '
           'Warm p50 / p95 / p99 per request: '
           f'{triple(v/1000 for v in serve["single_ns"])} µs for one row, '
           f'{triple(v/1000 for v in serve["batch_ns"])} µs for 64 rows.')


def leaders(data, keys):
    results = {engine: [] for engine in ("native", "tree", "linear")}
    for key in keys:
        task = data["main"][key]
        scores = {r["engine"]: r["center"][0] for r in observations(task) if r["engine"] in results}
        best = (max if METRICS[task["primary"]].endswith("↑") else min)(scores.values())
        for engine, value in scores.items():
            if value == best:
                results[engine].append(NAMES[key])
    return results


def prepared_summary(data):
    yield "## Which model led on the original exports?"
    yield ""
    yield "Each of the 12 original tests counts once, using the primary score and"
    yield "the original TabRivet recipe. This excludes ramps, grouped Concrete and"
    yield "follow-ups. A higher mean need not be a reliable lead."
    yield ""
    for engine, labels in leaders(data, (key for key in BASE if key != "mixtures")).items():
        yield f'* **{ENGINES[engine]} · {len(labels)}**: {", ".join(labels) or "—"}.'
    yield ""
    yield "On Fashion-MNIST the difference was smaller than the seed variation."
    yield "The [per-fit scores](results.json) show how the ordering changes."
    yield ""
    yield "Across all supervised splits, count each primary-score lead once per split."
    yield "These are not independent votes: for example, ESC-50 contributes five folds."
    yield ""
    yield "| Splits | TabRivet | XGBoost | sklearn |"
    yield "|---|---:|---:|---:|"
    for label, names in [*GROUPS[:3], ("All 34 splits", data["main"])]:
        counts = leaders(data, names)
        yield f'| {label} | ' + " | ".join(str(len(tasks)) for tasks in counts.values()) + " |"


def pairs(data):
    yield "## Paired changes"
    yield ""
    yield "Each count compares the same three seeds on identical holdouts. The gate"
    yield "requires a better mean and at least two wins against the original TabRivet."
    yield "Follow-ups are exploratory, after seeing the original scores. The last"
    yield "column compares with trees on the corresponding input recipe (the original"
    yield "trees for the ramp trials). A dash means no ramp trial."
    yield ""
    yield "| Task | Change | Original | Candidate | Gate | vs original | vs ramps | vs XGBoost |"
    yield "|---|---|---:|---:|---|---:|---:|---:|"
    changes = [(n, "Ramps") for n in BASE if n in RAMPS]
    changes.extend((n, "Weights" if n == "ecg" else "Features") for n in FOLLOW)
    for name, by in changes:
        task = data["main"][name]
        old = {r["engine"]: r for r in observations(task)}
        trial = old if by == "Ramps" else {r["engine"]: r for r in observations(data["followup"][name])}
        new = trial["ramps" if by == "Ramps" else "native"]
        tree = trial.get("tree", old["tree"])
        against = wins(task, new, old["ramps"]) if by == "Features" else "—"
        n = wins(task, new, old["native"])
        higher = METRICS[task["primary"]].endswith("↑")
        passed = n >= 2 and (new["center"][0] - old["native"]["center"][0]) * (1 if higher else -1) > 0
        yield (f'| {NAMES[name]} | {by} | {score(old["native"]["center"][0])} | {score(new["center"][0])} '
               f'| {"Pass" if passed else "Miss"} | {n} | {against} | {wins(task, new, tree)} |')


def slices(data):
    yield "## Who was scored?"
    yield ""
    yield "For binary classification, the positive share is also the AP of a tied score."
    yield ""
    yield "| Task | Fit positives | Validation positives | Test positives | Test share |"
    yield "|---|---:|---:|---:|---:|"
    for name, t in data["main"].items():
        if t["classes"] == 2:
            fit, valid, test = [p["counts"][1] for p in t["partitions"].values()]
            share = test / t["partitions"]["test"]["rows"]
            yield f"| {NAMES[name]} | {fit:,} | {valid:,} | {test:,} | {share:.3%} |"
    yield ""
    yield "Same text predictions after filtering. HAR shows the mean across nine"
    yield "subjects and range of subject scores across all runs. ECG labels use UCR order."
    yield ""
    yield "| Test slice | TabRivet | XGBoost | sklearn |"
    yield "|---|---:|---:|---:|"
    for name, label in [("news", "Nonblank news · macro-F1"), ("imdb", "Unseen reviews · accuracy"),
                        ("har", "HAR · subject macro-F1"), ("ecg", "ECG · recall by class")]:
        task = data["main"][name]
        groups = [[r["metrics"] for r in task["runs"] if r["engine"] == e]
                  for e in ("native", "tree", "linear")]
        if name == "har":
            cells = []
            for group in groups:
                stats = [m["participants"] for m in group]
                cells.append(f'{mean(v["mean"] for v in stats):.5f} '
                             f'({min(v["low"] for v in stats):.4f}–{max(v["high"] for v in stats):.4f})')
        elif name == "ecg":
            def recalls(group):
                return " / ".join(f"{mean(col):.4f}" for col in zip(*(m["class_recall"] for m in group)))
            cells = list(map(recalls, groups))
            cells[0] += " → weighted: " + recalls([r["metrics"] for r in data["followup"]["ecg"]["runs"]])
        else:
            label += f' · {groups[0][0]["subset"]["rows"]:,}'
            cells = [score(mean(m["subset"][task["primary"]] for m in g)) for g in groups]
        yield f'| {label} | {" | ".join(cells)} |'
    yield ""
    yield "Adult · prespecified deployment seed 42, TabRivet. Intervals are marginal"
    yield "95% Wilson intervals on errors, conditional on this model. Compare mean"
    yield "predicted probability with observed share. Small groups have wide intervals."
    yield "See the JSON for other seeds and controls. No population weights."
    yield ""
    yield "| Group | Rows | Positive share | Mean probability | Brier ↓ | Error (95% interval) ↓ |"
    yield "|---|---:|---:|---:|---:|---:|"
    native = next(r for r in data["main"]["adult"]["runs"] if r["engine"] == "native" and r["seed"] == 42)
    for group, r in native["metrics"]["subgroups"].items():
        lo, hi = r["wilson95"]
        yield (f'| {group} | {r["rows"]:,} | {r["positives"]/r["rows"]:.2%} | {r["mean_probability"]:.2%} '
               f'| {r["brier"]:.4f} | {r["error"]:.2%} ({lo:.2%}–{hi:.2%}) |')


def coverage(data):
    yield "## Catalogue coverage"
    yield ""
    yield "Bytes refer to the pinned local sources before unpacking. *Receipt* means"
    yield "the source matched the local competition receipt, without an independent public pin."
    yield "Samples are checked separately and do not count as full sources."
    yield ""
    yield "| Dataset | Bytes | Verification | Evaluation |"
    yield "|---|---:|---|---|"
    for key, item in data["catalogue"].items():
        link = "https://github.com/dmoliveira/bench-atlas/tree/0b742aab4769b17891922229da1ce40b525a969d/docs/datasets/" + key
        size = f'{item["source_bytes"]:,}' if item["files"] else "—"
        checked = dict(public_pin_and_receipt="Pin + receipt", receipt_only="Receipt",
                       none="Sample" if item["status"] == "sample_only" else "—")[item["hash_provenance"]]
        kind = OTHER.get(key, "Three engines")
        yield f'| [{item["name"]}]({link}) | {size} | {checked} | {kind} |'


def add_ranges(chart):
    """Only the published fits have matching paired resamples."""
    data = read(HERE / "sensitivity.json")
    for task in chart:
        name = task["name"]
        if name not in BASE:
            continue
        sample = data["tasks"][name]
        key = "expanded-expanded_tree" if task["follow"] else "native-tree"
        gaps = {"native": sample["pairs"][key]}
        if task["ramps"]:
            gaps["ramps"] = sample["pairs"]["ramps-tree"]
        task["paired"] = dict(draws=data["draws"] - sample["excluded"], count=sample["units"],
                              unit=TEST_UNITS.get(name, "rows"), gaps=gaps)


def render(data, direct=None):
    chart, manual = [], []
    cold = ["## Model and first request", "",
            "Saved KiB excludes the shared text vectorizer and the separately prepared input files.",
            "Serialized formats differ: native SafeTensors, XGBoost UBJ, sklearn coefficient NPZ.",
            "Load excludes process startup. Cold = first encoded single-row prediction after loading.", "",
            "| Task | Engine | Model KiB ↓ | Load µs ↓ | Cold µs ↓ |",
            "|---|---|---:|---:|---:|"]
    tables = [
        "# Bench Atlas · scores and costs", "",
        "[Study and replay](README.md) · [Per-fit evidence](results.json) · "
        "[Interactive chart](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/bench-atlas.html)",
        "", "Scores are test means ± population SD across 42, 7 and 123. No ± means one fit.",
        "Costs are medians over processes, including medians of the within-process percentiles.",
        "RSS = lifetime process peak in MiB; training and serving use different processes.",
        "Latencies are µs **per request**, p50 / p95 / p99. XGBoost creates a fresh DMatrix;",
        "sklearn includes Python. Native dense training includes CSV and checkpoint I/O.",
        "See the [protocol](../bench-atlas-protocol.md) before comparing times.",
        "† A serving score exceeded tolerance; do not use a flagged measurement to claim a latency win.",
        "ECG follow-up reuses the original controls. Dashes indicate unavailable measures.",
        "", "[Paired changes](#paired-changes) · [Test slices](#who-was-scored) · "
        "[Cold start](#model-and-first-request) · [Preparation](#input-preparation) · "
        "[All 50 sources](#catalogue-coverage)",
    ]
    if direct:
        tables[-1] += " · [In-place serving](#in-place-requests) · [HIGGS](#higgs-dense-follow-up)"
        tables.extend(["", *prepared_summary(data)])
    for title, names in GROUPS:
        follow = names is FOLLOW
        tasks = data["followup" if follow else "main"]
        manual.extend([f"### {title}", "", "| Task | Fit / validation / test | Metric | TabRivet | Ramps | XGBoost | sklearn |",
                       "|---|---:|---|---:|---:|---:|---:|"])
        tables.extend(["", f"## {title}", "",
                       "| Task · metric | Engine | Score | Accuracy ↑ | Log loss ↓ | Fit s | Fit MiB | Serve MiB | 1 row µs | 64 rows µs |",
                       "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for name in names:
            task = tasks[name]
            metric, label = METRICS[task["primary"]], NAMES[name]
            sizes = [p["rows"] for p in task["partitions"].values()]
            rows = observations(task)
            by_engine = {row["engine"]: row for row in rows}
            if follow:
                previous = observations(data["main"][name])
                if name == "ecg":
                    rows.extend(previous[1:])
                    by_engine.update({r["engine"]: r for r in previous[1:]})
            if name in ("news", "imdb"):
                linear = "Logistic"
            else:
                linear = "Ridge"
            extra = list(direct_rows(direct[name])) if direct and not follow and name in direct else []
            chart.append(dict(name=name, label=label, follow=follow, metric=metric, sizes=sizes,
                              split=task["outer"], channels=task["input"]["width"],
                              positives=task["partitions"]["test"]["counts"][1] if task["classes"] == 2 else None,
                              ramps=task.get("ramp_input", {}).get("width"), linear=linear, rows=rows + extra))
            cells = [score(by_engine[e]["center"][0]) if e in by_engine else "—" for e in ENGINES]
            manual.append(f'| {label} | {" / ".join(f"{n:,}" for n in sizes)} | {metric} | '
                          + " | ".join(cells) + " |")
            for row in rows:
                engine = linear if row["engine"] == "linear" else ENGINES[row["engine"]]
                if row["flagged"]:
                    engine += " †"
                _, acc, loss, wall, fit, serve, size, load, first, *times = row["center"]
                task_label = label + (" · follow-up" if follow else "")
                cold.append(f"| {task_label} | {engine} | {size:,.2f} | {load:,.3f} | {first:,.3f} |")
                latency = [triple(t) for t in (times[:3], times[3:])]
                tables.append(f"| {label} · {metric} | {engine} | {detail(row)} | {score(acc)} | {score(loss)} "
                              f"| {wall:.3f} | {fit:.2f} | {serve:.2f} | {latency[0]} | {latency[1]} |")
        manual.append("")
    if direct:
        add_ranges(chart)
        tables.extend(["", *direct_table(direct), "", *higgs_table()])
    tables.extend(["", *pairs(data), "", *slices(data), "", *cold, "", "## Input preparation", "",
                   "Read, check, split and export seconds; for texts includes fitting TF-IDF.",
                   "Encoding adds the standalone CSV → float32 worker times across fit, validation and test.",
                   "Ramps only need a separate test export. Neural training fits its own preprocessing.",
                   "Matches count test feature hashes also seen in fit or validation, without targets.",
                   "Follow-up seconds are additional to original preparation. Matches refer to the original inputs.", "",
                   "| Task | Inputs → channels | Missing | Matches | Prepare s | Encode s | Ramps test s |",
                   "|---|---:|---:|---:|---:|---:|---:|"])
    for group in ("main", "followup"):
        for name, t in data[group].items():
            label = NAMES[name] + (" · follow-up" if group == "followup" else "")
            encoding = t["input"]["encoding"]
            enc = f'{sum(r["wall_s"] for r in encoding.values()):.3f}' if encoding else "—"
            ramps = f'{t["ramp_input"]["encoding"]["test"]["wall_s"]:.3f}' if "ramp_input" in t else "—"
            tables.append(f'| {label} | {t["features"]} → {t["input"]["width"]:,} | {t["missing"]:,} '
                          f'| {t["test_matching_outer_train"]:,} | {t["preparation_s"]:.3f} | {enc} | {ramps} |')
    tables.extend(["", *coverage(data)])
    return {DESIGN / "bench-atlas.json": json.dumps(chart, separators=(",", ":"), ensure_ascii=False,
                                                   allow_nan=False) + "\n",
            DESIGN / "bench-atlas.md": "\n".join(manual), HERE / "scores.md": "\n".join(tables) + "\n"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="regenerate the published tables and chart")
    parser.add_argument("--input", type=Path, help="alternate evidence from a replay")
    parser.add_argument("--output", type=Path, help="fresh directory for alternate tables and chart")
    args = parser.parse_args()
    if bool(args.input) != bool(args.output) or (args.write and args.input):
        parser.error("use --input and --output together, separately from --write")
    data = read(args.input or HERE / "results.json")
    validate(data)
    direct = None
    if args.output:
        args.output.mkdir(parents=True)
    else:
        direct = validate_companions(data)
        flags = [(name, r["engine"], r["probe"]["outside_tolerance"], r["probe"]["max_abs"])
                 for group in ("main", "followup") for name, task in data[group].items()
                 for r in task["runs"] if r["probe"]["outside_tolerance"]]
        check(flags == [("cover", "linear", 1, 2.250075340270996e-06)], "unexpected serving discrepancy")
    for path, content in render(data, direct).items():
        if args.output:
            (args.output / path.name).write_text(content, encoding="utf-8")
        elif args.write:
            path.write_text(content, encoding="utf-8")
        else:
            check(path.read_text(encoding="utf-8") == content, f"stale {path.name}")
    print("Bench Atlas tables and chart", "written" if args.write or args.output else "verified")
