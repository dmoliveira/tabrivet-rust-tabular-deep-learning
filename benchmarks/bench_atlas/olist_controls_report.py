"""Compare two arrival cutoffs per cohort, keeping the purchase windows fixed."""
import argparse
import json
import math
from statistics import mean

from atlas_paths import resolve
from compact_report import numbers
from evidence import HERE, check, read, sha, valid_sha, validate_task
from ieee_report import MODELS, rows, training
from olist_report import chart as queue_chart, validate_runs
from olist_wait_report import ARMS, first_run

LABELS = {"close": "At close", "fit": "Fit only", "valid": "Validation only", "both": "Both"}
PAIRS = (("close", "fit"), ("valid", "both"), ("close", "valid"), ("fit", "both"), ("close", "both"))
ENGINES = ("native", "tree")
FIRST = "6f9f4e427b7684c9518e854a590bcd572d8f660d516fff9d6c0133993201c60a"


def validate(data, *, published=False):
    both = first_run()
    path = HERE / "olist-controls.json"
    check(sha(path) == FIRST, "changed published controls")
    baseline = read(path)
    main = read(HERE / "results.json")
    check([*data, "both"] == list(LABELS), "missing or reordered control")
    workers = data["close"]["workers"]
    expected = {k: v for k, v in both["workers"].items() if k not in ("direct", "optimized")}
    check(set(workers) == set(expected) and all(map(valid_sha, workers.values()))
          and workers["previous"] != workers["cli"], "training workers")
    if published:
        check(workers == expected and data == baseline, "different published fits or workers")
    cells = dict(data, both=both)
    for wait, cell in data.items():
        check(cell["wait"] == wait and cell["workers"] == workers
              and cell["controls"] == sha(HERE / "olist-controls.md")
              and cell["reference"] == sha(HERE / "olist-wait.json")
              and all(cell[k] == both[k] for k in ("input", "protocol", "baseline", "main"))
              and list(cell["arms"]) == list(ARMS), "mixed inputs, controls or protocols")
        fit = "2018-04-26 18:04:31" if wait == "fit" else "2018-03-29 18:04:31"
        valid = "2018-07-18 10:33:46" if wait == "valid" else "2018-06-20 10:33:46"
        windows = cell["windows"]
        check(list(windows) == list(both["windows"]), "purchase cohorts")
        for part, ref in both["windows"].items():
            visible = ref["visible"] if part in ("test", wait) else ref["before"]
            excluded = [x - y for x, y in zip(ref["eventual"], visible, strict=True)]
            check(windows[part] == dict(ref, visible=visible, excluded=excluded), "changed label eligibility")
        embargo = sum(w["excluded"][0] for w in windows.values())
        for arm, task in cell["arms"].items():
            ref = both["arms"][arm]
            source = baseline[wait]["arms"][arm]
            validate_task("olist", task, main["catalogue"], full_schedule=True)
            validate_runs(task, ref["partitions"]["test"])
            check(task["partitions"] == source["partitions"]
                  and task["input"]["hashes"] == source["input"]["hashes"], "changed control inputs")
            check(task["outer"] == f"time: validation ≥ {fit}, test ≥ {valid}"
                  and task["exclusions"] == dict(ref["exclusions"], embargo=embargo)
                  and sum(p["rows"] for p in task["partitions"].values()) + sum(task["exclusions"].values()) == 99441
                  and all(task[k] == ref[k] for k in ("features", "classes", "missing", "primary"))
                  and task["input"]["width"] == ref["input"]["width"], "control split")
            costs = [*task["input"]["encoding"].values(), *(r["fit"] for r in task["runs"])]
            check(math.isfinite(task["preparation_s"])
                  and all(type(c["wall_s"]) in (float, int) and 0 < c["wall_s"] < math.inf
                          and type(c["peak_rss_bytes"]) is int and c["peak_rss_bytes"] > 0 for c in costs),
                  "preparation or training cost")
            for engine in MODELS:
                for r, original in zip(rows(task, engine), rows(source, engine), strict=True):
                    if engine == "native":
                        check(r["fit"]["recipe_sha256"] == original["fit"]["recipe_sha256"], "recipe drift")
                    if r["answers_sha256"] == original["answers_sha256"]:
                        check(r["metrics"] == original["metrics"] and r["review_hits"] == original["review_hits"],
                              "unchanged predictions, different scores")
            for part, p in task["partitions"].items():
                # Compare the entire raw partition, including ordered IDs and CSV, across
                # the two schedules using the same cutoff. Encoding depends on fit only.
                other = (both if part in ("test", wait) else data["close"])["arms"][arm]
                matching = cell["arms"]["original"]
                check(p == other["partitions"][part] and [p["rows"], p["counts"][1]] == windows[part]["visible"]
                      and p["ordered_ids_sha256"] == matching["partitions"][part]["ordered_ids_sha256"]
                      and task["input"]["hashes"][part + ".y"] == other["input"]["hashes"][part + ".y"]
                      == matching["input"]["hashes"][part + ".y"], "cohort rows, labels or features")
    for arm in ARMS:
        for left, right in PAIRS[2:4]:
            early, late = (cells[c]["arms"][arm] for c in (left, right))
            keep = ("fit.f32", "test.f32", "probe.f32")
            check(all(early["input"]["hashes"][k] == late["input"]["hashes"][k] for k in keep),
                  "validation affected fit or test encoding")
            check(rows(early, "linear")[0]["answers_sha256"] == rows(late, "linear")[0]["answers_sha256"],
                  "validation affected ridge")
            for engine in ENGINES:
                identity = "content_sha256" if engine == "native" else "model_sha256"
                for a, b in zip(rows(early, engine), rows(late, engine), strict=True):
                    if a["fit"]["selected"] == b["fit"]["selected"]:
                        check(a["fit"][identity] == b["fit"][identity] and a["answers_sha256"] == b["answers_sha256"],
                              "same checkpoint, different model or predictions")
    return cells


def contrasts(cells, arm, engine):
    """Fit effects at each validation cutoff, validation effects at each fit cutoff, and the joint change."""
    results = {}
    for a, b in PAIRS:
        before, after = (rows(cells[k]["arms"][arm], engine) for k in (a, b))
        shifts = [y["metrics"]["ap"] - x["metrics"]["ap"] for x, y in zip(before, after, strict=True)]
        wins = sum(v > 0 for v in shifts)
        results[a, b] = (shifts, wins, mean(shifts) > 0 and wins >= 2)
    return results


def overview(cells):
    yield "| Inputs | Model | At close | Fit only | Validation only | Both | Consistent gain |"
    yield "|---|---|---:|---:|---:|---:|---|"
    for arm, label in ARMS.items():
        for engine in ENGINES:
            ap = [mean(r["metrics"]["ap"] for r in rows(cells[k]["arms"][arm], engine)) for k in LABELS]
            gains = [g for _, _, g in contrasts(cells, arm, engine).values()]
            kept = [name for name, ok in (("Fit", all(gains[:2])), ("Validation", all(gains[2:4]))) if ok]
            scores = " | ".join(f"{x:.5f}" for x in ap)
            yield f"| {label} | {MODELS[engine]} | {scores} | {', '.join(kept) or 'Neither'} |"


def chart(cells):
    # Only Both has paired deployment timings. Compare outcomes across schedules.
    views = {name: queue_chart(dict(arms=cells[k]["arms"], trials={})) for k, name in LABELS.items()}
    recipes = {label: {name: v["series"][label] for name, v in views.items()} for label in ARMS.values()}
    return dict(recipes=recipes, **{k: views["Both"][k] for k in ("total", "budget", "positives")})


def report(cells, *, published=False):
    yield "# Olist · did extra labels help training or checkpoint selection?"
    yield ""
    yield "[Protocol](olist-controls.md) · [Three controls](olist-controls.json) · [Both waits](olist-wait.json) · [Replay](README.md#hold-purchases-fixed)"
    yield ""
    if published:
        yield "**Neither wait consistently improved average precision (AP).** With the same"
        yield "Route inputs, waiting for training labels reversed the winner on every seed."
        yield "TabRivet barely moved. XGBoost lost about 0.0225 AP. With the Original"
        yield "inputs, XGBoost led under every schedule."
        yield ""
    else:
        reference = read(HERE / "olist-controls.json")
        changed = []
        for key, cell in reference.items():
            for arm, task in cell["arms"].items():
                for engine, model in MODELS.items():
                    current = rows(cells[key]["arms"][arm], engine)
                    for old, new in zip(rows(task, engine), current, strict=True):
                        if old["answers_sha256"] != new["answers_sha256"]:
                            changed.append(f'{LABELS[key]} / {ARMS[arm]} / {model} {new["seed"] or ""}'.strip())
        yield "Both uses the retained 14 fits. Replayed predictions that differ from the first run: " + (
            ", ".join(changed) or "none") + "."
        yield ""
    yield "Keep the same 66,248 fit purchases, 11,762 validation purchases and"
    yield "9,695 labeled test orders. Drop purchases in both four-week gaps."
    yield "Only the last eligible delivery time changes. This differs from the"
    yield "[earlier comparison](olist-wait-scores.md), which moved the purchase dates too."
    yield ""
    yield "| Wait four weeks for… | At close: late / observed | After waiting | Added late / added labels |"
    yield "|---|---:|---:|---:|"
    for part, name in (("fit", "Fit"), ("valid", "Validation")):
        a, b = (cells[k]["windows"][part]["visible"] for k in ("close", "both"))
        yield f"| {name} | {a[1]:,} / {a[0]:,} | {b[1]:,} / {b[0]:,} | {b[1]-a[1]:,} / {b[0]-a[0]:,} |"
    yield ""
    yield "## Average precision ↑"
    yield ""
    yield "Means over seeds 42 / 7 / 123. **Fit only** waits for training outcomes"
    yield "but stops counting validation outcomes at purchase close. **Validation only**"
    yield "does the reverse. A consistent gain requires a higher mean and at least two"
    yield "paired wins at each setting of the other cutoff. One previously evaluated"
    yield "test period, no selection on these results."
    yield ""
    yield from overview(cells)
    yield ""
    yield "Waiting for training labels also changes sample size, preprocessing,"
    yield "row shuffling and the number of updates. Waiting for validation labels"
    yield "changes which examples decide early stopping and checkpoint choice."
    yield ""
    if published:
        yield "The earlier XGBoost gain from 0.07244 to 0.10982 on Original combined two"
        yield "changes. Moving the purchase windows and setting aside both gaps gave"
        yield "0.13118 at close. Waiting for both sets of labels then **reduced** AP by"
        yield "0.02136. These measurements describe one period, not a rule to drop late labels."
        yield ""
    yield "## Paired changes in AP"
    yield ""
    yield "Right minus left. Tied test scores enter AP together. A zero counts as no win."
    yield ""
    yield "| Inputs | Model | Change | Δ by seed ↑ | Mean Δ | Wins | Gain? |"
    yield "|---|---|---|---:|---:|---:|---|"
    for arm, label in ARMS.items():
        for engine in ENGINES:
            for (a, b), (changes, wins, gain) in contrasts(cells, arm, engine).items():
                scores = " / ".join(f"{n:+.5f}" for n in changes)
                yield (f"| {label} | {MODELS[engine]} | {LABELS[a]} → {LABELS[b]} | {scores} | "
                       f"{mean(changes):+.5f} | {wins}/3 | {'Yes' if gain else 'No'} |")
    yield ""
    yield "## Checkpoints and late orders found"
    yield ""
    yield "Earliest minimum validation log loss, by epoch or tree round. Review the top"
    yield "96 orders by score, breaking ties by test order. There are 510 late orders."
    yield "Ridge uses one fit per cell, without validation."
    yield ""
    unchanged = sum(x["fit"]["selected"] == y["fit"]["selected"] for a, b in PAIRS[2:4]
                    for arm in ARMS for engine in ENGINES
                    for x, y in zip(rows(cells[a]["arms"][arm], engine),
                                    rows(cells[b]["arms"][arm], engine), strict=True))
    yield f"Changing only validation left **{unchanged} of 24** checkpoint choices unchanged."
    yield "Every unchanged checkpoint gave identical models and test scores. Ridge predictions also"
    yield "matched in all four validation comparisons."
    yield ""
    if published:
        yield "The review queue tells a different story from AP. On Route, waiting for"
        yield "training labels raised TabRivet’s mean hits from **11.3 to 13.3** and"
        yield "lowered XGBoost’s from **8.3 to 4.7**, under either validation cutoff."
        yield ""
    yield "| Inputs | Wait for | Model | Epoch or round | Hits by seed ↑ | Mean hits ↑ |"
    yield "|---|---|---|---:|---:|---:|"
    for arm, label in ARMS.items():
        for k, name in LABELS.items():
            for engine, model in MODELS.items():
                runs = rows(cells[k]["arms"][arm], engine)
                points = [r["fit"]["selected"] for r in runs if "selected" in r["fit"]]
                hits = [r["review_hits"] for r in runs]
                yield (f"| {label} | {name} | {model} | {numbers(points, 0) or '—'} | "
                       f"{numbers(hits, 0)} | {mean(hits):.1f} |")
    yield ""
    yield "## All 56 fits"
    yield ""
    yield "42 new fits and 14 retained. AP spread is population SD. Other scores are"
    yield "means. Fit wall and trainer peak RSS are medians. Rust reads CSV and writes"
    yield "checkpoints. XGBoost and ridge read encoded matrices. Ridge produces margins."
    if published:
        yield "Both ran earlier on a busier host. Compare fit times within a schedule only."
    yield "See [paired serving](olist-wait-scores.md#paired-serving) for Both."
    yield ""
    yield "| Inputs · wait for | Model | AP by seed ↑ | Mean ± SD | ROC-AUC ↑ | Accuracy ↑ | Log loss ↓ | Fit s | Fit MiB |"
    yield "|---|---|---:|---:|---:|---:|---:|---:|---:|"
    for k, name in LABELS.items():
        yield from training(cells[k]["arms"], {a: f"{label} · {name}" for a, label in ARMS.items()}, "ap")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--input", type=resolve, help="print a private replay")
    mode.add_argument("--write", action="store_true")
    args = cli.parse_args()
    source = args.input or HERE / "olist-controls.json"
    cells = validate(read(source), published=not args.input)
    text = "\n".join(report(cells, published=not args.input)) + "\n"
    if args.input:
        print(text, end="")
    else:
        files = {HERE / "olist-controls-scores.md": text,
                 HERE.parents[1] / "design/bench-olist-controls.json":
                 json.dumps(chart(cells), allow_nan=False, separators=(",", ":")) + "\n"}
        for path, output in files.items():
            if args.write:
                path.write_text(output, encoding="utf-8")
            else:
                check(path.read_text(encoding="utf-8") == output, f"stale {path.name}")
        print("Olist: fixed purchases, two cutoffs, 42 new fits and 14 retained fits verified")
