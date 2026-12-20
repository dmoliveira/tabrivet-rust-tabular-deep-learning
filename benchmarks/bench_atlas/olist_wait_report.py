"""Check and display the held-out Olist results with a four-week observation period."""
import argparse
import json
import math
from statistics import mean

from compact_report import numbers
from evidence import HERE, check, read, sha, valid_sha, validate_task
from ieee_report import MODELS, preparation, review, rows, serving, training, validate_pairs
from olist_report import chart as delivery_chart, check_replay, validate_runs

ARMS = {"original": "Original", "route": "Route"}


def first_run(name="olist-wait"):
    """The collection receipt pins every encoded matrix, score file and process summary."""
    path = HERE / f"{name}.json"
    receipt = read(HERE / f"{name}-receipt.json")
    check(set(receipt) == {"study", "timings_sha256"} and sha(path) == receipt["study"]
          and valid_sha(receipt["timings_sha256"]) and receipt["timings_sha256"] != receipt["study"],
          "first run changed")
    return read(path)


def validate(data, main, *, published=False):
    reference = first_run()
    if published:
        check(data == reference, "changed published aggregate")
    validate_schedule(data, main, published=published)
    for key, task in data["arms"].items():
        same = reference["arms"][key]
        check_replay(task, same)
        check(task["partitions"] == same["partitions"] and task["input"]["hashes"] == same["input"]["hashes"]
              and task["input"]["width"] == same["input"]["width"], "changed split or encoded inputs")


def validate_schedule(data, main, *, published=False):
    """Shared checks for scalar and ramp models on the same four-week windows."""
    base = read(HERE / "olist.json")
    check(data["protocol"] == sha(HERE / "olist-wait.md") and data["baseline"] == sha(HERE / "olist.json")
          and data["main"] == base["main"] == sha(HERE / "results.json")
          and data["library"] == base["library"] and data["header"] == base["header"], "protocol or runtime")
    workers = data["workers"]
    check(set(workers) == {*base["workers"], "auditor"} and all(map(valid_sha, workers.values()))
          and workers["original"] != workers["optimized"] and workers["cli"] != workers["previous"],
          "worker identities")
    if published:
        check(all(workers[k] == v for k, v in base["workers"].items() if k != "direct")
              and workers["auditor"] == read(HERE / "label-audit.json")["cli"], "published workers")
    windows = data["windows"]
    check(data["input"] == dict(rows=87955, sha256="c44c11aad7e8e5304a16e9da07435c785a060394aa9dc628e4b580e6c3ddbc0d")
          and list(windows) == ["fit", "valid", "test"] and list(data["arms"]) == list(data["trials"]) == list(ARMS),
          "cohorts or schedules")
    # Independent counts by purchase time in the pinned archive, excluding the two gaps.
    cohorts = {"fit": (66248, [63937, 5061], [60148, 3546], [63661, 4804]),
               "valid": (11762, [11577, 533], [9517, 439], [11543, 505]),
               "test": (9945, [9695, 510], None, [9695, 510])}
    for key, (purchases, eventual, before, visible) in cohorts.items():
        w = windows[key]
        check(w["eventual"] == eventual and w.get("before") == before and w["visible"] == visible
              and type(w["unobserved"]) is int and w["unobserved"] + eventual[0] == purchases, "purchase accounting")
        n, positives = w["visible"]
        check(all(type(v) is int for part in w.values() if isinstance(part, list) for v in part)
              and w["excluded"] == [eventual[0] - n, eventual[1] - positives]
              and 0 < positives <= eventual[1] and 0 < n - positives <= eventual[0] - eventual[1], "visible labels")
        if before:
            check(before[1] <= positives and before[0] - before[1] <= n - positives, "non-monotone coverage")
    gaps = data["arms"]["original"]["exclusions"]
    check(gaps == dict(fit_gap=6434, valid_gap=5052, unobserved=sum(w["unobserved"] for w in windows.values()),
                       embargo=sum(w["excluded"][0] for w in windows.values())), "exclusions")
    first = data["arms"]["original"]
    for key, task in data["arms"].items():
        ref = base["arms"][key]
        validate_task("olist", task, main["catalogue"], full_schedule=True)
        inputs = task["input"]["hashes"]
        check(task["outer"] == "time: validation ≥ 2018-04-26 18:04:31, test ≥ 2018-07-18 10:33:46"
              and task["exclusions"] == gaps and task["primary"] == "ap" and task["classes"] == 2
              and task["features"] == ref["features"] and task["missing"] == 0
              and task["partitions"]["test"] == ref["partitions"]["test"]
              and inputs["test.y"] == ref["input"]["hashes"]["test.y"], "schedule, recipe or test drift")
        for part, p in task["partitions"].items():
            check([p["rows"], p["counts"][1]] == windows[part]["visible"]
                  and p["ordered_ids_sha256"] == first["partitions"][part]["ordered_ids_sha256"]
                  and inputs[f"{part}.y"] == first["input"]["hashes"][f"{part}.y"], "label or ordinal drift")
        costs = [*task["input"]["encoding"].values(), *(r["fit"] for r in task["runs"])]
        check(type(task["preparation_s"]) in (int, float) and math.isfinite(task["preparation_s"])
              and all(type(c["wall_s"]) in (float, int) and 0 < c["wall_s"] < math.inf
                      and type(c["peak_rss_bytes"]) is int and c["peak_rss_bytes"] > 0 for c in costs)
              and sum(p["rows"] for p in task["partitions"].values()) + sum(gaps.values()) == 99441,
              "fit costs or split accounting")
        validate_runs(task, ref["partitions"]["test"])
    validate_pairs(data)


def decisions(data, base):
    def compare(key, engine, reference, other):
        a, b = rows(data["arms"][key], engine), rows(reference, other)
        deltas = [x["metrics"]["ap"] - y["metrics"]["ap"] for x, y in zip(a, b, strict=True)]
        wins = sum(d > 0 for d in deltas)
        return deltas, wins, mean(deltas) > 0 and wins >= 2

    for key, label in ARMS.items():
        for engine in ("native", "tree"):
            name = f"{label} {MODELS[engine]}"
            yield name, f"Published {name}", *compare(key, engine, base["arms"][key], engine)
        for name, ref in ((f"Wait · {label} XGBoost", data["arms"][key]),
                          ("Published Original XGBoost", base["arms"]["original"])):
            yield f"{label} TabRivet", name, *compare(key, "native", ref, "tree")


def chart(data, reference=None, labels=("published", "four weeks")):
    base = delivery_chart(reference if reference is not None else read(HERE / "olist.json"))
    queue = delivery_chart(data)
    series = {}
    for label in ARMS.values():
        # Do not put earlier clocks in a comparison with new measurements.
        series[f"{label} · {labels[0]}"] = {
            engine: {m: v for m, v in scores.items() if m in ("hits", "auc", "ap", "accuracy", "log_loss")}
            for engine, scores in base["series"][label].items()
        }
        series[f"{label} · {labels[1]}"] = queue["series"][label]
    return dict(queue, series=series)


def report(data, *, published=False):
    base = read(HERE / "olist.json")
    arms = data["arms"]
    yield "# Olist · does waiting for labels improve ranking?"
    yield ""
    yield "[Schedule](olist-wait.md) · [Results](olist-wait.json) · [Replay](README.md#leave-four-weeks-for-deliveries)"
    yield ""
    if published:
        yield "TabRivet and XGBoost improved average precision (AP) on both input sets."
        yield "With Route inputs, TabRivet beat XGBoost on all three seeds. With Original"
        yield "inputs, **XGBoost reached 0.10982**, widening its lead over Route TabRivet"
        yield "(0.06665). At 96 reviews, Route TabRivet caught 13.3 late orders on average,"
        yield "the most in the new schedule but the same as before. The earlier Route"
        yield "ridge control caught 14."
        yield ""
    else:
        reference = first_run()
        changed = []
        for key, task in arms.items():
            for engine, name in MODELS.items():
                original = rows(reference["arms"][key], engine)
                for old, new in zip(original, rows(task, engine), strict=True):
                    if old["answers_sha256"] != new["answers_sha256"]:
                        changed.append(f'{ARMS[key]} {name} {new["seed"] or ""}'.strip())
        yield "Test predictions differ from the first run: " + (", ".join(changed) or "none") + "."
        yield ""
    yield "This is an exploratory comparison on the same 9,695 previously scored"
    yield "orders. A delivery counts as late if it arrived after the promised day."
    yield "The new schedule also changes the training sample and the validation"
    yield "dates. Only the coverage comparison below holds purchase dates fixed."
    yield ""
    yield "## What did four extra weeks reveal?"
    yield ""
    yield "For each set of purchases, count observed deliveries just before the"
    yield "purchase window closed and again 28 days later. Percentages divide by"
    yield "the final count in that row. The final column is retrospective."
    yield ""
    yield "| Purchases | Outcome | At close | Four weeks later | All observed |"
    yield "|---|---|---:|---:|---:|"
    for key, label in (("fit", "Fit"), ("valid", "Validation")):
        w = data["windows"][key]
        for i, outcome in enumerate(("All deliveries", "Late deliveries")):
            total = w["eventual"][i]
            early, late = (w[k][i] for k in ("before", "visible"))
            yield (f"| {label} | {outcome} | {early:,} ({early/total:.2%}) | "
                   f"{late:,} ({late/total:.2%}) | {total:,} |")
    yield ""
    yield "Start with 99,441 purchases. Set aside the 6,434 and 5,052 purchases"
    yield "in the two gaps before checking any outcomes. Of the remaining 87,955,"
    yield "2,746 had no observed delivery. Another 310 arrived too late to be used."
    yield ""
    yield "| Window | Published late / labels | With wait | Change in observed late rate |"
    yield "|---|---:|---:|---:|"
    for k, label in (("fit", "Fit"), ("valid", "Validation"), ("test", "Test")):
        old = base["windows"][k]
        n, late = data["windows"][k]["visible"]
        yield (f'| {label} | {old["late"]:,} / {old["visible"]:,} | {late:,} / {n:,} | '
               f'{old["late"]/old["visible"]:.2%} → {late/n:.2%} |')
    yield ""
    yield "Moving validation purchases four weeks earlier changed the visible"
    yield "late count from 34 to 439. Waiting another four weeks for outcomes"
    yield "revealed 66 more, bringing that count to 505."
    yield ""
    yield "## Test quality and fit cost"
    yield ""
    yield "14 new fits. AP groups tied scores. Seed order 42 / 7 / 123. AP spread"
    yield "is population SD across fits on one test period. Other scores are means."
    yield "Ridge produces margins. Fit time and peak RSS are medians. TabRivet reads"
    yield "CSV and saves checkpoints; controls read encoded inputs."
    if published:
        yield "The two recipes trained concurrently on a busy shared host."
    yield ""
    yield "| Inputs | Model | AP by seed ↑ | Mean ± SD | ROC-AUC ↑ | Accuracy ↑ | Log loss ↓ | Fit s | Fit MiB |"
    yield "|---|---|---:|---:|---:|---:|---:|---:|---:|"
    yield from training(arms, ARMS, "ap")
    yield ""
    yield "Constant scores give AP 0.05260. Predicting on time for every order already gives 94.74% accuracy."
    yield ""
    yield "### Checkpoints"
    yield ""
    yield "Take the first minimum validation log loss. Epochs for Rust, rounds for XGBoost."
    yield ""
    yield "| Inputs | Model | Published | With wait |"
    yield "|---|---|---:|---:|"
    for key, label in ARMS.items():
        for engine in ("native", "tree"):
            selected = [numbers([r["fit"]["selected"] for r in rows(a[key], engine)], 0)
                        for a in (base["arms"], arms)]
            yield f"| {label} | {MODELS[engine]} | {selected[0]} | {selected[1]} |"
    yield ""
    yield "### Paired AP changes"
    yield ""
    yield "Subtract the reference AP from the four-week candidate. A gain requires"
    yield "a higher mean and at least two seed wins. Published means the earlier"
    yield "[schedule without the two gaps](olist-scores.md)."
    yield ""
    yield "| Four-week candidate | Reference | Δ AP by seed ↑ | Mean Δ | Wins | Gain? |"
    yield "|---|---|---:|---:|---:|---|"
    for name, ref, deltas, wins, gain in decisions(data, base):
        changes = " / ".join(f"{d:+.5f}" for d in deltas)
        yield f"| {name} | {ref} | {changes} | {mean(deltas):+.5f} | {wins}/3 | {'Yes' if gain else 'No'} |"
    yield ""
    yield "## Review 96 orders"
    yield ""
    yield "Take the highest scores, breaking ties by test order. Recall divides hits"
    yield "by 510 late orders. Precision divides by the 96 reviews."
    yield ""
    yield from review(arms, ARMS, ARMS)
    yield ""
    yield from serving(data, ARMS, published)
    yield ""
    if published:
        yield "Other builds were running on the host. We kept the first measurements."
        yield "Rust had lower Route batch p95 on seeds 42 and 7 but **higher on seed"
        yield "123** (327.42 vs 318.90 µs). Compare within these pairs only."
        yield ""
    yield "## Preparation"
    yield ""
    yield "Preparation includes the archive, gap and outcome checks, Rust label audit"
    yield "and CSV export. Matches count test feature hashes seen in fit or validation."
    yield ""
    yield from preparation(arms, ARMS)
    if published:
        yield ""
        yield "Two Route test orders had the same inputs as earlier validation orders."
        yield "All were on time. Neither recipe had a test feature match in the fit set."
        yield "The split uses distinct purchase records even when their features coincide."


if __name__ == "__main__":
    from atlas_paths import resolve

    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--input", type=resolve, help="print a private replay")
    mode.add_argument("--write", action="store_true")
    args = cli.parse_args()
    data = read(args.input or HERE / "olist-wait.json")
    validate(data, read(HERE / "results.json"), published=not args.input)
    text = "\n".join(report(data, published=not args.input)) + "\n"
    if args.input:
        print(text, end="")
    else:
        files = {HERE / "olist-wait-scores.md": text, HERE.parents[1] / "design/bench-olist-wait.json":
                 json.dumps(chart(data), allow_nan=False, separators=(",", ":")) + "\n"}
        for path, output in files.items():
            if args.write:
                path.write_text(output, encoding="utf-8")
            else:
                check(path.read_text(encoding="utf-8") == output, f"stale {path.name}")
        print("Olist wait: two observation gaps, 14 fits and 48 paired serving processes verified")
