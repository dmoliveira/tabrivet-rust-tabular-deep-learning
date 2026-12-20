"""Compare numeric ramps with the same four-week Olist cohorts and scalar controls."""
import argparse
import json
from statistics import mean

from atlas_paths import resolve
from compact_report import numbers
from evidence import HERE, check, read, sha
from ieee_report import MODELS, costs, preparation, review, rows, serving, training
from olist_report import check_replay
from olist_wait_report import ARMS, chart as comparison_chart, first_run, validate_schedule

FEATURES = {
    "original": "month weekday day hour promised_days items price freight".split(),
    "route": "weekday hour promised_days weekdays items price freight sellers freight_share local near".split(),
}


def validate(data, main, *, published=False):
    reference = first_run("olist-ramps")
    if published:
        check(data == reference, "changed published ramps")
    scalar = first_run()
    check(data["ramps"] == sha(HERE / "olist-ramps.md") and data["reference"] == sha(HERE / "olist-wait.json")
          and data["input"] == scalar["input"] and data["windows"] == scalar["windows"], "ramp protocol or dates")
    validate_schedule(data, main, published=published)
    for key, task in data["arms"].items():
        base, old = scalar["arms"][key], reference["arms"][key]
        check(task["ramps"] == old["ramps"] and task["input"]["hashes"] == old["input"]["hashes"],
              "changed ramp encoding")
        check_replay(task, old)
        widths, clipped = task["ramps"]["widths"], task["ramps"]["clipped"]
        check(list(widths) == FEATURES[key] and all(type(w) is int and 1 <= w <= 16 for w in widths.values())
              and task["input"]["width"] == base["input"]["width"] + sum(widths.values()) - len(widths)
              and list(clipped) == list(task["partitions"]) and clipped["fit"]["rows"] == 0, "ramp layout")
        check(task["partitions"] == base["partitions"]
              and all(task[k] == base[k] for k in ("test_matching_outer_train", "validation_matching_fit"))
              and set(task["input"]["hashes"]) == set(base["input"]["hashes"]), "changed raw data")
        for part, p in task["partitions"].items():
            count, columns = clipped[part]["rows"], clipped[part]["columns"]
            check(type(count) is int and 0 <= count <= p["rows"] and list(columns) == FEATURES[key]
                  and all(len(c) == 2 and all(type(n) is int and n >= 0 for n in c) and sum(c) <= count
                          for c in columns.values()) and count <= sum(map(sum, columns.values())), "clip counts")
            check(task["input"]["hashes"][part + ".y"] == base["input"]["hashes"][part + ".y"]
                  and task["input"]["hashes"][part + ".f32"] != base["input"]["hashes"][part + ".f32"],
                  "wrong target or encoding")


def decisions(data, scalar, key):
    """Each comparison is within a seed. Original scalar trees are one reference, not two."""
    ramp, base = data["arms"][key], scalar["arms"][key]
    comparisons = [
        ("native", base, "native", "Scalar TabRivet"),
        ("native", ramp, "tree", "Ramp XGBoost"),
        ("native", base, "tree", "Scalar XGBoost"),
        ("tree", base, "tree", "Scalar XGBoost"),
    ]
    if key != "original":
        comparisons.append(("native", scalar["arms"]["original"], "tree", "Original scalar XGBoost"))
    for engine, other, ref, label in comparisons:
        pairs = zip(rows(ramp, engine), rows(other, ref), strict=True)
        delta = [a["metrics"]["ap"] - b["metrics"]["ap"] for a, b in pairs]
        wins = sum(d > 0 for d in delta)
        yield engine, label, delta, wins, mean(delta) > 0 and wins >= 2


def chart(data):
    return comparison_chart(data, first_run(), ("scalar", "ramps"))


def report(data, *, published=False):
    scalar = first_run()
    arms = data["arms"]
    yield "# Olist · do numeric ramps help?"
    yield ""
    yield "[Protocol](olist-ramps.md) · [Ramp results](olist-ramps.json) · [Scalar reference](olist-wait-scores.md) · [Replay](README.md#try-numeric-ramps-on-olist)"
    yield ""
    if published:
        yield "**Keep scalar inputs for TabRivet here.** Ramps lowered average precision"
        yield "(AP) on all six seed comparisons. Original scalar XGBoost still led at"
        yield "0.10982. For a queue of 96 reviews, Route ridge with ramps found the"
        yield "most late orders (16). It is a single deterministic fit."
    else:
        reference = first_run("olist-ramps")
        changed = []
        for key, task in arms.items():
            for engine, name in MODELS.items():
                before = rows(reference["arms"][key], engine)
                for a, b in zip(before, rows(task, engine), strict=True):
                    if a["answers_sha256"] != b["answers_sha256"]:
                        changed.append(f'{ARMS[key]} {name} {b["seed"] or ""}'.strip())
        yield "Test predictions differ from the first ramp run: " + (", ".join(changed) or "none") + "."
    yield ""
    yield "We held purchase dates, both four-week waits and raw inputs fixed."
    yield "Fit / validation / test: 63,661 / 11,543 / 9,695 orders. Only the numeric"
    yield "encoding changes. All three engines use the same Rust transformation."
    yield "The 510 late orders arrived after the promised calendar day. This test"
    yield "period was already known. A constant score gives AP 0.05260. Predicting"
    yield "every order on time gives 94.74% accuracy."
    yield ""
    yield "## Test quality and training"
    yield ""
    yield "Seeds 42 / 7 / 123. AP includes complete score ties. We show mean AP ±"
    yield "population SD, then mean scores. Ridge returns margins. Fit time and"
    yield "trainer peak RSS are medians. Rust reads CSV and saves checkpoints;"
    yield "the other engines read encoded matrices. Scalar timings came from a"
    yield "separate run. Compare costs within the ramp run only."
    if published:
        yield "The two input sets trained concurrently on a shared host."
    yield ""
    yield "| Inputs | Model | AP by seed ↑ | Mean ± SD | ROC-AUC ↑ | Accuracy ↑ | Log loss ↓ | Fit s | Fit MiB |"
    yield "|---|---|---:|---:|---:|---:|---:|---:|---:|"
    for label, study in (("scalar", scalar), ("ramps", data)):
        yield from training(study["arms"], {k: f"{v} · {label}" for k, v in ARMS.items()}, "ap")
    yield ""
    yield "First minimum validation log loss. Epochs for TabRivet and rounds for XGBoost."
    yield ""
    yield "| Inputs | Model | Scalar | Ramps |"
    yield "|---|---|---:|---:|"
    for key, label in ARMS.items():
        for engine in ("native", "tree"):
            points = [numbers([r["fit"]["selected"] for r in rows(s["arms"][key], engine)], 0)
                      for s in (scalar, data)]
            yield f"| {label} | {MODELS[engine]} | {points[0]} | {points[1]} |"
    yield ""
    yield "## Did the gap close?"
    yield ""
    yield "Subtract reference AP from ramp AP at each seed. A gain requires a"
    yield "higher mean and at least two wins. TabRivet must clear every reference"
    yield "for that input set, including the Original scalar trees."
    yield ""
    yield "| Inputs | Ramp model | Reference | Δ AP by seed ↑ | Mean Δ | Wins | Gain? |"
    yield "|---|---|---|---:|---:|---:|---|"
    closed = []
    for key, label in ARMS.items():
        comparisons = list(decisions(data, scalar, key))
        passed = all(gain for engine, *_, gain in comparisons if engine == "native")
        closed.append(f"{label}: {'yes' if passed else 'no'}")
        for engine, ref, delta, wins, gain in comparisons:
            changes = " / ".join(f"{d:+.5f}" for d in delta)
            yield (f"| {label} | {MODELS[engine]} | {ref} | {changes} | {mean(delta):+.5f} | "
                   f"{wins}/3 | {'Yes' if gain else 'No'} |")
    yield ""
    yield "**Did TabRivet close the gap?** " + ". ".join(closed) + "."
    yield ""
    yield "## Review the top 96 with ramps"
    yield ""
    yield "Rank by score, breaking ties by test order. Recall divides by 510 late"
    yield "orders and precision by 96 reviews. [Compare scalar queues](olist-wait-scores.md#review-96-orders)."
    yield ""
    yield from review(arms, ARMS, ARMS)
    yield ""
    yield from serving(data, ARMS, published)
    yield ""
    yield "For a consistent cost advantage, Rust must have a lower median than"
    yield "in-place XGBoost on every seed. Counts below use unrounded medians."
    yield ""
    yield "| Inputs | Lower 1-row p95 | Lower 64-row p95 | Lower peak RSS |"
    yield "|---|---:|---:|---:|"
    for key, trials in data["trials"].items():
        native, trees = (costs(trials, e) for e in ("native", "tree"))
        wins = [sum(x < y for x, y in zip(native[m], trees[m], strict=True)) for m in ("single", "batch", "rss")]
        yield f"| {ARMS[key]} | {wins[0]}/3 | {wins[1]}/3 | {wins[2]}/3 |"
    yield ""
    yield "## How many values were clipped?"
    yield ""
    yield "Prepare includes archive checks, the delayed-label audit and CSV export."
    yield "Encode covers all three CSV-to-float32 exports. Matches count test inputs"
    yield "seen in fit or validation, excluding the target."
    yield ""
    yield from preparation(arms, ARMS)
    yield ""
    yield "Request 16 ramps per numeric feature. Repeated training quantiles merge."
    yield "NumPy independently reconstructed the saved knots and every float32 ramp."
    yield "The range counts below are a **post-hoc diagnostic**. Values strictly"
    yield "outside the training range share an endpoint with other inputs. This"
    yield "does not isolate a cause of the AP changes."
    yield ""
    yield "| Inputs | Channels: scalar → ramps | Rows clipped: fit / validation / test | Test cells clipped |"
    yield "|---|---:|---:|---:|"
    for key, task in arms.items():
        clip = task["ramps"]["clipped"]
        affected = " / ".join(f'{p["rows"]:,}' for p in clip.values())
        count = sum(map(sum, clip["test"]["columns"].values()))
        before = scalar["arms"][key]["input"]["width"]
        yield f'| {ARMS[key]} | {before} → {task["input"]["width"]} | {affected} | {count:,} |'
    yield ""
    yield "| Inputs | Number | Fitted ramps | Test below minimum | Test above maximum |"
    yield "|---|---|---:|---:|---:|"
    for key, task in arms.items():
        for col, width in task["ramps"]["widths"].items():
            low, high = task["ramps"]["clipped"]["test"]["columns"][col]
            yield f"| {ARMS[key]} | `{col}` | {width} | {low:,} | {high:,} |"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--input", type=resolve, help="print a private replay")
    mode.add_argument("--write", action="store_true")
    args = cli.parse_args()
    data = read(args.input or HERE / "olist-ramps.json")
    validate(data, read(HERE / "results.json"), published=not args.input)
    text = "\n".join(report(data, published=not args.input)) + "\n"
    if args.input:
        print(text, end="")
    else:
        files = {HERE / "olist-ramps-scores.md": text, HERE.parents[1] / "design/bench-olist-ramps.json":
                 json.dumps(chart(data), allow_nan=False, separators=(",", ":")) + "\n"}
        for path, output in files.items():
            if args.write:
                path.write_text(output, encoding="utf-8")
            else:
                check(path.read_text(encoding="utf-8") == output, f"stale {path.name}")
        print("Olist ramps: 14 fits, 19 numeric features, 48 paired serving processes verified")
