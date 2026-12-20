"""Check Olist cutoffs, paired model comparisons and review budgets offline."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

from evidence import HERE, SEEDS, check, read, sha, valid_sha, validate_task
from ieee_report import MODELS, chart as queue_chart, preparation, review, rows, serving, training, validate_pairs

ARMS = {"original": "Original", "route": "Route", "history": "Prior deliveries"}
SLICES = {"single": "One seller", "multiple": "Multiple sellers", "none": "No prior delivery",
          "few": "1–9 prior deliveries", "many": "10+ prior deliveries"}


def validate_windows(data, base):
    windows = data["windows"]
    parts = base["partitions"]
    check(list(windows) == list(parts), "purchase windows")
    for key, w in windows.items():
        check(set(w) == {"visible", "late", "excluded", "excluded_late", "overdue"}
              and all(type(v) is int for v in w.values())
              and (w["visible"], w["late"]) == (parts[key]["rows"], parts[key]["counts"][1])
              and 0 <= w["overdue"] <= w["excluded_late"] <= w["excluded"], "cutoff counts")
    check(windows["test"]["excluded"] == 0 and
          sum(w["excluded"] for w in windows.values()) == base["exclusions"]["embargo"]
          and sum(w["visible"] + w["excluded"] for w in windows.values())
          + base["exclusions"]["unobserved"] == 99441, "purchase accounting")
    prior = data["prior"]
    check(prior["purchases"] == sum(p["rows"] for p in parts.values())
          and prior["deliveries"] == parts["fit"]["rows"]
          and len(prior["keys"]) == 3
          and all(type(n) is int and 0 < n <= prior["deliveries"] for n in prior["keys"])
          and 0 < prior["wall_s"] < math.inf and prior["peak_rss_bytes"] > 0
          and all(valid_sha(prior[k]) for k in ("inputs", "outputs", "worker")), "history pass")
    for part, missing in zip(parts.values(), prior["no_prior"], strict=True):
        check(len(missing) == 3 and all(type(n) is int and 0 <= n <= part["rows"] for n in missing),
              "history coverage")


def validate(data, main, *, published=False):
    api = read(HERE / "direct.json")
    check(data["main"] == sha(HERE / "results.json") and data["protocol"] == sha(HERE / "olist.md")
          and data["library"] == api["libraries"]["3.4.1"] and data["header"] == api["header_sha256"],
          "protocol or runtime drift")
    workers = data["workers"]
    check(set(workers) == {"original", "dmatrix", "cli", "previous", "optimized", "direct"}
          and all(map(valid_sha, workers.values())) and workers["original"] != workers["optimized"]
          and workers["cli"] != workers["previous"], "worker identity")
    if published:
        pins = read(HERE / "ieee.json")["workers"]
        check(all(workers[k] == pins[k] for k in workers if k != "direct"), "different Rust workers")
    base = main["main"]["olist"]
    validate_windows(data, base)
    check(list(data["arms"]) == list(ARMS) and list(data["trials"]) == ["route", "history"], "recipes")
    first = data["arms"]["original"]
    check(first["partitions"] == base["partitions"] and first["input"]["hashes"] == base["input"]["hashes"]
          and [{k: v for k, v in r.items() if k != "review_hits"} for r in first["runs"][:3]] == base["runs"],
          "original screen drift")
    missing = 2 * sum(map(sum, data["prior"]["no_prior"]))
    shapes = {"original": (9, 45, 0), "route": (13, 75, 0), "history": (22, 93, missing)}
    test = base["partitions"]["test"]
    for key, task in data["arms"].items():
        validate_task("olist", task, main["catalogue"], base, full_schedule=True)
        check(task["outer"] == base["outer"] and task["exclusions"] == base["exclusions"]
              and task["classes"] == 2 and task["primary"] == "ap"
              and (task["features"], task["input"]["width"], task["missing"]) == shapes[key]
              and all(p["counts"] == base["partitions"][part]["counts"]
                      for part, p in task["partitions"].items()), "Olist split or input drift")
        validate_runs(task, test)
    validate_pairs(data)


def validate_runs(task, test):
    for engine in MODELS:
        runs = rows(task, engine)
        check([r["seed"] for r in runs] == ([None] if engine == "linear" else SEEDS), "seed order")
        for r in runs:
            m, f, hits = r["metrics"], r["fit"], r["review_hits"]
            check(all(type(m[k]) in (float, int) and 0 <= m[k] <= 1 for k in ("ap", "auc"))
                  and type(hits) is int
                  and 0 <= hits <= min(test["rows"] // 100, test["counts"][1]), "ranking or review count")
            if engine != "linear":
                loss = f["validation"]["log_loss"] if engine == "native" else f["minimum"]
                check(type(f["selected"]) is int and type(f["epochs"]) is int
                      and 0 <= m["log_loss"] < math.inf and 0 <= loss < math.inf
                      and f["epochs"] <= (12 if engine == "native" else 200), "log loss or budget")


def check_replay(task, reference):
    """A fresh fit may change predictions. Identical files must still get identical scores."""
    for engine in MODELS:
        for r, original in zip(rows(task, engine), rows(reference, engine), strict=True):
            if engine == "native":
                check(r["fit"]["recipe_sha256"] == original["fit"]["recipe_sha256"], "recipe drift")
            if r["answers_sha256"] == original["answers_sha256"]:
                check(r["metrics"] == original["metrics"] and r["review_hits"] == original["review_hits"],
                      "unchanged predictions, different scores")


def validate_slices(data, coverage, path):
    groups = coverage["groups"]
    check(coverage["study"] == sha(path) and valid_sha(coverage["timings_sha256"])
          and list(groups) == list(SLICES)
          and groups["none"]["rows"] == data["prior"]["no_prior"][2][0], "coverage binding")
    for subset in (("single", "multiple"), ("none", "few", "many")):
        for field, total in (("rows", "visible"), ("late", "late")):
            check(sum(groups[k][field] for k in subset) == data["windows"]["test"][total], "slice totals")
    for group in groups.values():
        check(type(group["rows"]) is int and type(group["late"]) is int and
              0 < group["rows"] and 0 <= group["late"] <= group["rows"], "slice size")
        for key in ("route", "history"):
            ap = group[key]
            check((len(ap) == len(SEEDS) and all(0 <= n <= 1 for n in ap)) if group["late"] else ap is None,
                  "slice average precision")


def decisions(arms):
    def ap(key, engine="native"):
        return [r["metrics"]["ap"] for r in rows(arms[key], engine)]

    for key, ref, engine in (("route", "original", "native"), ("history", "route", "native"),
                             ("history", "original", "native"), ("route", "route", "tree"),
                             ("history", "history", "tree"), ("route", "original", "tree"),
                             ("history", "original", "tree")):
        deltas = [a - b for a, b in zip(ap(key), ap(ref, engine), strict=True)]
        wins = sum(v > 0 for v in deltas)
        yield key, ref, engine, deltas, wins, mean(deltas) > 0 and wins >= 2


def chart(data):
    queue = queue_chart(data, ARMS, include_original=True)
    queue["total"] = data["arms"]["original"]["partitions"]["test"]["rows"]
    for key, task in data["arms"].items():
        for engine, label in MODELS.items():
            runs = rows(task, engine)
            for m in ("accuracy", "log_loss"):
                if m in runs[0]["metrics"]:
                    values = [r["metrics"][m] for r in runs]
                    queue["series"][ARMS[key]][label][m] = [mean(values), *values]
    return queue


def report(data, coverage, *, published=False):
    arms, windows, prior = data["arms"], data["windows"], data["prior"]
    yield "# Olist · which orders will arrive late?"
    yield ""
    yield "[Protocol](olist.md) · [Aggregate](olist.json) · [Replay](README.md#replay-olist)"
    yield ""
    if published:
        yield "Route features raised TabRivet average precision (AP) on **all three seeds**"
        yield "and beat trees using the same inputs. **Original XGBoost still led on AP.**"
        yield "Adding prior delivery times lowered TabRivet mean AP and caught fewer late"
        yield "orders on every seed. Route also increased log loss over Original."
        yield ""
    yield "Exploratory comparison on a previously examined period. Three original results"
    yield "plus 18 new fits. The cutoffs select for fast deliveries, especially in validation."
    yield ""
    yield "## Which labels were visible?"
    yield ""
    yield "Of 99,441 purchases, 2,971 lacked a delivered status with an arrival date."
    yield "We kept the original purchase windows and required fit and validation orders"
    yield "to arrive strictly before the next window. Test has no subsequent cutoff."
    yield "Late means delivery after the promised **calendar day**."
    yield ""
    yield "| Purchases | Visible late / orders | Rate | Excluded late / orders | Already overdue | Eventual late / orders | Rate |"
    yield "|---|---:|---:|---:|---:|---:|---:|"
    for name, w in zip(("Fit", "Validation", "Test"), windows.values(), strict=True):
        n, late, x, missed = (w[k] for k in ("visible", "late", "excluded", "excluded_late"))
        yield (f'| {name} | {late:,} / {n:,} | {late/n:.2%} | {missed:,} / {x:,} | {w["overdue"]:,} | '
               f'{late + missed:,} / {n + x:,} | {(late + missed)/(n + x):.2%} |')
    w = windows["valid"]
    yield ""
    yield (f'The cutoff excluded **{w["excluded_late"] / (w["late"] + w["excluded_late"]):.1%}** of eventual '
           'late validation deliveries.')
    yield "Already overdue counts excluded orders whose promised day had ended at the cutoff."
    yield "The eventual column is retrospective. We used none of those excluded outcomes to"
    yield "fit models, update histories or select checkpoints. Even the eventual validation"
    yield "rate differs from test, so censoring alone does not explain the difference."
    yield ""
    yield "## Average precision and training"
    yield ""
    yield "AP counts tied scores together. Seed order 42 / 7 / 123. Mean ± population SD describes"
    yield "training variation on one holdout. Other scores are means. Ridge is a single"
    yield "deterministic fit with margins. Fit wall and trainer peak RSS are medians."
    yield "TabRivet reads CSV and writes checkpoints. Controls read encoded files."
    if published:
        yield "Recipes ran concurrently on a shared host; avoid training speed claims."
    yield ""
    yield "| Inputs | Model | AP by seed ↑ | Mean ± SD | ROC-AUC ↑ | Accuracy ↑ | Log loss ↓ | Fit s | Fit MiB |"
    yield "|---|---|---:|---:|---:|---:|---:|---:|---:|"
    yield from training(arms, ARMS, "ap")
    test = windows["test"]
    rate = test["late"] / test["visible"]
    yield ""
    yield f"A constant score gives AP {rate:.5f}. Predicting every order on time gives {1-rate:.2%} accuracy."
    yield ""
    yield "## Paired changes"
    yield ""
    yield "TabRivet minus reference AP. A gain requires a positive mean and at least"
    yield "two seed wins. The last two rows put the matched-input comparisons in context."
    yield ""
    yield "| TabRivet | Reference | Δ by seed ↑ | Mean Δ ↑ | Wins | Gain? |"
    yield "|---|---|---:|---:|---:|---|"
    for key, ref, engine, deltas, wins, passed in decisions(arms):
        by_seed = " / ".join(f"{d:+.5f}" for d in deltas)
        yield (f"| {ARMS[key]} | {MODELS[engine]} · {ARMS[ref]} | {by_seed} | {mean(deltas):+.5f} | "
               f"{wins}/3 | {'Yes' if passed else 'No'} |")
    yield ""
    yield "## Review the top 1%"
    yield ""
    yield (f'Rank by score, breaking ties by test order. Precision divides hits by {test["visible"] // 100} '
           f'reviews; recall divides by all {test["late"]} late orders.')
    yield ""
    yield from review(arms, ARMS, ARMS)
    yield ""
    yield from serving(data, ARMS, published)
    yield ""
    yield "## Preparation and history"
    yield ""
    yield "Preparation reads the ZIP and exports CSV, including the Rust history pass and"
    yield "its independent check where applicable. Encoding converts CSV to float32."
    yield "Matches count test feature hashes also found in fit or validation, excluding labels."
    yield ""
    yield from preparation(arms, ARMS)
    yield ""
    yield (f'Rust processed {prior["purchases"]:,} purchases and {prior["deliveries"]:,} fit arrivals '
           f'in **{prior["wall_s"]:.3f} s**, peaking at **{prior["peak_rss_bytes"]/2**20:.2f} MiB**.')
    yield "This includes reading the ordered stream and writing counts and means. Every value"
    yield "matched a separate lookup over sorted fit arrivals strictly before purchase."
    yield "History froze before validation. A missing key has count zero and two missing features."
    yield ""
    yield "| Key | Distinct | No prior in fit | In validation | In test |"
    yield "|---|---:|---:|---:|---:|"
    for i, key in enumerate(("First seller", "State pair", "Customer postal area")):
        counts = [prior["keys"][i], *(v[i] for v in prior["no_prior"])]
        yield f"| {key} | " + " | ".join(f"{n:,}" for n in counts) + " |"
    yield ""
    yield "Seller and customer locations are treated as static. The first seller inherits"
    yield "the whole order’s delivery time, which can reflect other sellers, geography and"
    yield "order volume. These associations do not identify responsibility for delays."
    if coverage:
        yield ""
        yield "### Seller coverage · post hoc"
        yield ""
        yield "Two views of the same test: number of sellers, then first seller’s fit deliveries."
        yield "AP is recomputed within each group and averaged over the three TabRivet seeds."
        yield "No AP for a group without positives. [Diagnostic only](olist-coverage.json); no refits."
        yield ""
        yield "| Orders | Late / total | Rate | Route AP | Prior deliveries AP |"
        yield "|---|---:|---:|---:|---:|"
        for key, group in coverage["groups"].items():
            scores = [f"{mean(group[k]):.5f}" if group[k] else "—" for k in ("route", "history")]
            yield (f'| {SLICES[key]} | {group["late"]:,} / {group["rows"]:,} | '
                   f'{group["late"]/group["rows"]:.2%} | {" | ".join(scores)} |')


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, help="print a private replay")
    cli.add_argument("--coverage", type=Path, help="optional private seller diagnostic")
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    if args.input and args.write or args.coverage and not args.input:
        cli.error("use --input [--coverage PATH] separately from --write")
    source = args.input or HERE / "olist.json"
    data = read(source)
    validate(data, read(HERE / "results.json"), published=not args.input)
    extra = args.coverage if args.input else HERE / "olist-coverage.json"
    coverage = read(extra) if extra else None
    if extra:
        validate_slices(data, coverage, source)
    text = "\n".join(report(data, coverage, published=not args.input)) + "\n"
    if args.input:
        print(text, end="")
    else:
        plot = chart(data)
        files = {HERE / "olist-scores.md": text, HERE.parents[1] / "design/bench-olist.json":
                 json.dumps(plot, allow_nan=False, separators=(",", ":")) + "\n"}
        for path, output in files.items():
            if args.write:
                path.write_text(output, encoding="utf-8")
            else:
                check(path.read_text(encoding="utf-8") == output, f"stale {path.name}")
        print("Olist: cutoffs, 21 fits, seller coverage, runtime checks and 48 serving processes verified")
