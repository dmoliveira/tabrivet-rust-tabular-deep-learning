"""Check the IEEE-CIS experiment and derive its report and review-queue chart offline."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean, median, pstdev

from compact_report import clocks, numbers
from evidence import HERE, SEEDS, check, read, sha, valid_sha, validate_task

ARMS = {"original": "Original", "current": "Current row", "history": "With history"}
MODELS = {"native": "TabRivet", "tree": "XGBoost", "linear": "Ridge"}
ORDERS = (("native", "tree"), ("tree", "native")) * 2


def rows(task, engine):
    return [r for r in task["runs"] if r["engine"] == engine]


def validate(data, main, *, published=False):
    api = read(HERE / "direct.json")
    check(data["main_sha256"] == sha(HERE / "results.json")
          and data["protocol_sha256"] == sha(HERE / "ieee.md")
          and data["header_sha256"] == api["header_sha256"]
          and data["library"] == api["libraries"]["3.4.1"], "study or runtime changed")
    workers = data["workers"]
    check(set(workers) == {"original", "dmatrix", "cli", "previous", "optimized", "direct"}
          and all(map(valid_sha, workers.values())) and workers["optimized"] != workers["original"]
          and workers["cli"] != workers["previous"],
          "worker identities")
    if published:
        pins = read(HERE / "compact.json")["workers"]
        check(all(workers[k] == pins[k] for k in ("cli", "previous", "original", "optimized", "dmatrix")),
              "published workers differ from the width study")
    before = main["main"]["ieee"]
    test = before["partitions"]["test"]
    prior = data["prior"]
    check(prior["rows"] == sum(p["rows"] for p in before["partitions"].values()) == 590540
          and len(prior["keys"]) == len(prior["tied_groups"]) == 4
          and all(0 < k <= prior["rows"] for k in prior["keys"])
          and all(0 <= t <= prior["rows"] // 2 for t in prior["tied_groups"])
          and min(prior["wall_s"], prior["peak_rss_bytes"]) > 0
          and all(valid_sha(prior[k]) for k in ("inputs", "outputs", "worker")), "history pass")
    check(list(data["arms"]) == list(ARMS) and list(data["trials"]) == ["current", "history"],
          "incomplete comparison")
    original = data["arms"]["original"]
    check(original["runs"][:3] == before["runs"] and original["partitions"] == before["partitions"]
          and original["input"]["hashes"] == before["input"]["hashes"], "original screen drift")
    for key, task in data["arms"].items():
        validate_task("ieee", task, main["catalogue"], before, full_schedule=True)
        extra = {"original": 0, "current": 5, "history": 16}[key]
        check(task["outer"] == before["outer"] and task["exclusions"] == {}
              and task["primary"] == "auc" and task["classes"] == 2
              and task["features"] == before["features"] + extra
              and task["input"]["width"] == before["input"]["width"] + 2 * extra
              and all(p["counts"] == before["partitions"][k]["counts"]
                      for k, p in task["partitions"].items()), "split or feature drift")
        for engine in MODELS:
            runs = rows(task, engine)
            check([r["seed"] for r in runs] == ([None] if engine == "linear" else SEEDS), "seed order")
            for row in runs:
                m, f = row["metrics"], row["fit"]
                check(0 <= m["ap"] <= 1 and 0 <= m["auc"] <= 1, "ranking scores")
                if engine != "linear":
                    check(0 <= m["log_loss"] < math.inf and f["epochs"] <= (12 if engine == "native" else 200),
                          "log loss or budget")
                hits = row.get("review_hits")
                check(hits is None if key == "original" else
                      type(hits) is int and 0 <= hits <= min(test["rows"] // 100, test["counts"][1]),
                      "review budget")
    validate_pairs(data)


def minimum_elapsed_ns(count, percentiles):
    """Both workers use nearest rank. Count each interval of the sorted samples once."""
    p50, p95, p99 = percentiles
    i, j, k = ((count * q + 99) // 100 - 1 for q in (50, 95, 99))
    return (j - i) * p50 + (k - j) * p95 + (count - k) * p99


def validate_pairs(data):
    """Common binary serving checks for IEEE-CIS and Olist."""
    for key, trials in data["trials"].items():
        task = data["arms"][key]
        for i, (seed, trial) in enumerate(zip(SEEDS, trials, strict=True)):
            check(trial["seed"] == seed and set(trial["probes"]) == {"native", "tree"}, "missing model")
            for engine, probe in trial["probes"].items():
                model = rows(task, engine)[i]
                check(probe["model"] == model["fit"]["model_sha256" if engine == "tree" else "content_sha256"]
                      and probe["scores"] == model["answers_sha256"] and valid_sha(probe["responses"])
                      and probe["channels"] == task["input"]["width"]
                      and probe["probe"] == task["input"]["hashes"]["probe.f32"], "probe drift")
                if engine == "native":
                    check(probe["optimized_sha256"] == probe["scores"], "optimized test scores")
            for order, pair in zip(ORDERS, trial["pairs"], strict=True):
                check(tuple(pair) == order, "worker order")
                for engine, record in pair.items():
                    clocks(record)
                    single, batch = record["single_ns"], record["batch_ns"]
                    startup = [record["first_ns"]]
                    if engine == "native":
                        startup.append(record["load_ns"])
                    wall = record["wall_s"]
                    check(all(type(n) is int and n > 0 for n in (*startup, *single, *batch, record["peak_rss_bytes"]))
                          and type(wall) in (int, float) and math.isfinite(wall),
                          "invalid serving cost")
                    minimum = sum(startup) + minimum_elapsed_ns(512, single) + minimum_elapsed_ns(128, batch)
                    check(minimum <= wall * 1e9, "sequential serving requests exceed process wall time")


def decisions(arms):
    def auc(key, engine):
        return [r["metrics"]["auc"] for r in rows(arms[key], engine)]

    def gap(key):
        return mean(auc(key, "tree")) - mean(auc(key, "native"))

    history = auc("history", "native")
    wins = [sum(a > b for a, b in zip(history, reference, strict=True))
            for reference in (auc("current", "native"), auc("history", "tree"))]
    delta = mean(history) - mean(auc("current", "native"))
    helps = delta > 0 and wins[0] >= 2
    gaps = {k: gap(k) for k in ARMS}
    return dict(delta=delta, wins=wins, gaps=gaps, helps=helps,
                narrows=helps and gaps["history"] < gaps["original"],
                closes=gaps["history"] < 0 and wins[1] >= 2)


def costs(trials, engine):
    """Four process summaries per seed, then medians across seeds."""
    def by_seed(fn):
        return [median(fn(pair[engine]) for pair in t["pairs"]) for t in trials]

    return dict(single=by_seed(lambda r: r["single_ns"][1] / 1000),
                batch=by_seed(lambda r: r["batch_ns"][1] / 1000),
                tail=by_seed(lambda r: r["batch_ns"][2] / 1000),
                rss=by_seed(lambda r: r["peak_rss_bytes"] / 2**20))


def chart(data, labels=ARMS, *, include_original=False):
    test = data["arms"]["original"]["partitions"]["test"]
    series = {}
    for key in data["arms"] if include_original else data["trials"]:
        series[labels[key]] = {}
        for engine, name in MODELS.items():
            runs = rows(data["arms"][key], engine)
            values = dict(hits=[r["review_hits"] for r in runs],
                          auc=[r["metrics"]["auc"] for r in runs],
                          ap=[r["metrics"]["ap"] for r in runs])
            if engine != "linear" and key in data["trials"]:
                values.update(costs(data["trials"][key], engine))
            series[labels[key]][name] = {
                k: [(mean if k in ("hits", "auc", "ap") else median)(v), *v] for k, v in values.items()
            }
    return dict(budget=test["rows"] // 100, positives=test["counts"][1], series=series)


def training(arms, labels, primary):
    secondary = "ap" if primary == "auc" else "auc"
    for key, task in arms.items():
        for engine, name in MODELS.items():
            runs = rows(task, engine)
            scores = [r["metrics"][primary] for r in runs]
            spread = f" ± {pstdev(scores):.5f}" if len(runs) > 1 else ""
            metrics = [f'{mean(r["metrics"][m] for r in runs):.5f}' if m in runs[0]["metrics"] else "—"
                       for m in (secondary, "accuracy", "log_loss")]
            wall, rss = [median(r["fit"][m] for r in runs) for m in ("wall_s", "peak_rss_bytes")]
            yield (f"| {labels[key]} | {name} | {numbers(scores, 5)} | {mean(scores):.5f}{spread} | "
                   f"{' | '.join(metrics)} | {wall:.3f} | {rss / 2**20:.2f} |")


def review(arms, labels, keys):
    test = arms["original"]["partitions"]["test"]
    budget, positives = test["rows"] // 100, test["counts"][1]
    yield "| Inputs | Model | Hits by seed ↑ | Mean hits ↑ | Recall ↑ | Precision ↑ |"
    yield "|---|---|---:|---:|---:|---:|"
    for key in keys:
        for engine, name in MODELS.items():
            hits = [r["review_hits"] for r in rows(arms[key], engine)]
            avg = mean(hits)
            yield (f"| {labels[key]} | {name} | {numbers(hits, 0)} | {avg:.1f} | "
                   f"{avg / positives:.2%} | {avg / budget:.2%} |")


def serving(data, labels, published):
    yield "## Paired serving"
    yield ""
    if published:
        yield "Apple M5 Pro, 64 GiB RAM, macOS 26.4.1."
    yield "First 64 encoded test rows, optimized TabRivet and in-place XGBoost 3.4.1."
    yield "One CPU thread. Times in µs per request ↓. Four alternating pairs per"
    yield "seed, 512 timed singles and 128 timed batches per process after 64 warm-ups per size."
    yield "Medians within seed, then across seeds. Peak = process high-water RSS. No history"
    yield "lookup, CSV parsing, normalization or network time. The primary study’s separate"
    yield "DMatrix and pre-optimization measurements are in `arms`, these pairs in `trials`."
    yield ""
    yield "| Inputs | Model | 1 p95 by seed | 1 p95 | 64 p95 by seed | 64 p95 | 64 p99 | Peak MiB |"
    yield "|---|---|---:|---:|---:|---:|---:|---:|"
    for key, trials in data["trials"].items():
        for engine in ("native", "tree"):
            c = costs(trials, engine)
            yield (f'| {labels[key]} | {MODELS[engine]} | {numbers(c["single"], 3)} | {median(c["single"]):.3f} '
                   f'| {numbers(c["batch"], 3)} | {median(c["batch"]):.3f} | {median(c["tail"]):.3f} '
                   f'| {median(c["rss"]):.2f} |')
    yield ""
    yield "All six optimized networks reproduced the complete test score files. Each Rust serving"
    yield "process exported 129 responses for comparison. Each C API response was checked, including"
    yield "warm-ups. The saved trees also matched under XGBoost 3.2.0 and 3.4.1. Across Rust CLI"
    yield "builds the same checkpoints gave byte-identical CSVs."


def preparation(arms, labels):
    yield "| Inputs | Features → channels | Missing cells | Matches | Prepare s | Encode s |"
    yield "|---|---:|---:|---:|---:|---:|"
    for key, t in arms.items():
        encode = sum(r["wall_s"] for r in t["input"]["encoding"].values())
        yield (f'| {labels[key]} | {t["features"]} → {t["input"]["width"]} | {t["missing"]:,} | '
               f'{t["test_matching_outer_train"]:,} | {t["preparation_s"]:.3f} | {encode:.3f} |')


def report(data, *, published=False):
    arms = data["arms"]
    test = arms["history"]["partitions"]["test"]
    decision = decisions(arms)
    yes = lambda result: "yes" if result else "no"
    yield "# IEEE-CIS · can earlier transactions help?"
    yield ""
    yield "[Frozen comparison](ieee.md) · [Aggregate evidence](ieee.json) · [Replay](README.md#replay-ieee-cis)"
    yield ""
    yield "Exploratory, same known test. We reused the original three results from the"
    yield "seed-42 screen and added 18 fits. Fit / validation / test: 401,567 / 70,865 / 118,108."
    yield ""
    yield (f"* **History improves TabRivet ROC-AUC: {yes(decision['helps'])}.** Change vs Current row: "
           f"{decision['delta']:+.5f}, {decision['wins'][0]}/3 seed wins.")
    changes = [new["review_hits"] - old["review_hits"]
               for new, old in zip(rows(arms["history"], "native"), rows(arms["current"], "native"), strict=True)]
    yield ("* **Frauds found in the top 1%:** " + " / ".join(f"{n:+d}" for n in changes) +
           f" for TabRivet by seed, With history minus Current row ({mean(changes):+.1f} on average).")
    gaps = " → ".join(f"{gap:+.5f}" for gap in decision["gaps"].values())
    yield (f"* **Gap narrows vs Original: {yes(decision['narrows'])}.** XGBoost minus TabRivet ROC-AUC: "
           f"{gaps} (Original → Current row → With history).")
    yield (f"* **Gap closed: {yes(decision['closes'])}.** TabRivet beat XGBoost on "
           f"{decision['wins'][1]}/3 seeds with history on both sides.")
    yield ""
    yield "## Test quality and training"
    yield ""
    yield "Quality: mean ± population SD, seed order 42 / 7 / 123. Ridge is one deterministic"
    yield "fit and produces margins. Fit wall and process peak RSS are medians. TabRivet reads"
    yield "CSV and saves checkpoints. References read encoded files."
    if published:
        yield "Shared machine load varied substantially, including swapping during training."
        yield "Do not infer training speedups from these wall times."
    yield ""
    yield "| Inputs | Model | ROC-AUC by seed ↑ | Mean ± SD | AP ↑ | Accuracy ↑ | Log loss ↓ | Fit s | Fit MiB |"
    yield "|---|---|---:|---:|---:|---:|---:|---:|---:|"
    yield from training(arms, ARMS, "auc")
    yield ""
    yield "## Review the top 1%"
    yield ""
    budget, frauds = test["rows"] // 100, test["counts"][1]
    yield f"Review {budget:,} transactions with the highest scores, breaking ties by test order."
    yield f"Recall divides hits by all {frauds:,} frauds. Precision divides by the {budget:,} reviews."
    yield "The original screen did not retain the scores needed to reconstruct that queue."
    yield ""
    yield from review(arms, ARMS, data["trials"])
    yield ""
    yield from serving(data, ARMS, published)
    yield ""
    yield "## Preparation and history state"
    yield ""
    yield "Original reads the archive. Each changed recipe starts from the verified Original CSVs."
    yield "Preparation includes export, plus the Rust pass and independent check for With history."
    yield "Encoding is a separate CSV-to-float32 export. Matches count test feature hashes seen"
    yield "in fit or validation, excluding the target."
    yield ""
    yield from preparation(arms, ARMS)
    prior = data["prior"]
    yield ""
    yield (f'The Rust history process took **{prior["wall_s"]:.3f} s** for {prior["rows"]:,} events '
           f'and peaked at **{prior["peak_rss_bytes"]/2**20:.2f} MiB**,')
    yield "including reading and writing. Every count, elapsed time and mean matched a separate"
    yield "grouped calculation. Ties are groups with multiple events at the same second and key."
    yield ""
    yield "| History key | Distinct keys | Tied groups |"
    yield "|---|---:|---:|"
    keys = ("Card code", "Card + address", "Pair + amount", "Pair + day anchor")
    for label, count, ties in zip(keys, prior["keys"], prior["tied_groups"], strict=True):
        yield f"| {label} | {count:,} | {ties:,} |"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, help="print a private replay")
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    data = read(args.input or HERE / "ieee.json")
    validate(data, read(HERE / "results.json"), published=not args.input)
    text = "\n".join(report(data, published=not args.input)) + "\n"
    if args.input:
        print(text, end="")
    else:
        files = {HERE / "ieee-scores.md": text, HERE.parents[1] / "design/bench-ieee.json":
                 json.dumps(chart(data), allow_nan=False, separators=(",", ":")) + "\n"}
        for path, output in files.items():
            if args.write:
                path.write_text(output, encoding="utf-8")
            else:
                check(path.read_text(encoding="utf-8") == output, f"stale {path.name}")
        print("IEEE-CIS: splits, schedules, runtime replays, serving pairs and review budget verified")
