"""Validate the width comparison and render the two independent serving blocks."""
import argparse
from pathlib import Path
from statistics import mean, median, pstdev

from evidence import HERE, SEEDS, check, exact, read, scores, sha, valid_sha

TASKS = ("cancer", "concrete", "mixtures")
BLOCKS = ("original", "optimized")
LABELS = {"cancer": "Cancer", "concrete": "Concrete · random", "mixtures": "Concrete · grouped"}
MODELS = {"tree": "XGBoost 3.4.1", "native64": "Scalar 64", "native32": "Scalar 32",
          "ramps64": "Ramps 64", "ramps32": "Ramps 32", "linear": "Ridge"}


def deployments(name):
    return list(MODELS)[:3 if name == "cancer" else 5]


def orders(name):
    keys = deployments(name)
    rounds = [keys[i:] + keys[:i] for i in range(len(keys))]
    return rounds + [order[::-1] for order in rounds]


def model_rows(task, group, key):
    rows = group["fits"] if key.endswith("32") else task["runs"]
    engine = key.removesuffix("32").removesuffix("64")
    return [r for r in rows if r["engine"] == engine]


def clocks(record):
    check(min(record["peak_rss_bytes"], record["first_ns"]) > 0, "missing cost")
    for key in ("single_ns", "batch_ns"):
        p50, p95, p99 = record[key]
        check(0 < p50 <= p95 <= p99, "request quantiles")


def validate(data, main):
    check(data["protocols"] == {p: sha(HERE / p) for p in ("compact.md", "compact-serving.md")},
          "width protocol changed")
    workers = data["workers"]
    check(set(workers) == {*BLOCKS, "direct", "dmatrix", "cli", "previous"}
          and all(map(valid_sha, workers.values())) and workers["original"] != workers["optimized"]
          and data["library"] == read(HERE / "direct.json")["libraries"]["3.4.1"], "runtime identity")
    check(tuple(data["tasks"]) == TASKS, "missing split")
    for name, group in data["tasks"].items():
        task, keys = main[name], deployments(name)
        check(len(group["fits"]) == 3 * (len(keys) - 1) // 2, "fit count")
        for key in keys:
            rows = model_rows(task, group, key)
            check([r["seed"] for r in rows] == SEEDS, "seed schedule")
            if not key.endswith("32"):
                continue
            for row in rows:
                f = row["fit"]
                check(exact(row["raw_vs_encoded"]) and exact(row["probe"])
                      and 1 <= f["selected"] <= f["epochs"] <= 80
                      and f["validation"]["rows"] == task["partitions"]["valid"]["rows"]
                      and min(f["wall_s"], f["peak_rss_bytes"], row["model_bytes"]) > 0
                      and all(map(valid_sha, (row["answers_sha256"], row["previous_sha256"],
                                              f["content_sha256"], f["recipe_sha256"]))), "fit or parity")
                clocks(row["serving"])
                m = row["metrics"]
                if task["classes"]:
                    scores(m, task["partitions"]["test"]["counts"])
                    check(0 <= m["auc"] <= 1 and m["log_loss"] > 0, "classification metrics")
                else:
                    check(0 <= m["mae"] <= m["rmse"], "regression metrics")
        matrices = {}
        for i, (seed, trial) in enumerate(zip(SEEDS, group["trials"], strict=True)):
            check(seed == trial["seed"] and list(trial["probes"]) == keys, "deployment order")
            for key, p in trial["probes"].items():
                fit = model_rows(task, group, key)[i]["fit"]
                ramp = key.startswith("ramps")
                matrix = task["ramp_input" if ramp else "input"]
                check(p["model"] == fit["model_sha256" if key == "tree" else "content_sha256"]
                      and p["channels"] == matrix["width"]
                      and (ramp or p["validation"] == matrix["hashes"]["valid.f32"])
                      and all(valid_sha(p[k]) for k in ("validation", "probe", "scores", "responses"))
                      and matrices.setdefault(ramp, (p["validation"], p["probe"])) ==
                      (p["validation"], p["probe"]), "model or validation inputs")
            for block in BLOCKS:
                for order, run in zip(orders(name), trial[block], strict=True):
                    check(list(run) == order, "unbalanced timing schedule")
                    for record in run.values():
                        check(record["wall_s"] > 0, "missing process wall")
                        clocks(record)


def by_seed(group, block, measure):
    return [median(measure(r) for r in trial[block]) for trial in group["trials"]]


def numbers(values, decimals):
    return " / ".join(f"{v:.{decimals}f}" for v in values)


def quality(main, groups):
    yield "## Test quality and training costs"
    yield ""
    yield "Seed order: 42 / 7 / 123. Best validation checkpoint per seed. Report mean ± population SD;"
    yield "Ridge has one fit. Wins compare 32 against 64 with the same inputs. Fit wall, peak RSS"
    yield "and saved size are medians from separate runs. The slope changes in Ramps use 16 fitted bins."
    yield ""
    yield "| Split | Model | Test scores by seed | Mean ± SD | Accuracy ↑ | Log loss ↓ | Wins | Loss flag | Fit s | Fit MiB | Saved KiB |"
    yield "|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|"
    for name, group in groups.items():
        task = main[name]
        metric = task["primary"]
        scores_by_key = {}
        for key in [*deployments(name), "linear"]:
            rows = model_rows(task, group, key)
            values = [r["metrics"][metric] for r in rows]
            scores_by_key[key] = values
            average = mean(values)
            wins = flag = "—"
            if key.endswith("32"):
                base = scores_by_key[key[:-2] + "64"]
                direction = 1 if metric == "auc" else -1
                wins = sum(direction * (a - b) > 0 for a, b in zip(values, base, strict=True))
                flagged = average < mean(base) - .001 if metric == "auc" else average > mean(base) * 1.01
                flag = "yes" if flagged else "no"
            wall = median(r["fit"]["wall_s"] for r in rows)
            ram = median(r["fit"]["peak_rss_bytes"] for r in rows) / 2**20
            size = median(r["model_bytes"] for r in rows) / 1024
            spread = f" ± {pstdev(values):.5f}" if len(values) > 1 else ""
            accuracy, loss = (f'{mean(r["metrics"][k] for r in rows):.5f}' if k in rows[0]["metrics"] else "—"
                              for k in ("accuracy", "log_loss"))
            yield (f"| {LABELS[name]} | {MODELS[key]} | {numbers(values, 5)} | {average:.5f}{spread} "
                   f"| {accuracy} | {loss} | {wins} | {flag} | {wall:.3f} | {ram:.2f} | {size:.2f} |")


def request_costs(group, block, key):
    def cost(fn):
        return median(by_seed(group, block, lambda r: fn(r[key])))

    return (by_seed(group, block, lambda r: r[key]["batch_ns"][1]),
            cost(lambda r: r["batch_ns"][2]) / 1000,
            cost(lambda r: r["single_ns"][1]) / 1000,
            cost(lambda r: r["peak_rss_bytes"]) / 2**20)


def serving(groups, block):
    yield "## " + ("Original Rust worker" if block == "original" else "Optimized Rust worker")
    yield ""
    yield "| Split | Model | 64 p95 by seed · µs | 64 p95 | Paired Δ | Useful cut | Faster than trees | 64 p99 | 1 p95 | Peak MiB |"
    yield "|---|---|---:|---:|---:|---|---:|---:|---:|---:|"
    for name, group in groups.items():
        times = {}
        for key in deployments(name):
            times[key], tail, single, rss = request_costs(group, block, key)
            batch = median(times[key]) / 1000
            cut = useful = tree = "—"
            if key != "tree":
                tree = f'{sum(a < b for a, b in zip(times[key], times["tree"], strict=True))}/3'
            if key.endswith("32"):
                base = key[:-2] + "64"
                differences = by_seed(group, block, lambda r: r[key]["batch_ns"][1] - r[base]["batch_ns"][1])
                delta = 100 * median(differences) / median(times[base])
                cut = f"{delta:+.2f}%"
                faster = all(a < b for a, b in zip(times[key], times[base], strict=True))
                useful = "yes" if faster and delta <= -20 else "no"
            seeds = numbers([v / 1000 for v in times[key]], 3)
            yield (f"| {LABELS[name]} | {MODELS[key]} | {seeds} | {batch:.3f} | {cut} | {useful} "
                   f"| {tree} | {tail:.3f} | {single:.3f} | {rss:.2f} |")


def manual(data, main):
    yield "| Split | Model | Test score | 1 row p95 µs ↓ | 64 rows p95 µs ↓ | Serve MiB ↓ |"
    yield "|---|---|---:|---:|---:|---:|"
    for name, group in data["tasks"].items():
        task = main[name]
        for key in deployments(name):
            rows = model_rows(task, group, key)
            score = mean(row["metrics"][task["primary"]] for row in rows)
            batches, _, single, rss = request_costs(group, "optimized", key)
            yield (f"| {LABELS[name]} | {MODELS[key]} | {score:.5f} | {single:.3f} "
                   f"| {median(batches)/1000:.3f} | {rss:.2f} |")


def report(data, main):
    validate(data, main)
    groups = data["tasks"]
    yield "# Halving the hidden width · 15 new fits"
    yield ""
    yield "[Protocol](compact.md) · [Deployment check](compact-serving.md) · [Measurements](compact.json) · [Replay](README.md)"
    yield ""
    yield "Exploratory on known tests. Cancer uses ROC-AUC ↑, Concrete uses RMSE ↓ in MPa."
    yield "A loss flag means more than 0.001 lower mean AUC or more than 1% higher mean RMSE"
    yield "at width 32. The two Concrete splits share source rows. Tree and ridge controls use"
    yield "the scalar channels. See [the original scores](scores.md) for the wider networks."
    yield ""
    yield from quality(main, groups)
    yield ""
    yield "## Reading the serving tables"
    yield ""
    yield "First 64 **validation** rows, one thread on Apple M5 Pro. Times in µs per request ↓."
    yield "Each model gets six fresh processes on Cancer and ten on each Concrete split per seed"
    yield "and block. Take the median within seed, then across seeds. Paired Δ uses the median"
    yield "within-round change in 64-row p95 relative to width 64. A useful cut requires ≥20%"
    yield "and lower p95 on all three seeds. Faster than trees counts seeds beating in-place"
    yield "XGBoost 3.4.1 at batch p95 in that block. Peak = serving process high-water RSS."
    yield "Compare within a block. Use the [paired kernel study](width64/) for the code change."
    for block in BLOCKS:
        yield ""
        yield from serving(groups, block)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, help="print the report for an alternate replay")
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    main = read(HERE / "results.json")["main"]
    data = read(args.input or HERE / "compact.json")
    text = "\n".join(report(data, main)) + "\n"
    if args.input:
        print(text, end="")
    else:
        files = {HERE / "compact-scores.md": text,
                 HERE.parents[1] / "design/bench-widths.md": "\n".join(manual(data, main)) + "\n"}
        for path, output in files.items():
            if args.write:
                path.write_text(output, encoding="utf-8")
            else:
                check(path.read_text(encoding="utf-8") == output, f"stale {path.name}")
        print("Width comparison: fits, worker identities, order and results verified")
