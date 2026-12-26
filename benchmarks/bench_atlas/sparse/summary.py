"""Verify and report the three-arm sparse text study without ML packages."""
import argparse
from decimal import Decimal
from pathlib import Path
from statistics import mean, median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from cycle import check_fit_cpu
from cycle_guard import MIB
from cycle_records import fingerprint, positive, signature
from evidence import SEEDS, check, read, scores, sha, valid_sha
from report import METRICS, NAMES
from request_clocks import clocks

STUDY = HERE.parent / "results.json"
PROTOCOL = HERE / "protocol.md"
PACKAGES = ("numpy", "pandas", "scipy", "scikit-learn")
MASKS = {
    "imdb": "05f2938a318ef2b70dbeab46e5ace53b391227094922c38cedb9ce06cc1150eb",
    "news": "3bbd91429241b2a095ed07273997ba325679cd3264632fb7e9a35f02a44ac38d",
}
CURVES = "bdd8cfad2c415a9e0a7a35f845c7679c5a48e2d3a6feced672b063699ad4b730"
ARMS = {"staged": 16, "direct": 16, "long": 64}


def schedule():
    arms = dict(zip("ABC", ARMS, strict=True))
    for i, order in enumerate(("ABC", "BCA", "CAB", "CBA", "ACB", "BAC")):
        for name in MASKS:
            yield i + 1, name, SEEDS[i % 3], tuple(arms[k] for k in order)


def split(metrics, part):
    return metrics if part == "full" else metrics["subset"]


def decisions(old, new, changes):
    """Each true class fixes a range of possible corrections and new errors."""
    fixed, lost = changes
    check(all(type(v) is int and v >= 0 for v in changes), "invalid decision counts")
    lower, upper, gain = 0, 0, 0
    for i, (a, b) in enumerate(zip(old, new, strict=True)):
        check(min(a + b) >= 0 and sum(a) == sum(b), "inconsistent subset counts")
        lower += max(0, b[i] - a[i])
        upper += min(sum(a) - a[i], b[i])
        gain += b[i] - a[i]
    check(lower <= fixed <= upper and gain == fixed - lost, "inconsistent decision changes")


def validate_models(models, original):
    check(models.keys() == {"short", "long", "changes"}
          and models["changes"].keys() == {"full", "subset"}, "model schedule")
    base, more = models["short"], models["long"]
    for r, epochs in ((base, 16), (more, 64)):
        losses = r["losses"]
        check(r.keys() == {"model", "selected", "losses", "size", "answers", "probe", "metrics"}
              and all(valid_sha(r[k]) for k in ("model", "answers", "probe"))
              and r["size"] == original["model_bytes"] and type(r["selected"]) is int
              and len(losses) == epochs and all(map(positive, losses))
              and r["selected"] == losses.index(min(losses)) + 1, "validation checkpoint")
    check(base["model"] == original["fit"]["content_sha256"] and base["answers"] == original["answers_sha256"]
          and base["metrics"] == original["metrics"] and base["selected"] == original["fit"]["selected"] == 16
          and more["losses"][:16] == base["losses"], "original fit or validation prefix changed")
    if more["selected"] == 16:
        check(all(more[k] == base[k] for k in ("model", "answers", "probe", "metrics")), "checkpoint drift")
    matrices = []
    for part in ("full", "subset"):
        old, new = [split(row["metrics"], part) for row in (base, more)]
        counts = list(map(sum, old["confusion"]))
        check(new.keys() == old.keys() and all(type(v) is int for row in new["confusion"] for v in row)
              and new.get("rows", sum(counts)) == sum(counts), "metric schedule")
        scores(new, counts)
        for key in new.keys() - {"rows", "confusion", "subset"}:
            value = new[key]
            check(type(value) in (int, float) and 0 <= value <= (35 if key == "log_loss" else 1), "metric range")
        pair = old["confusion"], new["confusion"]
        decisions(*pair, models["changes"][part])
        matrices.append(pair)
    outside = [[[x - y for x, y in zip(a, b, strict=True)] for a, b in zip(all_rows, subset, strict=True)]
               for all_rows, subset in zip(*matrices, strict=True)]
    delta = [x - y for x, y in zip(models["changes"]["full"], models["changes"]["subset"], strict=True)]
    decisions(*outside, delta)


def validate(data):
    runtime = read(HERE.parent / "cycles/003.json")["manifest"]
    check(data.keys() == {"study", "protocol", "worker", "inputs", "system", "python", "packages",
                          "cpus", "records", "trials", "process"} and data["protocol"] == sha(PROTOCOL)
          and data["study"] == sha(STUDY) and valid_sha(data["worker"]) and type(data["cpus"]) is int
          and data["cpus"] > 0 and data["system"] == runtime["system"] and data["python"] == runtime["python"]
          and data["packages"] == {k: runtime["packages"][k] for k in PACKAGES}, "study, worker or runtime")
    main = read(STUDY)["main"]
    check(data["inputs"] == {name: [signature(main[name]), pin] for name, pin in MASKS.items()}, "corpus drift")
    original = {f'{name}-{r["seed"]}': r for name in MASKS for r in main[name]["runs"] if r["engine"] == "native"}
    records = data["records"]
    check(records.keys() == original.keys() and len(records) == 6, "seed coverage")
    for tag, row in records.items():
        validate_models(row, original[tag])
    check(fingerprint({k: r["short"]["losses"] for k, r in records.items()}) == CURVES, "archived curves")
    seen, elapsed = set(), 0.
    for trial, (block, name, seed, order) in zip(data["trials"], schedule(), strict=True):
        check(trial.keys() == {"block", "task", "seed", "runs"} and
              (trial["block"], trial["task"], trial["seed"], tuple(trial["runs"])) == (block, name, seed, order),
              "triple order")
        for arm, r in trial["runs"].items():
            model = records[f"{name}-{seed}"]["long" if arm == "long" else "short"]
            check(r.keys() == {"result", "wall_s", "cpu_s", "peak_bytes", "export_s", "serve_s", "serving", "clocks"}
                  and r["result"] == fingerprint(model) and valid_sha(r["clocks"]) and r["clocks"] not in seen
                  and all(positive(r[k]) for k in ("wall_s", "export_s", "serve_s"))
                  and type(r["peak_bytes"]) is int and r["peak_bytes"] > 0, "result, clocks or fit cost")
            seen.add(r["clocks"])
            check_fit_cpu(r, {"logical_cpus": data["cpus"]})
            check(r["serving"].keys() == {"peak_rss_bytes", "load_ns", "first_ns", "single_ns", "batch_ns",
                                          "single_zeros", "batch_zeros"}
                  and clocks(r["serving"]) <= r["serve_s"] * 1e9, "serving wall")
            elapsed += r["wall_s"] + r["export_s"] + r["serve_s"]
    proc = data["process"]
    check(proc.keys() == {"exit", "stop", "wall_s", "samples", "sampled_group_bytes", "minimum_free_bytes"}
          and all(type(proc[k]) is int for k in ("exit", "samples", "sampled_group_bytes", "minimum_free_bytes"))
          and proc["exit"] == 0 and proc["stop"] is None and elapsed <= proc["wall_s"] <= 1802
          and proc["samples"] > 0 and 0 < proc["sampled_group_bytes"] < 1024*MIB
          and proc["minimum_free_bytes"] >= 1024*MIB, "process guard")
    return main


def memory(pairs):
    saved = [p["staged"]["peak_bytes"] - p["direct"]["peak_bytes"] for p in pairs]
    # At the inclusive limit, 1.1 - 1.0 in binary float exceeds 0.1.
    before = [Decimal(str(p["staged"]["wall_s"])) for p in pairs]
    added = [Decimal(str(p["direct"]["wall_s"])) - a for p, a in zip(pairs, before, strict=True)]
    peak = median(p["staged"]["peak_bytes"] for p in pairs)
    wall, delay = median(before), median(added)
    wins = sum(v > 0 for v in saved)
    passed = wins >= 4 and median(saved) >= 6*MIB and 5*median(saved) >= peak and 10*delay <= max(1, wall)
    return passed, wins, median(saved)/MIB, median(saved)/peak, delay, delay/wall


def quality(models, metric, part):
    before, after = [[split(m[key]["metrics"], part)[metric] for m in models] for key in ("short", "long")]
    wins = sum(b > a for a, b in zip(before, after, strict=True))
    return mean(after) > mean(before) and wins >= 2, wins, mean(before), mean(after)


def span(values):
    values = list(values)
    return f"{median(values):.3f} ({min(values):.3f}–{max(values):.3f})"


def render(data):
    main = validate(data)
    runs = {k: [t["runs"] for t in data["trials"] if t["task"] == k] for k in MASKS}
    models = {k: [data["records"][f"{k}-{s}"] for s in SEEDS] for k in MASKS}
    parts = ("full", "subset")
    results = {k: [quality(models[k], main[k]["primary"], p) for p in parts] for k in MASKS}
    better = [NAMES[k] for k, tests in results.items() if all(t[0] for t in tests)]
    yield "# Sparse text · training budget and input memory"
    yield ""
    yield (f"**The larger budget met the quality rule on {len(better)}/2 corpora.** "
           + ("Qualifying: " + " and ".join(better) + ". " if better else "")
           + ("The direct reader met both memory targets." if all(memory(v)[0] for v in runs.values())
              else "Keep the staged reader: the direct path missed at least one gate."))
    yield ""
    yield "## Does training past epoch 16 help?"
    yield ""
    yield ("Means across seeds 42, 7 and 123. The 64-epoch cap allows validation to pick an earlier "
           "checkpoint. A gain needs a higher mean and at least two seed wins on both the full test "
           "and the subset. The final columns use the original XGBoost 3.4.1 mean and one sklearn "
           "logistic regression. These are known tests and different training budgets.")
    yield ""
    yield "| Test | Rows | Primary | 16 epochs | Up to 64 | Wins | XGBoost | sklearn |"
    yield "|---|---:|---|---:|---:|---:|---:|---:|"
    for key, tests in results.items():
        task = main[key]
        metric = task["primary"]
        for part, (_, wins, a, b) in zip(parts, tests, strict=True):
            label = "unseen reviews" if key == "imdb" else "nonblank posts"
            n = split(models[key][0]["short"]["metrics"], part).get("rows", task["partitions"]["test"]["rows"])
            xgb, logistic = [mean(split(r["metrics"], part)[metric] for r in task["runs"] if r["engine"] == engine)
                             for engine in ("tree", "linear")]
            yield (f'| {NAMES[key]} · {label if part == "subset" else "all"} | {n:,} | {METRICS[metric]} | '
                   f'{a:.6f} | {b:.6f} | {wins}/3 | {xgb:.6f} | {logistic:.6f} |')
    yield ""
    yield ("16 → 64 epoch budgets, with both fits using the direct reader. Changes count corrected / "
           "newly incorrect classifications. News macro-F1 weights all 20 classes equally.")
    yield ""
    yield "| Test | Seed | Selected epochs | Accuracy ↑ | Macro-F1 ↑ | Log loss ↓ | Corrections / errors |"
    yield "|---|---:|---:|---:|---:|---:|---:|"
    for name, group in models.items():
        for part in parts:
            for seed, pair in zip(SEEDS, group, strict=True):
                a, b = [split(pair[k]["metrics"], part) for k in ("short", "long")]
                cells = " | ".join(f"{a[k]:.6f} → {b[k]:.6f}" for k in ("accuracy", "macro_f1", "log_loss"))
                fixed, lost = pair["changes"][part]
                yield (f'| {NAMES[name]} · {part} | {seed} | 16 → {pair["long"]["selected"]} | '
                       f'{cells} | {fixed:,} / {lost:,} |')
    yield ""
    yield "## Can the reader avoid a second copy?"
    yield ""
    yield ("Staged → direct at 16 epochs. Savings and added seconds are medians of paired differences. "
           "Percentages divide these differences by the staged median. Positive time means slower.")
    yield ""
    yield "| Corpus | Lower peak | Saved MiB | Added fit s | Rule met? |"
    yield "|---|---:|---:|---:|---|"
    for k, pairs in runs.items():
        ok, wins, saved, fraction, delay, slowdown = memory(pairs)
        yield (f'| {NAMES[k]} | {wins}/6 | {saved:.2f} ({fraction:.1%}) | '
               f'{delay:+.3f} ({slowdown:+.1%}) | {"Yes" if ok else "No"} |')
    yield ""
    yield ("Six fresh processes per row, two per seed in reverse orders. Medians (ranges). "
           "Fit wall includes startup, input, training and saving. CPU includes user and system time. "
           "Memory is worker peak RSS. Serving uses the same 64 encoded test documents in all arms.")
    yield ""
    yield "| Corpus · reader · epochs | Fit s | CPU s | Fit MiB | Model bytes | One p95 µs | 64 p95 µs | Serve MiB |"
    yield "|---|---|---|---|---:|---|---|---|"
    for k, pairs in runs.items():
        for arm, epochs in ARMS.items():
            costs = [p[arm] for p in pairs]
            requests = [c["serving"] for c in costs]
            size = models[k][0]["short"]["size"]
            cells = [span(c["wall_s"] for c in costs), span(sum(c["cpu_s"].values()) for c in costs),
                     span(c["peak_bytes"]/MIB for c in costs), f"{size:,}",
                     *(span(s[j + "_ns"][1]/1000 for s in requests) for j in ("single", "batch")),
                     span(s["peak_rss_bytes"]/MIB for s in requests)]
            reader = "staged" if arm == "staged" else "direct"
            yield f'| {NAMES[k]} · {reader} · {epochs} | {" | ".join(cells)} |'
    zeros = sum(r["serving"][k + "_zeros"] for t in data["trials"] for r in t["runs"].values()
                for k in ("single", "batch"))
    yield ""
    yield ("Both 16-epoch paths reproduced all six archived models and prediction files. "
           "The 36 fits scored 585,576 rows including repetitions. "
           f"All 23,040 warm calls count, including {zeros:,} unresolved zero intervals.")
    yield ""
    yield "[Decision rules](protocol.md) · [Measurements](results.json) · [Replay](README.md)"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path)
    args = cli.parse_args()
    text = "\n".join(render(read(args.input or HERE / "results.json"))) + "\n"
    if args.input:
        print(text, end="")
    else:
        check(text == (HERE / "scores.md").read_text(encoding="utf-8"), "sparse report drift")
        print("Verified 36 sparse fits, six validation curves and all memory and quality decisions")
