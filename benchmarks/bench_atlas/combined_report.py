"""Verify aggregate quality and serving measurements without any datasets."""
import argparse
from decimal import Decimal
import json
from pathlib import Path
from statistics import mean, median, pstdev

from compact_report import by_seed, clocks, numbers
from evidence import HERE, SEEDS, VERSIONS, check, read, sha, valid_sha
from report import DESIGN, NAMES
import stability_report as stability

TASKS = ("housing", "concrete", "mixtures")
MODELS = {"scalar": "TabRivet scalar", "ramps": "TabRivet ramps", **{v: f"XGBoost {v}" for v in VERSIONS}}


def orders():
    keys = list(MODELS)
    forward = [keys[i:] + keys[:i] for i in range(len(keys))]
    return forward + [row[::-1] for row in forward]


def controls(task, engine):
    return [r for r in task["runs"] if r["engine"] == engine]


def fits(task, group):
    def archived(r):
        f = r["fit"]
        return dict(seed=r["seed"], model=f.get("content_sha256", f.get("model_sha256")),
                    metrics=r["metrics"], answers_sha256=r["answers_sha256"],
                    model_bytes=r["model_bytes"], wall_s=f["wall_s"],
                    peak_rss_bytes=f["peak_rss_bytes"], selected=f["selected"],
                    validation=f["minimum"] if "minimum" in f else f["validation"]["rmse"])
    return {"scalar": [archived(r) for r in controls(task, "native")],
            "ramps": group["ramps"], "3.2.0": group["tree"],
            "3.4.1": [archived(r) for r in controls(task, "tree")]}


def verify_pins(pins, published):
    api = read(HERE / "direct.json")
    for arm in ("native", "tree"):
        check(pins[arm]["protocol"] == sha(HERE / "combined.md")
              and pins[arm]["reference"] == sha(HERE / "results.json"), "input identity")
    n, t = pins["native"], pins["tree"]
    check(n["cli"] != n["current"] and n["native"] != pins["optimized"]
          and all(map(valid_sha, (n["cli"], n["current"], n["native"], pins["optimized"], t["worker"]))),
          "workers")
    check(pins["header"] == api["header_sha256"] and list(t["libraries"]) == list(VERSIONS)
          and list(pins["direct"]) == list(VERSIONS), "tree workers")
    for values in (t["libraries"], pins["direct"]):
        check(all(map(valid_sha, values.values())) and len(set(values.values())) == 2, "version pins")
    if published:
        ref = read(HERE / "refit.json")["workers"]
        check(n["cli"] == read(HERE / "compact.json")["workers"]["cli"] and
              n["native"] == ref["current"]["reference_worker"] and n["current"] == ref["current"]["cli"]
              and pins["optimized"] == ref["current"]["worker"] and t["worker"] == ref["tree"]["worker"]
              and t["libraries"] == api["libraries"] and pins["direct"] == {
                  "3.2.0": "54ea489ebda4ef97a9e362a9c3842e51dddbc23deafd5af9862bd1c161f1628d",
                  "3.4.1": "a2edfbe966e5c0acac70a70a065dfc9df0388e0dd6dfe1979f665ef0dd07aae5"},
              "published build identity")


def validate(data, study, *, published=False):
    verify_pins(data["workers"], published)
    check(tuple(data["tasks"]) == TASKS, "task schedule")
    for name, group in data["tasks"].items():
        base, task = study["main"][name], study["followup"][name]
        for part, split in task["partitions"].items():
            check(split["ordered_ids_sha256"] == base["partitions"][part]["ordered_ids_sha256"],
                  "table membership")
        models = fits(task, group)
        extra = base["ramp_input"]["width"] - base["input"]["width"]
        check(group["width"] == task["input"]["width"] + extra, "unexpected encoding width")
        for key, rows in models.items():
            check([r["seed"] for r in rows] == SEEDS, "seed schedule")
            for row in rows:
                if key in ("scalar", "3.4.1"):
                    continue
                tree = key == "3.2.0"
                check(1 <= row["selected"] <= row["epochs"] <= (200 if tree else 30 if name == "housing" else 80)
                      and 0 < row["validation"] < float("inf")
                      and 0 < row["metrics"]["mae"] <= row["metrics"]["rmse"] < float("inf")
                      and 0 < row["wall_s"] < float("inf") and min(row["model_bytes"], row["peak_rss_bytes"]) > 0
                      and valid_sha(row["model"]) and valid_sha(row["answers_sha256"]), "fit record")
                if tree:
                    check(row["version"] == [3, 2, 0], "tree runtime")
                else:
                    check(valid_sha(row["recipe"]) and valid_sha(row["csv"]), "recipe and CSV replay")
        for i, (seed, trial) in enumerate(zip(SEEDS, group["trials"], strict=True)):
            check(seed == trial["seed"] and list(trial["probes"]) == list(MODELS), "probe order")
            for key, p in trial["probes"].items():
                expected = group["valid"] if key == "ramps" else task["input"]["hashes"]["valid.f32"]
                width = group["width"] if key == "ramps" else task["input"]["width"]
                check(p["model"] == models[key][i]["model"] and p["channels"] == width
                      and p["validation"] == expected and valid_sha(expected)
                      and all(valid_sha(p[k]) for k in ("probe", "scores", "responses")), "validation export")
                if key != "ramps":
                    check(p["probe"] == trial["probes"]["scalar"]["probe"], "different scalar rows")
            for order, run in zip(orders(), trial["rounds"], strict=True):
                check(list(run) == order, "worker order")
                for item in run.values():
                    clocks(item)
                    check(0 < item["wall_s"] < float("inf"), "process wall")


def series(rows, group, key):
    quality = {k: [r["metrics"][k] for r in rows] for k in ("rmse", "mae")}
    quality["validation"] = [r["validation"] for r in rows]
    costs = {"fit": [r["wall_s"] for r in rows], "peak": [r["peak_rss_bytes"] / 2**20 for r in rows]}
    for name, clock, index in (("single", "single_ns", 1), ("batch", "batch_ns", 1), ("tail", "batch_ns", 2)):
        costs[name] = [n / 1000 for n in by_seed(group, "rounds", lambda r: r[key][clock][index])]
    costs["rss"] = by_seed(group, "rounds", lambda r: r[key]["peak_rss_bytes"] / 2**20)
    return {k: [(mean if k in quality else median)(v), *v] for k, v in {**quality, **costs}.items()}


def chart(data, study, samples=None):
    deployments = {name: fits(study["followup"][name], group) for name, group in data["tasks"].items()}
    if samples is not None:
        stability.validate(samples, deployments)
    out = {}
    for name, group in data["tasks"].items():
        task = study["followup"][name]
        out[name] = dict(label=NAMES[name], unit="USD" if name == "housing" else "MPa",
                         test=task["partitions"]["test"]["rows"], valid=task["partitions"]["valid"]["rows"],
                         scalar=task["input"]["width"],
                         ramps=group["width"], models={
                             MODELS[k]: series(rows, group, k) for k, rows in deployments[name].items()})
        if samples is not None:
            result = samples["tasks"][name]
            out[name]["paired"] = stability.ranges(result, name)
            for key, scores in result["equal"].items():
                out[name]["models"][MODELS[key]]["equal"] = [mean(scores), *scores]
    return out


def wins(a, b):
    return sum(x < y for x, y in zip(a[1:], b[1:], strict=True))


def decisions(models):
    net = models[MODELS["ramps"]]["rmse"]
    def improves(key):
        base = models[MODELS[key]]["rmse"]
        return net[0] < base[0] and wins(net, base) >= 2
    return improves("scalar"), all(improves(v) for v in VERSIONS)


def report(data, study, view, samples=None):
    yield "# Do ramps and domain features work better together?"
    yield ""
    yield "[Protocol](combined.md) · [Aggregate measurements](combined.json) · [Replay](README.md#combine-ramps-and-domain-features)"
    yield ""
    yield "Exploratory on known tests. Nine new TabRivet fits and nine XGBoost 3.2.0"
    yield "fits, plus the [original expanded controls](scores.md). Same validation"
    yield "and test rows for every recipe within each split. The two Concrete splits"
    yield "share source rows. Lower errors and costs are better."
    if samples is not None:
        yield "For signed differences, see [how much the test mix matters](#how-much-does-the-test-mix-matter)."
    yield ""
    yield "## Test RMSE by input set"
    yield ""
    yield "TabRivet, width 64, one block. Mean over seeds 42, 7, 123. Ramps use 16 bins"
    yield "on the same eight original numeric columns; added features stay scalar."
    yield "A win requires lower mean RMSE and at least two same-seed wins. The last"
    yield "two columns compare expanded ramps against expanded scalar and against"
    yield "**both** versions of XGBoost on the expanded table."
    yield ""
    yield "| Split | Unit | Original | Original + ramps | Expanded | Expanded + ramps | Beats expanded scalar? | Beats both trees? |"
    yield "|---|---|---:|---:|---:|---:|---|---|"
    for name, item in view.items():
        models = item["models"]
        vals = [mean(r["metrics"]["rmse"] for r in controls(study["main"][name], engine))
                for engine in ("native", "ramps")]
        vals.extend(models[MODELS[k]]["rmse"][0] for k in ("scalar", "ramps"))
        flags = " | ".join("yes" if v else "no" for v in decisions(models))
        digits = 2 if name == "housing" else 5
        scores = " | ".join(f"{v:,.{digits}f}" for v in vals)
        yield f'| {item["label"]} | {item["unit"]} | {scores} | {flags} |'
    yield ""
    yield "## Expanded inputs: validation, test and fit costs"
    yield ""
    yield "Validation uses the earliest minimum RMSE. Test RMSE is mean ± population SD."
    yield "Wins count seeds where the ramp model has lower test RMSE than that row."
    yield "Fit time, process peak RSS and saved size are medians. Fit runs shared a host"
    yield "under different loads. Rust includes CSV preprocessing and checkpoints;"
    yield "trees read encoded arrays. Use these as cost observations only."
    for name, item in view.items():
        task, models = study["followup"][name], item["models"]
        digits = 2 if name == "housing" else 5
        rows = " / ".join(f'{s["rows"]:,}' for s in task["partitions"].values())
        ridge, = controls(task, "linear")
        yield ""
        yield f'### {item["label"]} · {item["unit"]}'
        yield ""
        yield f'Fit / validation / test: {rows}. Encoded channels: {item["scalar"]} → {item["ramps"]} with ramps.'
        yield f'One ridge control: test RMSE {ridge["metrics"]["rmse"]:,.{digits}f}.'
        yield ""
        yield "| Recipe | Validation RMSE | Test RMSE · 42 / 7 / 123 | Test RMSE | Test MAE | Ramp wins | Fit s | Peak MiB | Saved KiB |"
        yield "|---|---:|---:|---:|---:|---:|---:|---:|---:|"
        for key, records in fits(task, data["tasks"][name]).items():
            s = models[MODELS[key]]
            rmse = s["rmse"]
            count = wins(models[MODELS["ramps"]]["rmse"], rmse)
            paired = "—" if key == "ramps" else f"{count}/3"
            size = median(r["model_bytes"] for r in records) / 1024
            yield (f'| {MODELS[key]} | {s["validation"][0]:,.{digits}f} | {numbers(rmse[1:], digits)} '
                   f'| {rmse[0]:,.{digits}f} ± {pstdev(rmse[1:]):,.{digits}f} | {s["mae"][0]:,.{digits}f} '
                   f'| {paired} | {s["fit"][0]:.3f} | {s["peak"][0]:.2f} | {size:.2f} |')
    yield ""
    yield "## Paired serving comparison"
    yield ""
    yield "288 fresh processes, 184,320 timed requests. TabRivet `6da4a14` and both"
    yield "in-place C APIs use the first 64 validation rows, already encoded. One thread."
    yield "Median of eight worker orders per seed, then median across seeds. Times in µs."
    yield "Δ is the median within-order difference in batch p95 from scalar TabRivet,"
    yield "summarized in the same order. Wins count seed medians below each tree version;"
    yield "the protocol requires all three to call a recipe faster."
    yield ""
    yield "| Split | Model | 1 p95 | 64 p95 · 42 / 7 / 123 | 64 p95 | Δ vs scalar | 64 p99 | MiB | Wins vs 3.2.0 | Wins vs 3.4.1 |"
    yield "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    for name, item in view.items():
        models = item["models"]
        for key, title in MODELS.items():
            s = models[title]
            # Eight orders can give half-nanosecond medians. Round the exact
            # decimal µs just as the chart's half-even formatter does.
            batch = [Decimal(str(v)) for v in s["batch"]]
            delta = median(by_seed(data["tasks"][name], "rounds",
                                   lambda r: r[key]["batch_ns"][1] - r["scalar"]["batch_ns"][1])) / 1000
            counts = "— | —" if key in VERSIONS else " | ".join(
                f'{wins(s["batch"], models[MODELS[v]]["batch"])}/3' for v in VERSIONS)
            single, tail = (Decimal(str(s[k][0])) for k in ("single", "tail"))
            yield (f'| {item["label"]} | {title} | {single:.3f} | {numbers(batch[1:], 3)} '
                   f'| {batch[0]:.3f} | {Decimal(str(delta)):+.3f} | {tail:.3f} | {s["rss"][0]:.2f} | {counts} |')
    if samples is not None:
        yield from stability.report(samples, view, MODELS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--input", type=Path, help="print a private fit and serving replay")
    mode.add_argument("--stability", type=Path, help="print a resampling replay for the published fits")
    mode.add_argument("--write", action="store_true")
    args = parser.parse_args()
    study = read(HERE / "results.json")
    data = read(args.input or HERE / "combined.json")
    validate(data, study, published=not args.input)
    samples = None if args.input else read(args.stability or HERE / "stability.json")
    view = chart(data, study, samples)
    text = "\n".join(report(data, study, view, samples)) + "\n"
    if args.input or args.stability:
        print(text, end="")
    else:
        for file, body in ((HERE / "combined-scores.md", text),
                           (DESIGN / "bench-combined.json", json.dumps(view, allow_nan=False, separators=(",", ":")) + "\n")):
            if args.write:
                file.write_text(body, encoding="utf-8")
            else:
                check(file.read_text(encoding="utf-8") == body, f"stale {file.name}")
        print("Expanded inputs: 18 new fits, 36 deployments, 288 serving processes, 15 paired ranges and chart verified")
