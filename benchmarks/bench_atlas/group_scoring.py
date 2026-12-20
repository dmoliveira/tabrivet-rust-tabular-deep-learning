"""Check CSV scoring with automatic groups against identical explicit weights."""
import argparse
from collections import Counter
import csv
from io import StringIO
import json
from math import fsum, isfinite
from pathlib import Path
from statistics import median
import subprocess
from time import perf_counter

import combined_report as combined
from evidence import HERE, SEEDS, check, read, sha, valid_sha
from report import DESIGN, NAMES

ORDERS = (("column", "groups"), ("groups", "column"))
FLAGS = {"column": ("--weight-column", "share"), "groups": ("--equal-groups", "unit")}


def inputs():
    return {k: sha(HERE / k) for k in ("group-scoring.md", "stability.json", "combined.json", "results.json")}


def references():
    study = read(HERE / "results.json")
    data, samples = read(HERE / "combined.json"), read(HERE / "stability.json")
    combined.validate(data, study, published=True)
    models = {k: combined.fits(study["followup"][k], group) for k, group in data["tasks"].items()}
    combined.stability.validate(samples, models)
    return study, models, samples["tasks"]


def measure(cli, labels, scores, name, mode, count, audit):
    path = labels.parent / f"{name}-{mode}.json"
    if not audit:
        cmd = [cli, "score-predictions", labels, "--scores", scores, "--row-id", "id",
               "--target", "target", "--prediction", "estimate", *FLAGS[mode]]
        start = perf_counter()
        raw = subprocess.check_output(cmd, timeout=30)
        wall = perf_counter() - start
        with path.open("x", encoding="utf-8") as file:
            json.dump({"wall_s": wall, "report": json.loads(raw)}, file, allow_nan=False)
    saved = read(path)
    result = saved["report"]
    cost = [result.pop("elapsed_seconds"), saved["wall_s"], result.pop("peak_rss_bytes")]
    result.pop("peak_rss_mib")
    if mode == "groups":
        check(result.pop("group_column") == "unit" and result.pop("groups") == count, "group mode")
    else:
        check(result.pop("weight_column") == "share", "weight mode")
    return cost, result


def export(path, header, rows, audit):
    file = StringIO()
    writer = csv.writer(file, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    expected = file.getvalue().encode()
    if not audit:
        with path.open("xb") as dest:
            dest.write(expected)
    check(path.read_bytes() == expected, f"changed export: {path.name}")
    return sha(path)


def check_units(path, index, y, counts):
    weights = {key: [] for key in counts}
    with path.open(newline="", encoding="utf-8") as file:
        for i, (row, group, target) in enumerate(zip(csv.DictReader(file), index, y, strict=True)):
            check(int(row["id"]) == i and int(row["unit"]) == group
                  and float(row["target"]) == target, "misaligned labels")
            weights[group].append(float(row["share"]))
    for group, values in weights.items():
        check(len(values) == counts[group] and min(values) == max(values)
              and abs(fsum(values) - 1) <= 1e-10, "unequal group weight")


def collect(args):
    from stability import groups, score_files
    from splits import resolve

    args.expanded, args.combined = resolve(args.expanded), resolve(args.combined)
    root, cli = resolve(args.output), args.cli.resolve(strict=True)
    study, models, samples = references()
    prior = read(HERE / "sensitivity.json")["tasks"]
    data = dict(inputs=inputs(), cli=sha(cli), tasks={})
    if not args.audit:
        root.mkdir(parents=True)
    for name, recipes in models.items():
        task = study["followup"][name]
        index = groups(args.expanded / name, task, study["main"][name], prior[name])
        counts = Counter(index)
        effective = len(counts) ** 2 / fsum(1 / n for n in counts.values())
        weight_stats = dict(rows=len(index), positive_rows=len(index), zero_rows=0,
                            min_positive=1 / max(counts.values()), max_weight=1 / min(counts.values()))
        folder = root / name
        if not args.audit:
            folder.mkdir()
        labels = folder / "labels.csv"
        entries = []
        for key, fit, y, prediction in score_files(args, task, recipes, index):
            if not entries:
                targets = y.copy()
                label_hash = export(labels, ["id", "unit", "target", "share"],
                                    ((i, g, float(y[i]), 1 / counts[g]) for i, g in enumerate(index)), args.audit)
                check_units(labels, index, y, counts)
            check((targets == y).all(), "targets changed between fits")
            seed = fit["seed"]
            tag = f"{key}-{seed}"
            scores = folder / (tag + ".csv")
            score_hash = export(scores, ["id", "estimate"], enumerate(map(float, prediction)), args.audit)
            pairs, reference = [], None
            for i, order in enumerate(ORDERS):
                pair = {}
                for mode in order:
                    pair[mode], result = measure(cli, labels, scores, f"{tag}-{i}", mode, len(counts), args.audit)
                    if reference is None:
                        reference = result
                    check(result == reference and result["kind"] == "regression"
                          and result["input_sha256"] == label_hash and result["scores_sha256"] == score_hash,
                          "metrics, weight summary or CSV mismatch")
                    expected = samples[name]["equal"][key][SEEDS.index(seed)]
                    check(abs(result["rmse"] - expected) <= 1e-9
                          and weight_stats.items() <= result.items()
                          and abs(result["effective_rows"] - effective) <= 1e-9
                          and abs(result["weight_sum"] - len(counts)) <= 1e-10, "unit normalization")
                pairs.append(pair)
            entries.append(dict(model=key, seed=seed, scores=score_hash, rmse=result["rmse"],
                                mae=result["mae"], r2=result["r2"], pairs=pairs))
        check(sha(cli) == data["cli"], "scoring binary changed")
        data["tasks"][name] = dict(labels=label_hash, rows=result["rows"], mass=result["weight_sum"],
                                  effective=result["effective_rows"], files=entries)
        print(name, len(entries), "files, four matching scores per file", flush=True)
    validate(data, study, models, samples)
    path = root / "group-scoring.json"
    if args.audit:
        retained = read(path)
        validate(retained, study, models, samples)
        check(retained == data, "summary differs from private reports")
    else:
        with path.open("x", encoding="utf-8") as f:
            json.dump(data, f, allow_nan=False, separators=(",", ":"))
            f.write("\n")


def validate(data, study, models, samples):
    check(data["inputs"] == inputs() and valid_sha(data["cli"]) and list(data["tasks"]) == list(models),
          "scoring inputs")
    for name, task in data["tasks"].items():
        expected = samples[name]
        check(task["rows"] == study["followup"][name]["partitions"]["test"]["rows"]
              and valid_sha(task["labels"]) and abs(task["mass"] - expected["units"]) <= 1e-10
              and 1 <= task["effective"] <= task["rows"], "scoring dimensions")
        schedule = [(key, seed) for key in models[name] for seed in SEEDS]
        for (key, seed), f in zip(schedule, task["files"], strict=True):
            check((key, seed) == (f["model"], f["seed"]) and valid_sha(f["scores"])
                  and abs(f["rmse"] - expected["equal"][key][SEEDS.index(seed)]) <= 1e-9
                  and 0 < f["mae"] <= f["rmse"] and isfinite(f["r2"]) and f["r2"] <= 1, "scored file")
            for order, pair in zip(ORDERS, f["pairs"], strict=True):
                check(tuple(pair) == order, "scoring order")
                for inner, wall, peak in pair.values():
                    check(0 < inner <= wall < float("inf") and type(peak) is int and peak > 0, "scoring costs")


def report(data):
    validate(data, *references())
    yield "Explicit weights → automatic group counts. Δ is automatic minus explicit"
    yield "within each pair. Score and wall times are in milliseconds, peak RSS in MiB."
    yield ""
    yield "| Test | Rows | Score ms | Δ ms | Wall ms | Δ ms | Peak MiB | Δ MiB |"
    yield "|---|---:|---:|---:|---:|---:|---:|---:|"
    for name, task in data["tasks"].items():
        columns = []
        for i, scale in enumerate((1000, 1000, 1 / 2**20)):
            def middle(value):
                return scale * median(median(value(p) for p in f["pairs"]) for f in task["files"])
            before = middle(lambda p: p["column"][i])
            after = middle(lambda p: p["groups"][i])
            delta = middle(lambda p: p["groups"][i] - p["column"][i])
            columns.append(f"{before:.3f} → {after:.3f} | {delta:+.3f}")
        yield f'| {NAMES[name]} | {task["rows"]:,} | ' + " | ".join(columns) + " |"
    yield ""
    yield "Range of paired changes across the 12 files per test, after combining"
    yield "both orders for each file:"
    yield ""
    yield "| Test | Δ score ms | Δ wall ms | Δ peak MiB |"
    yield "|---|---:|---:|---:|"
    for name, task in data["tasks"].items():
        ranges = []
        for i, scale in enumerate((1000, 1000, 1 / 2**20)):
            values = [scale * median(p["groups"][i] - p["column"][i] for p in f["pairs"])
                      for f in task["files"]]
            ranges.append(f"{min(values):+.3f} to {max(values):+.3f}")
        yield f"| {NAMES[name]} | " + " | ".join(ranges) + " |"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--input", type=Path, help="print a private replay")
    job = parser.add_subparsers().add_parser("collect")
    job.add_argument("--audit", action="store_true", help="recheck saved exports and all reports without timing")
    job.add_argument("cli", type=Path)
    for arg in ("expanded", "combined", "output"):
        job.add_argument(arg)
    args = parser.parse_args()
    if hasattr(args, "cli"):
        check(not args.write and not args.input, "use collect alone")
        collect(args)
    else:
        text = "\n".join(report(read(args.input or HERE / "group-scoring.json"))) + "\n"
        path = DESIGN / "bench-group-scoring.md"
        if args.input:
            print(text, end="")
        elif args.write:
            path.write_text(text, encoding="utf-8")
        else:
            check(path.read_text(encoding="utf-8") == text, "stale group scoring table")
            print("36 prediction summaries, equal-unit RMSE and 144 CSV scoring costs verified")
