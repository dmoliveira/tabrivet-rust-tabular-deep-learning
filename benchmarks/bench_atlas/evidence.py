"""Pack aggregate evidence and validate its internal consistency without ML dependencies."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
BASE = "cancer bank fraud cover fashion har news imdb movies bike housing concrete mixtures".split()
EXTRA = "adult ecg energy_heat energy_cool ames mol".split()
SCALE = "credit santander porto ieee rossmann olist taxi rel cifar arxiv esc1 esc2 esc3 esc4 esc5".split()
FOLLOW = "ecg bike concrete mixtures housing".split()
# Compact jobs give the supervisor temporary inputs to remove after a stop.
COMPACT_JOBS = set(BASE + EXTRA + SCALE + ["dense"]) - set(FOLLOW)
RAMPS = {"bank", "cover", "bike", "housing", "concrete", "mixtures"}
SEEDS = [42, 7, 123]
VERSIONS = ("3.2.0", "3.4.1")
PROTOCOLS = ("../bench-atlas-protocol.md", "extras.md", "scale.md", "sensors.md", "followup.md")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source(task):
    if task.startswith("esc"):
        return "esc"
    return "concrete" if task == "mixtures" else task.split("_")[0]


def extract(folder, *, follow=False):
    # Whitelist split metadata. Never publish labels, IDs, predictions, fitted
    # preprocessing parameters or the paths in a worker log.
    split = read(folder / "split.json")
    keys = ("id", "revision", "primary", "classes", "features", "missing", "partitions",
            "source_bytes", "source_sha256", "outer", "preparation_s", "exclusions",
            "test_matching_outer_train", "validation_matching_fit", "shared_recording_counts")
    task = {k: split[k] for k in keys if k in split}
    if "shared_recording_ids" in split:
        task["shared_recording_counts"] = {k: len(v) for k, v in split["shared_recording_ids"].items()}
    for path, key in [(folder, "input"), (folder / "ramps", "ramp_input")]:
        if key == "input" or (not follow and folder.name in RAMPS):
            task[key] = read(path / "encoded.json")
    task["runs"] = read(folder / "results.json")
    if not (follow and folder.name == "ecg"):
        task["inplace"] = [read(folder / f"xgb-{v}.json") for v in VERSIONS]
    return task


def pack(inventory, study, followup):
    catalogue = {}
    for row in read(inventory):
        check(not row["issues"] and not (row["prepared"] or {}).get("shared_ids")
              and not (row["prepared"] or {}).get("shared_groups"), row["id"])
        catalogue[row["id"]] = {k: row[k] for k in (
            "name", "rank", "revision", "status", "source_bytes", "files", "hash_provenance",
            "sample_files_receipt_verified", "prepared_files_checked", "prepared", "benchmark") if k in row}
    return dict(protocols={k: sha(HERE / k) for k in PROTOCOLS}, catalogue=catalogue,
                main={t: extract(study / t) for t in BASE + EXTRA + SCALE},
                followup={t: extract(followup / t, follow=True) for t in FOLLOW})


def valid_sha(value):
    return re.fullmatch("[0-9a-f]{64}", value) is not None


def exact(comparison):
    return all(comparison[k] == 0 for k in ("max_abs", "decisions_changed", "outside_tolerance"))


def check_auc_pairs(auc, negatives, positives, name):
    # Every positive/negative pair contributes zero, half (tie) or one.
    check(all(type(n) is int and n > 0 for n in (negatives, positives)), f"{name} test classes")
    units = 2 * negatives * positives
    check(type(auc) in (int, float) and 0 <= auc <= 1
          and abs(auc - round(auc * units) / units) <= 1e-12,
          f"{name} AUC inconsistent with test pair count")


def scores(metrics, counts):
    cm = metrics["confusion"]
    n = sum(counts)
    check([sum(row) for row in cm] == counts and all(len(row) == len(cm) for row in cm)
          and all(x >= 0 for row in cm for x in row), "confusion matrix")
    hits = [row[i] for i, row in enumerate(cm)]
    f1 = [2 * hit / max(1, total + sum(column))
          for hit, total, column in zip(hits, counts, zip(*cm))]
    check(abs(sum(hits) / n - metrics["accuracy"]) < 1e-12
          and abs(sum(f1) / len(f1) - metrics["macro_f1"]) < 1e-12, "classification scores")
    if "class_recall" in metrics:
        check(metrics["class_recall"] == [h / c for h, c in zip(hits, counts)], "class recall")


def validate_task(name, task, catalogue, original=None, *, full_schedule=False):
    item = catalogue[source(name)]
    check((name, item["revision"], item["source_bytes"]) ==
          (task["id"], task["revision"], task["source_bytes"]), name)
    check(sorted(task["source_sha256"]) == sorted(f["sha256"] for f in item["files"]), name)
    parts = task["partitions"]
    check(list(parts) == ["fit", "valid", "test"] and task["preparation_s"] > 0, name)
    for key, rows in parts.items():
        check(rows["rows"] > 0 and valid_sha(rows["ordered_ids_sha256"]), name)
        if name not in ("news", "imdb"):
            check(valid_sha(rows["csv_sha256"]), "CSV identity")
        if task["classes"]:
            check(len(rows["counts"]) == task["classes"] and sum(rows["counts"]) == rows["rows"], name)
        if original:
            check(rows["ordered_ids_sha256"] == original["partitions"][key]["ordered_ids_sha256"]
                  and rows["rows"] == original["partitions"][key]["rows"]
                  and task["input"]["hashes"][key + ".y"] == original["input"]["hashes"][key + ".y"],
                  "follow-up split or targets")
    check(len({p["ordered_ids_sha256"] for p in parts.values()}) == 3, "duplicated split")
    if original and name == "ecg":
        check(task["input"]["hashes"] == original["input"]["hashes"], "ECG input change")
    for key in ("input", "ramp_input"):
        if key == "ramp_input" and (original or name not in RAMPS):
            continue
        table = task[key]
        expected = [] if name in ("news", "imdb") else ["test"] if key == "ramp_input" else list(parts)
        check(table["width"] > 0 and list(table["encoding"]) == expected
              and "probe.f32" in table["hashes"] and all(map(valid_sha, table["hashes"].values())), key)
        for part, timing in table["encoding"].items():
            check(timing["rows"] == parts[part]["rows"] and timing["width"] == table["width"]
                  and min(timing["wall_s"], timing["peak_rss_bytes"]) > 0, "encode shape or cost")
    seeds = SEEDS[:1] if name in SCALE and not full_schedule else SEEDS
    engines = {"native": seeds}
    if not (original and name == "ecg"):
        engines.update(tree=seeds, linear=[None])
        check([r["version"] for r in task["inplace"]] == list(VERSIONS), "XGBoost runtime")
        for version in task["inplace"]:
            check([c["seed"] for c in version["checks"]] == seeds
                  and all(exact(c) for c in version["checks"]), "inplace replay")
    if not original and name in RAMPS:
        engines["ramps"] = seeds
    check(Counter((r["engine"], r["seed"]) for r in task["runs"]) ==
          Counter((e, s) for e, group in engines.items() for s in group), f"{name}: schedule")
    for row in task["runs"]:
        engine, m, fit, serve = row["engine"], row["metrics"], row["fit"], row["serving"]
        check(math.isfinite(m[task["primary"]]) and valid_sha(row["answers_sha256"]), name)
        check(min(row["model_bytes"], fit["wall_s"], fit["peak_rss_bytes"],
                  serve["peak_rss_bytes"], serve["first_ns"], serve["load_ns"]) > 0, name)
        for k in ("single_ns", "batch_ns"):
            p50, p95, p99 = serve[k]
            check(0 < p50 <= p95 <= p99, "latency order")
        if task["classes"]:
            scores(m, parts["test"]["counts"])
            if name == "porto":
                check(m["gini"] == 2 * m["auc"] - 1, "Gini")
            if name in ("news", "imdb"):
                sub = m["subset"]
                counts = [sum(row) for row in sub["confusion"]]
                check(sum(counts) == sub["rows"] == (7317 if name == "news" else 24877), "text subset")
                scores(sub, counts)
        else:
            check(0 <= m["mae"] <= m["rmse"], "regression scores")
        probe = row["probe"]
        check(not probe["decisions_changed"], "request labels")
        if engine == "linear":
            check(fit["version"] == "1.8.0" and valid_sha(fit["model_sha256"]), name)
            check(0 <= probe["outside_tolerance"] <= 129 * max(1, task["classes"])
                  and math.isfinite(probe["max_abs"]) and probe["max_abs"] >= 0, "invalid margin report")
            continue
        check(exact(probe) and 1 <= fit["selected"] <= fit["epochs"], "request or checkpoint")
        if engine == "tree":
            check(fit["version"] == [3, 4, 1] and valid_sha(fit["model_sha256"]), name)
        else:
            check(valid_sha(fit["content_sha256"]) and valid_sha(row["previous_sha256"]), name)
            if name in ("news", "imdb"):
                check(row["previous_sha256"] == row["answers_sha256"], "sparse replay")
            else:
                check(exact(row["raw_vs_encoded"]) and valid_sha(fit["recipe_sha256"])
                      and fit["validation"]["rows"] == parts["valid"]["rows"], f"{name}: encoded replay")


def validate(data):
    check(data["protocols"] == {k: sha(HERE / k) for k in PROTOCOLS}, "protocol drift")
    catalogue = data["catalogue"]
    check(len(catalogue) == 50 and [r["rank"] for r in catalogue.values()] == list(range(1, 51)),
          "catalogue coverage")
    files = [f for row in catalogue.values() for f in row["files"]]
    check(len(files) == 60 and sum(f["bytes"] for f in files) == 17493516889
          and all(valid_sha(f["sha256"]) for f in files), "source cache")
    check(Counter(r["status"] for r in catalogue.values()) ==
          dict(prepared=12, cache_only=32, sample_only=4, absent=1, frozen_ari=1), "availability")
    check(sum(r["sample_files_receipt_verified"] for r in catalogue.values()) == 13
          and sum(len(r["files"]) for r in catalogue.values() if r["hash_provenance"] == "receipt_only") == 8,
          "receipts")
    for name, row in catalogue.items():
        check(sum(f["bytes"] for f in row["files"]) == row["source_bytes"], name)
        if row["status"] == "prepared":
            expected = dict(csv=2, ids=2)
            if name == "har":
                expected["groups"] = 2
                check(row["prepared"]["shared_groups"] == 0, "participant overlap")
            check(row["prepared_files_checked"] == expected and row["prepared"]["shared_ids"] == 0,
                  f"{name}: prepared files or source IDs")
    check(list(data["main"]) == BASE + EXTRA + SCALE and list(data["followup"]) == FOLLOW,
          "missing task")
    for name, task in data["main"].items():
        validate_task(name, task, catalogue)
    for name, task in data["followup"].items():
        validate_task(name, task, catalogue, data["main"][name])
    for group in ("main", "followup"):
        runs = [r for task in data[group].values() for r in task["runs"]]
        print(group, len(data[group]), "tasks", dict(Counter(r["engine"] for r in runs)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("study", type=Path)
    parser.add_argument("followup", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = pack(args.inventory, args.study, args.followup)
    validate(data)
    with args.output.open("x", encoding="utf-8") as out:
        # One line per source or task, rather than one line per confusion cell.
        out.write("{\n")
        for i, (section, records) in enumerate(data.items()):
            if i:
                out.write(",\n")
            out.write(f'  "{section}": {{\n')
            out.write(",\n".join(f'    "{k}": ' + json.dumps(v, allow_nan=False, separators=(",", ":"))
                                 for k, v in records.items()))
            out.write("\n  }")
        out.write("\n}\n")
