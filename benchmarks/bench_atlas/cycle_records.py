"""Reduce a pass to portable evidence and check the per-fit comparisons offline."""
import hashlib
from datetime import datetime, timedelta
import json
import math
import re
from statistics import mean, pstdev

from companions import SPECIAL, published_tracks, validate_tracks
from cycle import (COMPANIONS, EVENTS, EXAMPLES, JOBS, MAIN, VECTORS,
                   check_fit_cpu, evidence, history, preflight)
from cycles.companion_times import phases as companion_phases
from evidence import FOLLOW, HERE, check, read, sha, valid_sha
from ieee_report import minimum_elapsed_ns


def fingerprint(item):
    raw = json.dumps(item, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def positive(value):
    return type(value) in (int, float) and 0 < value < math.inf


def signature(task):
    matrices = {k: [task[k]["hashes"], task[k]["width"]]
                for k in ("input", "ramp_input") if k in task}
    return fingerprint([task["partitions"], task["source_sha256"], matrices])


def clocks(folder, task):
    """Recompute nearest ranks from all timed calls, including the Python boundary."""
    hashes, walls = [], []
    for row in task["runs"]:
        seed = row["seed"]
        path = folder / (row["engine"] + (f"-{seed}" if seed else ""))
        raw = read(path / "serve.json")
        saved = row["serving"]
        times = [raw["load_ns"], raw["first_ns"], *raw["single"], *raw["batch"]]
        check(all(type(t) is int and t > 0 for t in times) and sum(times) <= raw["wall_s"] * 1e9,
              "impossible process time")
        check(all(raw[k] == saved[k] for k in ("load_ns", "first_ns", "peak_rss_bytes")),
              "serving identity")
        for key, n in (("single", 512), ("batch", 128)):
            ordered = sorted(raw[key])
            check(len(ordered) == n and saved[key + "_ns"] ==
                  [ordered[(n * q + 99) // 100 - 1] for q in (50, 95, 99)], "request quantiles")
        fit = read(path / "fit.json")
        if "validation_loss" in fit:
            curve = fit.pop("validation_loss")
            check(len(curve) == fit["epochs"] and fit["selected"] == 1 + curve.index(min(curve)),
                  "checkpoint drift")
            fit["minimum"] = min(curve)
        check(("cpu_s" in fit) == ("cpu_s" in row["fit"])
              and all(row["fit"][key] == val for key, val in fit.items()), "fit record mismatch")
        scores = read(path / "score.json")
        check(scores["rows"] == task["partitions"]["test"]["rows"] and positive(scores["wall_s"]),
              "wrong test export length or wall time")
        hashes.append([sha(path / f"{k}.json") for k in ("fit", "score", "serve")])
        walls.append([scores["wall_s"], raw["wall_s"]])
    return dict(sha256=fingerprint(hashes), score_serve_s=walls)


def scalar_scores(row):
    return {k: v for k, v in row["metrics"].items() if type(v) in (float, int)}


def trial(row):
    fit = row["fit"]
    costs = {k: fit[k] for k in ("wall_s", "peak_rss_bytes")}
    if "cpu_s" in fit:
        costs["cpu_s"] = fit["cpu_s"]
    key = "content_sha256" if row["engine"] in ("native", "ramps") else "model_sha256"
    return dict(engine=row["engine"], seed=row["seed"], metrics=scalar_scores(row),
                answers=row["answers_sha256"], model=fit[key], model_bytes=row["model_bytes"],
                selected=fit.get("selected"), epochs=fit.get("epochs"),
                fit=costs, serving=row["serving"], probe=row["probe"])


def supervised(task, original, folder):
    for row, old in zip(task["runs"], original["runs"], strict=True):
        check(row["fit"].get("recipe_sha256") == old["fit"].get("recipe_sha256"), "recipe drift")
        if row["answers_sha256"] == old["answers_sha256"]:
            check(row["metrics"] == old["metrics"], "same predictions but different metrics")
    return dict(primary=task["primary"], inputs=signature(task), clocks=clocks(folder, task),
                preparation_s=task["preparation_s"], runs=[trial(row) for row in task["runs"]])


def process_record(folder):
    path = folder / "process.json"
    if not path.exists():
        return None
    record = read(path)
    note = folder.with_name(folder.name.replace("attempt-", "allocator-") + ".json")
    if note.exists():
        record["allocator"] = read(note)
    return record


def collect(root, reference):
    preflight(root, reference)
    data = dict(manifest=read(root / "pass.json"), samples=read(root / "samples.json"),
                processes={}, failures={}, main={}, followup={}, companions={})
    for name in ("samples", "inventory"):
        check(sha(root / f"{name}.json") == data["manifest"][name], f"changed {name}")
    for job in JOBS:
        prior, folder = history(root, job)
        if prior:
            data["failures"][job] = [process_record(path) for path in prior]
        if folder is None:
            continue
        process = process_record(folder)
        result = evidence(job, folder, reference)
        check(result == read(folder / "result.json"), f"{job}: changed private evidence")
        data["processes"][job] = dict(**process, receipt=sha(folder / "receipt.json"))
        if job in COMPANIONS:
            data["companions"][job] = result
        else:
            group = "main" if job in MAIN else "followup"
            for name, task in result.items():
                data[group][name] = supervised(task, reference[group][name], folder / "work" / name)
    return data


def validate_trial(row, old, *, fit_cpu=None):
    expected = trial(old)
    fit_fields = expected["fit"].keys()
    if fit_cpu is not None:
        check_fit_cpu(row["fit"], fit_cpu)
        fit_fields = fit_fields | {"cpu_s"}
    check(row.keys() == expected.keys() and row["fit"].keys() == fit_fields
          and all(row[k].keys() == expected[k].keys() for k in ("metrics", "serving", "probe"))
          and all(row[k] == expected[k] for k in ("engine", "seed")), "wrong trial or metrics")
    check(valid_sha(row["answers"]) and valid_sha(row["model"]), "missing score or model identity")
    scores = row["metrics"]
    if row["answers"] == expected["answers"]:
        check(scores == expected["metrics"], "identical predictions but changed score")
    for key, value in scores.items():
        check(type(value) in (int, float) and math.isfinite(value), "non-finite score")
        if key in ("accuracy", "brier", "ap", "auc", "macro_f1"):
            check(0 <= value <= 1, key)
        elif key == "gini":
            check(value == 2 * scores["auc"] - 1, "Gini")
        else:
            check(value >= 0, key)
    if "mae" in scores:
        check(scores["mae"] <= scores["rmse"], "regression scores")
    if row["engine"] == "linear":
        check(row["selected"] is None and row["epochs"] is None, "linear checkpoint")
    else:
        check(all(type(row[k]) is int for k in ("selected", "epochs"))
              and 1 <= row["selected"] <= row["epochs"] <= (200 if row["engine"] == "tree" else 80),
              "checkpoint")
    probe = row["probe"]
    check(type(probe["decisions_changed"]) is int and probe["decisions_changed"] == 0
          and type(probe["max_abs"]) in (int, float) and math.isfinite(probe["max_abs"])
          and 0 <= probe["max_abs"] and type(probe["outside_tolerance"]) is int
          and 0 <= probe["outside_tolerance"] <= 129 * max(1, len(old["metrics"].get("confusion", [])))
          and (not probe["outside_tolerance"] or probe["max_abs"] > 1e-6)
          and (row["engine"] == "linear" or probe == expected["probe"]), "probe mismatch")
    serve = row["serving"]
    check(positive(row["fit"]["wall_s"]) and all(type(v) is int and v > 0 for v in (
        row["fit"]["peak_rss_bytes"], row["model_bytes"], serve["first_ns"],
        serve["load_ns"], serve["peak_rss_bytes"])), "training or serving cost")
    for key in ("single_ns", "batch_ns"):
        p = serve[key]
        check(len(p) == 3 and all(type(v) is int for v in p) and 0 < p[0] <= p[1] <= p[2],
              "invalid quantiles")


def check_fields(record, baseline):
    """Companion results may change, but never export additional fields or lists."""
    if isinstance(baseline, dict):
        check(record.keys() == baseline.keys(), "unexpected companion fields")
        for key, old in baseline.items():
            check_fields(record[key], old)
    elif isinstance(baseline, list):
        for val, old in zip(record, baseline, strict=True):
            check_fields(val, old)
    elif type(baseline) in (float, int):
        check(type(record) in (float, int) and math.isfinite(record), "non-numeric companion value")
    elif isinstance(baseline, str):
        check(isinstance(record, str) and (record == baseline or valid_sha(record)
              or re.fullmatch(r"[\w. +:-]{1,64}", record)), "unexpected companion text")
    else:
        check(record is baseline, "expected verified flag or missing measurement")


def companions(data, reference):
    records = data["companions"]
    prior = published_tracks()
    # The pilot's original report also lists three manually recorded build labels.
    for key in ("cpu", "rustc", "tabrivet"):
        prior["pilot"].pop(key, None)
    for key, rec in records.items():
        old = prior[key]
        check_fields(rec, old)
        if key in SPECIAL:
            for row, base in zip(rec["trials"], old["trials"], strict=True):
                check(all(row.get(k) == base.get(k) for k in
                          ("method", "seed", "fold", "train", "test", "scored", "streamed", "warmup"))
                      and 0 < row["fit_s"] and 0 < row["rows_s"], "specialist split or time")
            for method, summary in rec["mean_sd"].items():
                for stat, values in summary.items():
                    group = [r[stat] for r in rec["trials"] if r["method"] == method]
                    check(all(math.isclose(x, y, abs_tol=1e-9) for x, y in
                              zip((mean(group), pstdev(group)), values, strict=True)), "trial summary")
        elif key in EVENTS:
            check(all(rec["data"][k] == old["data"][k] for k in ("train", "test", "validation", "catalogue"))
                  and rec["performance"]["native_request_ns"]["n"] == rec["quality"]["all"]["requests"]
                  == old["quality"]["all"]["requests"], "event request counts")
            q = rec["quality"]["all"]
            check(q["targets"] == old["quality"]["all"]["targets"] and 0 <= q["reachable"] <= q["targets"]
                  and q["reachable"] / q["targets"] == q["target_coverage"]
                  and all(0 <= q[k] <= 1 for k in ("native_recall", "native_ndcg", "pop_recall", "pop_ndcg")),
                  "event target coverage or quality")
        elif key in VECTORS:
            check(all(rec[k] == old[k] for k in ("base", "dimensions", "queries", "batch", "callers"))
                  and 0 <= rec["total_hits"] <= rec["queries"] * 10, "vector split")
        elif key == "m5":
            check(sum(r["series"] for r in rec["levels"].values()) == rec["all_series"] == 42840
                  and all(rec[k] == old[k] for k in ("bottom_series", "history_days", "horizon")), key)
        elif key == "click":
            check(all(rec[k] == old[k] for k in ("rows", "shards", "positives", "categorical_nulls",
                                                  "numeric_nulls", "log_loss", "fit_s")), key)
        elif key == "beir":
            check(rec["sha256"]["worker"] == data["manifest"]["workers"]["scifact_direct"]
                  and rec["queries"] == 300 and rec["documents"] == 5183, "SciFact identity")
        elif key == "pilot":
            check(rec["rows"] == old["rows"] and rec["positives"] == old["positives"]
                  and rec["engines"]["xgboost"]["version"] == "3.4.1"
                  and rec["engines"]["sklearn"]["version"] == data["manifest"]["packages"]["scikit-learn"],
                  "pilot split or version")
            n = rec["rows"][-1]
            for row in rec["engines"].values():
                check(0 <= row["roc_auc"] <= 1 and 0 <= row["accuracy"] <= 1 and row["logloss"] >= 0
                      and round(row["accuracy"] * n) / n == row["accuracy"]
                      and min(row["infer_s"], row["fit_s"], row["peak_rss_bytes"]) > 0
                      and math.isclose(n / row["infer_s"], row["test_rows_s"], rel_tol=1e-12),
                      "pilot score or throughput")
        elif key == "dense":
            check(rec["partitions"] == old["partitions"], "dense split")
            validate_trial(trial(rec["run"]), old["run"])
        elif key == "uplift":
            check(rec["results"]["strata"] == old["results"]["strata"], "uplift strata")
    if set(records) == set(COMPANIONS):
        validate_tracks(reference, records, data["samples"])


def check_processes(data):
    manifest = data["manifest"]
    limit, reserve = (v * 2**20 for v in manifest["guard_mib"])
    intervals = []
    for key in data["processes"].keys() | data["failures"].keys():
        failures = data["failures"].get(key, [])
        attempts = [*failures, data["processes"].get(key)]
        prior = None
        for i, p in enumerate(attempts):
            if p is None:
                continue  # unsealed attempt or job not completed yet
            success = i == len(failures)
            fields = {"started", "exit", "stop", "wall_s", "samples", "sampled_group_bytes",
                      "minimum_free_bytes"}
            if success:
                fields.add("receipt")
                check(valid_sha(p["receipt"]) and p["exit"] == 0 and p["stop"] is None
                      and p["sampled_group_bytes"] < limit and p["minimum_free_bytes"] >= reserve, key)
            if "allocator" in p:
                fields.add("allocator")
                settings = p["allocator"]
                check(manifest["system"][0] == "Darwin" and settings
                      and settings.keys() <= {"MallocLargeCache", "MallocAggressiveMadvise",
                                              "MallocSpaceEfficient"}
                      and all(v in ("0", "1") for v in settings.values()), "unexpected allocator settings")
            check(p.keys() == fields and type(p["exit"]) is int and positive(p["wall_s"])
                  and all(type(p[k]) is int and p[k] >= 0 for k in
                          ("samples", "sampled_group_bytes", "minimum_free_bytes"))
                  and (p["samples"] or p["sampled_group_bytes"] == 0), "process measurements")
            if p["stop"] == "group RSS":
                check(p["sampled_group_bytes"] >= limit, "unexplained RSS stop")
            elif p["stop"] == "disk reserve":
                check(p["minimum_free_bytes"] < reserve, "unexplained disk stop")
            else:
                check(p["stop"] in (None, "host pressure", "wall limit"), "unknown stop condition")
            start = datetime.fromisoformat(p["started"])
            check(start.utcoffset() == timedelta() and (prior is None or prior <= start), "attempt order")
            prior = start + timedelta(seconds=p["wall_s"])
            intervals.append((start, prior))
    intervals.sort()
    check(all(a[1] <= b[0] for a, b in zip(intervals, intervals[1:])), "overlapping jobs")


def check_manifest(manifest):
    # A pass exports runtime versions and build hashes, never a worker's
    # environment, file locations or unfiltered execution metadata.
    packages = manifest["packages"]
    fields = {"revision", "system", "python", "packages", "workers", "inventory",
              "samples", "baseline", "drivers", "guard_mib"}
    if "fit_cpu" in manifest:
        fields.add("fit_cpu")
        clock = manifest["fit_cpu"]
        check(isinstance(clock, dict) and clock.keys() == {"clock", "logical_cpus"}
              and clock["clock"] == "RUSAGE_CHILDREN" and type(clock["logical_cpus"]) is int
              and clock["logical_cpus"] > 0, "fit CPU clock")
    check(manifest.keys() == fields
          and len(manifest["system"]) == 2 and manifest["system"][0] in ("Darwin", "Linux")
          and re.fullmatch(r"[\w.-]{1,32}", manifest["system"][1])
          and packages.keys() == {"numpy", "pandas", "scipy", "scikit-learn", "duckdb", "h5py"}
          and all(re.fullmatch(r"\d[\w.+-]{0,63}", v) for v in (manifest["python"], *packages.values()))
          and re.fullmatch("[0-9a-f]{40}", manifest["revision"])
          and manifest["baseline"] == sha(HERE / "results.json")
          and packages["scikit-learn"] == "1.8.0"
          and len(manifest["guard_mib"]) == 2
          and all(type(n) is int and n > 0 for n in manifest["guard_mib"])
          and all(valid_sha(manifest[k]) for k in ("inventory", "samples", "drivers")), "pass identity")
    workers = manifest["workers"]
    check(set(workers) == {"cli", "previous_cli", "previous_native", *EXAMPLES, "3.4.1", "3.2.0"}
          and all(map(valid_sha, workers.values())) and workers["cli"] != workers["previous_cli"]
          and workers["3.2.0"] != workers["3.4.1"], "release identities")


def validate(data, reference, *, partial=False):
    check(set(data) == {"manifest", "samples", "processes", "failures", "main", "followup", "companions"},
          "unexpected pass fields")
    check_manifest(data["manifest"])
    samples = read(HERE / "samples.json")
    check(data["samples"].keys() == samples.keys(), "parser coverage")
    for key, row in data["samples"].items():
        check(row.keys() == samples[key].keys() and all(
            positive(v) if k in ("peak_bytes", "parse_s") else v == samples[key][k]
            for k, v in row.items()), key)
    jobs = set(data["processes"])
    check((jobs <= set(JOBS) if partial else jobs == set(JOBS))
          and set(data["main"]) == jobs.intersection(MAIN)
          and set(data["companions"]) == jobs.intersection(COMPANIONS)
          and list(data["followup"]) == (FOLLOW if "followup" in jobs else []), "incomplete coverage")
    check(data["failures"].keys() <= set(JOBS) and all(data["failures"].values()), "failure ledger")
    companions(data, reference)
    check_processes(data)
    for job, record in data["companions"].items():
        companion_phases(job, record, data["processes"][job]["wall_s"])
    check(len({p["receipt"] for p in data["processes"].values()}) == len(jobs), "reused job receipt")
    seen = set()
    for group in ("main", "followup"):
        for name, task in data[group].items():
            old = reference[group][name]
            check(task.keys() == {"primary", "inputs", "clocks", "preparation_s", "runs"}
                  and task["clocks"].keys() == {"sha256", "score_serve_s"}
                  and task["primary"] == old["primary"] and positive(task["preparation_s"])
                  and signature(old) == task["inputs"]
                  and valid_sha(task["clocks"]["sha256"]), f"{name}: inputs or clocks")
            digest = task["clocks"]["sha256"]
            check(digest not in seen, f"{name}: reused split clocks")
            seen.add(digest)
            walls = task["clocks"]["score_serve_s"]
            for row, base, (score_s, serve_s) in zip(task["runs"], old["runs"], walls, strict=True):
                validate_trial(row, base, fit_cpu=data["manifest"].get("fit_cpu"))
                clock = row["serving"]
                minimum = (clock["load_ns"] + clock["first_ns"]
                           + minimum_elapsed_ns(512, clock["single_ns"])
                           + minimum_elapsed_ns(128, clock["batch_ns"]))
                check(positive(score_s) and positive(serve_s) and minimum <= serve_s * 1e9,
                      "impossible serving time")
    for job in jobs.intersection([*MAIN, "followup"]):
        tasks = data["followup"].values() if job == "followup" else [data["main"][job]]
        elapsed = sum(t["preparation_s"] + sum(r["fit"]["wall_s"] for r in t["runs"])
                      + sum(a + b for a, b in t["clocks"]["score_serve_s"]) for t in tasks)
        check(elapsed <= data["processes"][job]["wall_s"], "impossible total fit time")
