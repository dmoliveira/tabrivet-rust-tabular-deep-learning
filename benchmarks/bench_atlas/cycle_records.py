"""Reduce a pass to portable evidence and check the per-fit comparisons offline."""
import math
import re
from statistics import mean, pstdev

from companions import SPECIAL, published_tracks, validate_tracks
from cycle import (COMPANIONS, EVENTS, EXAMPLES, JOBS, MAIN, TEMPORAL, VECTORS,
                   check_fit_cpu, evidence, history, preflight)
from cycle_clocks import REQUEST_HASHES, check_requests, clocks, fingerprint, positive
from cycle_timeline import PROCESS_CLOCK, check_order, finish, observe_handoff, utc
from cycles.companion_times import phases as companion_phases
from cycles.event_replay import check_replay
from cycles.session_replay import check_sessions
from cycles.vector_replay import check_search
from evidence import FOLLOW, HERE, check, read, sha, valid_sha
from request_clocks import clocks as request_time


def signature(task):
    matrices = {k: [task[k]["hashes"], task[k]["width"]]
                for k in ("input", "ramp_input") if k in task}
    return fingerprint([task["partitions"], task["source_sha256"], matrices])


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


def supervised(task, original, folder, *, requests=False):
    for row, old in zip(task["runs"], original["runs"], strict=True):
        check(row["fit"].get("recipe_sha256") == old["fit"].get("recipe_sha256"), "recipe drift")
        if row["answers_sha256"] == old["answers_sha256"]:
            check(row["metrics"] == old["metrics"], "same predictions but different metrics")
    return dict(primary=task["primary"], inputs=signature(task), clocks=clocks(folder, task, requests=requests),
                preparation_s=task["preparation_s"], runs=[trial(row) for row in task["runs"]])


def process_record(folder):
    path = folder / "process.json"
    if not path.exists():
        return None
    record = read(path)
    for field in ("allocator", "handoff"):
        note = folder.with_name(folder.name.replace("attempt-", field + "-") + ".json")
        if note.exists():
            check(not note.is_symlink() and field not in record, "invalid process note")
            record[field] = read(note)
    return record


def collect(root, reference):
    preflight(root, reference)
    data = dict(manifest=read(root / "pass.json"), samples=read(root / "samples.json"),
                processes={}, failures={}, main={}, followup={}, companions={})
    for name in ("samples", "inventory"):
        check(sha(root / f"{name}.json") == data["manifest"][name], f"changed {name}")
    folders = {}
    for job in JOBS:
        prior, folder = history(root, job)
        if prior:
            data["failures"][job] = [process_record(path) for path in prior]
        if folder is None:
            continue
        folders[job] = folder
        process = process_record(folder)
        result = evidence(job, folder, reference)
        check(result == read(folder / "result.json"), f"{job}: changed private evidence")
        data["processes"][job] = dict(**process, receipt=sha(folder / "receipt.json"))
        if job in COMPANIONS:
            data["companions"][job] = result
        else:
            group = "main" if job in MAIN else "followup"
            requests = "request_hashes" in data["manifest"]
            for name, task in result.items():
                data[group][name] = supervised(task, reference[group][name], folder / "work" / name,
                                               requests=requests)
            if requests:
                proof = fingerprint({name: data[group][name]["clocks"] for name in result})
                check(proof == read(folder / "receipt.json")["clocks"], f"{job}: changed clock evidence")
    ordered = sorted(folders, key=lambda k: utc(data["processes"][k]["started"]))
    for i, job in enumerate(ordered):
        row = data["processes"][job]
        if "handoff" in row:
            check(i + 1 < len(ordered)
                  and row["handoff"] == observe_handoff(folders[job], folders[ordered[i+1]]),
                  "handoff differs from original filesystem evidence")
    return data


def validate_trial(row, old, *, fit_cpu=None):
    """Check a full-pass fit and return the minimum possible serving time in ns."""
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
    check(positive(row["fit"]["wall_s"]) and all(type(v) is int and v > 0 for v in (
        row["fit"]["peak_rss_bytes"], row["model_bytes"])), "training cost")
    # Rust identifies model content, not the enclosing SafeTensors file.
    if row["engine"] in ("tree", "linear") and row["model"] == expected["model"]:
        check(row["model_bytes"] == expected["model_bytes"], "same model file but different size")
    return request_time(dict(**row["serving"], single_zeros=0, batch_zeros=0))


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


def temporal_runtime(key, record, manifest, catalogue):
    name = "rel" if key == "churn" else key
    source = catalogue[name]
    check(record["track"] == name and record["revision"] == source["revision"]
          and type(record["verified_bytes"]) is int and record["verified_bytes"] == source["source_bytes"]
          and record["python"] == manifest["python"] and record["machine"] == manifest["system"][1]
          and type(record["logical_cpus"]) is int and record["logical_cpus"] > 0
          and ("fit_cpu" not in manifest or record["logical_cpus"] == manifest["fit_cpu"]["logical_cpus"])
          and min(record["load1_start_end"]) >= 0 and record["peak_rss_mib"] > 0, "temporal source or runtime")
    for field in ("numpy", "duckdb", "sklearn", "pandas"):
        package = "scikit-learn" if field == "sklearn" else field
        if field in record:
            check(record[field] == manifest["packages"][package], "temporal library changed")


def companions(data, reference):
    records = data["companions"]
    prior = published_tracks()
    # The pilot's original report also lists three manually recorded build labels.
    for key in ("cpu", "rustc", "tabrivet"):
        prior["pilot"].pop(key, None)
    for key, rec in records.items():
        old = prior[key]
        check_fields(rec, old)
        if key in TEMPORAL:
            temporal_runtime(key, rec, data["manifest"], reference["catalogue"])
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
            check_replay(rec, old, data["manifest"]["python"], data["processes"][key]["wall_s"])
        elif key in VECTORS:
            check_search(key, rec, old, data["manifest"], data["processes"][key]["wall_s"])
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
        validate_tracks(reference, records, data["samples"], baseline=prior)
    else:
        check_sessions(records, reference["catalogue"]["otto"]["files"][0]["sha256"], prior)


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
            if "process_clock" in manifest:
                fields.add("finished")
            elif success and "handoff" in p:
                fields.add("handoff")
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
            check(prior is None or prior <= utc(p["started"]), "attempt order")
            prior = finish(p)
            intervals.append((key, p))
    check_order(manifest, intervals)


def check_manifest(manifest):
    # A pass exports runtime versions and build hashes, never a worker's
    # environment, file locations or unfiltered execution metadata.
    packages = manifest["packages"]
    fields = {"revision", "system", "python", "packages", "workers", "inventory",
              "samples", "baseline", "drivers", "guard_mib"}
    if "process_clock" in manifest:
        fields.add("process_clock")
        check(manifest["process_clock"] == PROCESS_CLOCK, "process clock format")
    if "request_hashes" in manifest:
        fields.add("request_hashes")
        check(manifest["request_hashes"] == REQUEST_HASHES, "request hash format")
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
    seen, requests = set(), set()
    fields = {"sha256", "score_serve_s"}
    if "request_hashes" in data["manifest"]:
        fields.add("requests")
    for group in ("main", "followup"):
        for name, task in data[group].items():
            old = reference[group][name]
            check(task.keys() == {"primary", "inputs", "clocks", "preparation_s", "runs"}
                  and task["clocks"].keys() == fields
                  and task["primary"] == old["primary"] and positive(task["preparation_s"])
                  and signature(old) == task["inputs"]
                  and valid_sha(task["clocks"]["sha256"]), f"{name}: inputs or clocks")
            digest = task["clocks"]["sha256"]
            check(digest not in seen, f"{name}: reused split clocks")
            seen.add(digest)
            if "requests" in fields:
                check_requests(task["clocks"]["requests"], len(task["runs"]), requests)
            walls = task["clocks"]["score_serve_s"]
            for row, base, (score_s, serve_s) in zip(task["runs"], old["runs"], walls, strict=True):
                minimum = validate_trial(row, base, fit_cpu=data["manifest"].get("fit_cpu"))
                check(positive(score_s) and positive(serve_s) and minimum <= serve_s * 1e9,
                      "impossible serving time")
    for job in jobs.intersection([*MAIN, "followup"]):
        tasks = data["followup"].values() if job == "followup" else [data["main"][job]]
        elapsed = sum(t["preparation_s"] + sum(r["fit"]["wall_s"] for r in t["runs"])
                      + sum(a + b for a, b in t["clocks"]["score_serve_s"]) for t in tasks)
        check(elapsed <= data["processes"][job]["wall_s"], "impossible total fit time")
