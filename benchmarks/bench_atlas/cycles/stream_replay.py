"""Check the streaming sources, RCV1 topic decisions and Criteo uplift estimates."""
from math import isclose, isfinite

from cycle_clocks import positive
from cycles.companion_times import balance
from evidence import check, valid_sha

RCV1_TRAIN = 23_149
RCV1_TEST = 781_265
RCV1_TOPICS = 103
UPLIFT_ROWS = 13_979_592


def check_stream_source(job, record, original, catalogue):
    files = catalogue["files"]
    names = [row["name"] for row in files]
    check(job in ("higgs", "rcv1", "uplift") and record["task"] == original["task"] == job
          and record["direction"] == original["direction"] == "higher"
          and valid_sha(record["metadata_sha256"])
          and record["metadata_sha256"] == original["metadata_sha256"]
          and type(catalogue["source_bytes"]) is int and catalogue["source_bytes"] > 0
          and files and names == sorted(set(names))
          and all(type(row["bytes"]) is int and row["bytes"] > 0 and valid_sha(row["sha256"])
                  for row in files)
          and sum(row["bytes"] for row in files) == catalogue["source_bytes"],
          f"{job}: source catalogue")
    expected = [{"bytes": row["bytes"], "sha256": row["sha256"]} for row in files]
    check(record["compressed"] == original["compressed"] == expected
          and all(type(row["bytes"]) is int for row in record["compressed"]),
          f"{job}: ordered compressed inputs")
    check(positive(record["verify_s"]) and positive(record["workload_s"]),
          f"{job}: verification or workload time")


def check_stream_runtime(job, record, original, catalogue, manifest, wall_s):
    check_stream_source(job, record, original, catalogue)
    system = record["system"]
    packages = manifest["packages"]
    versions = dict(python=manifest["python"], numpy=packages["numpy"],
                    scipy=packages["scipy"], sklearn=packages["scikit-learn"],
                    pandas=packages["pandas"])
    loads = record["load_1m_start_end"]
    check(type(system) is list and len(system) == 3
          and system[:2] == manifest["system"] and type(system[2]) is int and system[2] > 0
          and ("fit_cpu" not in manifest or system[2] == manifest["fit_cpu"]["logical_cpus"])
          and record["versions"] == versions and type(loads) is list and len(loads) == 2
          and all(type(value) in (int, float) and isfinite(value) and value >= 0 for value in loads)
          and type(record["process_peak_bytes"]) is int and record["process_peak_bytes"] > 0,
          f"{job}: runtime identity")
    balance(wall_s, record["verify_s"], record["workload_s"])
    if job == "rcv1":
        check_rcv1(record, original)
    elif job == "uplift":
        check_uplift(record, original)


def check_rcv1(record, original):
    result, baseline = record["results"], original["results"]
    check(type(result["train"]) is int and result["train"] == RCV1_TRAIN
          and type(result["test"]) is int and result["test"] == RCV1_TEST
          and result["threshold"] == 0.18
          and all(type(result[key]) is int and result[key] == baseline[key] > 0
                  for key in ("actual", "predicted", "correct"))
          and result["correct"] <= min(result["actual"], result["predicted"])
          and result["micro_f1"] == 2 * result["correct"] / (result["actual"] + result["predicted"])
          and 0 <= result["macro_f1"] == baseline["macro_f1"] <= 1,
          "RCV1 split, labels or F1")
    check(all(positive(result[k]) for k in ("fit_s", "selection_s", "test_rows_s"))
          and result["selection_s"] < result["fit_s"], "RCV1 selection or throughput")
    # The selection timer is nested inside the fit timer.
    balance(record["workload_s"], result["fit_s"], RCV1_TEST / result["test_rows_s"])


def uplift_bounds(treated_rows, treated_conversions, control_rows, control_conversions):
    """Maximize area by ranking treated conversions first, control conversions last.

    Each group contributes a triangle over its own population fraction.
    Reversing the order gives the minimum. Joining ties cannot exceed either bound.
    """
    check(all(type(value) is int for value in
              (treated_rows, treated_conversions, control_rows, control_conversions))
          and treated_rows > 0 and control_rows > 0
          and 0 <= treated_conversions <= treated_rows
          and 0 <= control_conversions <= control_rows, "invalid uplift population")
    total = treated_rows + control_rows
    p, q = treated_conversions / treated_rows, control_conversions / control_rows
    adjustment = (treated_conversions * p + control_conversions * q) / (2 * total)
    return -q + adjustment, p - adjustment


def check_uplift(record, original):
    result, baseline = record["results"], original["results"]
    strata = result["strata"]
    check(type(strata) is list and len(strata) == 3
          and all(type(row) is list and len(row) == 4
                  and all(type(value) is int and value > 0 for value in row) for row in strata)
          and strata == baseline["strata"], "uplift fixed four-way strata")
    for train, valid, test in zip(*strata, strict=True):
        n = train + valid + test
        check(train == 8 * n // 10 and train + valid == 9 * n // 10, "uplift stratum split")
    rows = [sum(row) for row in strata]
    check(type(result["rows"]) is list
          and all(type(value) is int for value in result["rows"])
          and result["rows"] == rows and sum(rows) == UPLIFT_ROWS
          and result["rows"] == baseline["rows"], "uplift split sizes")
    total = sum(rows)
    treated = sum(row[2] + row[3] for row in strata)
    conversions = sum(row[1] + row[3] for row in strata)
    check(all(type(result[key]) in (int, float) and isfinite(result[key])
              for key in ("treatment_fraction", "conversion_fraction"))
          and isclose(result["treatment_fraction"], treated / total, rel_tol=1e-12, abs_tol=1e-15)
          and isclose(result["conversion_fraction"], conversions / total,
                      rel_tol=1e-12, abs_tol=1e-15),
          "uplift treatment or conversion rate")
    fit_s = result["fit_s"]
    check(positive(fit_s), "uplift fit time")
    held_seconds = 0.0
    for split, index in (("validation", 1), ("test", 2)):
        measure = result[split]
        control_rows, control_conversions = strata[index][0] + strata[index][1], strata[index][1]
        treated_rows, treated_conversions = strata[index][2] + strata[index][3], strata[index][3]
        low, high = uplift_bounds(treated_rows, treated_conversions,
                                  control_rows, control_conversions)
        random = ((treated_conversions / treated_rows)
                  - (control_conversions / control_rows)) / 2
        check(positive(measure["rows_s"])
              and all(type(measure[key]) in (int, float) and isfinite(measure[key])
                      for key in ("auuc", "random_auuc"))
              and isclose(measure["random_auuc"], random, rel_tol=1e-12, abs_tol=1e-15)
              and low - 1e-12 <= measure["auuc"] <= high + 1e-12,
              f"uplift {split} AUUC or throughput")
        held_seconds += rows[index] / measure["rows_s"]
    balance(record["workload_s"], fit_s, held_seconds)


def topic_duration_bounds(block_ns):
    """Bound a 98-block sum from nearest-rank p50, p95 and p99 (the maximum)."""
    check(type(block_ns) is list and len(block_ns) == 3
          and all(type(value) is int and value > 0 for value in block_ns)
          and block_ns == sorted(block_ns), "topics block quantiles")
    p50, p95, p99 = block_ns
    # Inverted-CDF ranks are 49, 94 and 98. The 48 unconstrained durations
    # below p50 are positive integer nanoseconds.
    return 48 + 45 * p50 + 4 * p95 + p99, 49 * p50 + 45 * p95 + 4 * p99


def check_topics(record, reference, wall_s=None):
    rows, topics = record["rows"], record["topics"]
    check(type(rows) is int and rows == reference["test"] == RCV1_TEST
          and type(topics) is int and topics == RCV1_TOPICS
          and type(record["active"]) is int and record["active"] == 101
          and type(record["different"]) is int and record["different"] == 0
          and record["threshold"] == reference["threshold"] == 0.18,
          "topics split, active labels or decision identity")
    for key in ("actual", "predicted", "correct"):
        check(type(record[key]) is int and record[key] == reference[key], f"topics {key} labels")
    check(all(record[key] == reference[key] for key in ("micro_f1", "macro_f1"))
          and record["correct"] <= min(record["actual"], record["predicted"])
          and record["micro_f1"] == 2 * record["correct"] / (record["actual"] + record["predicted"]),
          "topics F1")
    # 64-bit offsets, (u32, f32) postings, one norm and sign marker per
    # centroid. Each session reserves one f64 sum, heap slot and hit per topic.
    integers = ("build_ns", "index_bytes", "peak_bytes", "session_bytes")
    check(all(type(record[key]) is int and record[key] > 0 for key in integers)
          and record["index_bytes"] == 8 * (47_236 + 1) + 8 * 49_885 + 12 * record["active"]
          and record["session_bytes"] == (8 + 24 + 16) * record["active"],
          "topics index or session size")
    lower_ns, upper_ns = topic_duration_bounds(record["block_ns"])
    check(type(record["blocks"]) is int and record["blocks"] == 98 and positive(record["rows_s"]),
          "topics block count or rate")
    check(rows * 1e9 / upper_ns <= record["rows_s"] <= rows * 1e9 / lower_ns,
          "topics throughput contradicts block quantiles")
    elapsed_ns = round(rows * 1e9 / record["rows_s"])
    check(record["rows_s"] == rows * 1e9 / elapsed_ns, "topics rate requires fractional nanoseconds")
    if wall_s is not None:
        check(record["build_ns"] + elapsed_ns <= wall_s * 1e9, "topics clocks exceed job wall")
