"""Statistics shared by the native benchmarks. All samples are per request."""
import statistics
from collections import defaultdict


def summarize(ns, wall_ns, batch):
    if (not ns or any(type(n) is not int or n < 0 for n in ns)
            or not isinstance(wall_ns, int) or wall_ns <= 0 or sum(ns) > wall_ns or batch < 1):
        raise ValueError("Invalid duration, wall clock or batch size")
    ns = sorted(ns)
    n = len(ns)

    def percentile(per_mille):
        # Nearest rank on the original nanosecond observations.
        return ns[(per_mille * n + 999) // 1000 - 1] / 1000

    return {
        "mean_us": round(statistics.fmean(ns) / 1000, 3),
        "p50_us": percentile(500), "p90_us": percentile(900),
        "p95_us": percentile(950), "p99_us": percentile(990),
        "p999_us": percentile(999) if n >= 10000 else None,
        "max_us": ns[-1] / 1000,
        "calls_per_second": round(n * 1e9 / wall_ns, 2),
        "rows_per_second": round(batch * n * 1e9 / wall_ns, 2),
    }


METRICS = ("mean_us", "p50_us", "p90_us", "p95_us", "p99_us", "p999_us", "max_us",
           "calls_per_second", "rows_per_second", "load_us", "first_us",
           "model_bytes", "peak_rss_bytes")


def aggregate(records, models):
    """Pair before aggregation. Give each process the same weight."""
    if not {"TabRivet", "XGBoost"} <= set(models) or not records:
        raise ValueError("Both TabRivet and XGBoost are required")
    groups = defaultdict(list)
    paired = defaultdict(set)
    for row in records:
        key = (row["task"], row["seed"], row["trial"], row["batch"], row["calls"], row["warmup"])
        model = row["model"]
        if model in paired[key]:
            raise ValueError(f"Duplicate timing for {model} and {key}")
        paired[key].add(model)
        groups[row["task"], row["batch"], model].append(row)
    for key, found in paired.items():
        if found != set(models):
            raise ValueError(f"Unmatched timings for {key}")
    results = []
    for (task, batch, model), rows in sorted(groups.items()):
        result = {"task": task, "batch": batch, "model": model, "processes": len(rows),
                  "samples": sum(r["calls"] for r in rows)}
        for metric in METRICS:
            values = [r[metric] for r in rows]
            result[metric] = None if None in values else statistics.median(values)
        result["min_p99_us"] = min(r["p99_us"] for r in rows)
        result["max_p99_us"] = max(r["p99_us"] for r in rows)
        results.append(result)
    return results
