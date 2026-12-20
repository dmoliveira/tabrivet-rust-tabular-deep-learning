"""Check full-base retrieval summaries without publishing query IDs or rankings."""
from cycles.companion_times import balance
from evidence import check
from ieee_report import minimum_elapsed_ns


def check_search(name, record, original, manifest, job_s):
    sizes = ("base", "dimensions", "queries", "batch", "callers", "stored_cutoff_ties")
    check(all(type(record[k]) is int and record[k] == original[k] for k in sizes)
          and all(record[k] == original[k] for k in ("revision", "sha256")), "vector workload changed")
    packages = manifest["packages"]
    check(record["python"] == manifest["python"] and record["scipy_version"] == packages["scipy"]
          and all(record[k] == packages[k] for k in ("numpy", "h5py")), "vector runtime changed")
    audit = record["scipy"]
    tolerance = 0.001 if name == "sift" else 0.00001
    check(type(audit["ordered_matches_of_10"]) is int and audit["ordered_matches_of_10"] == 10
          and 0 <= audit["max_distance_error"] < tolerance, "vector reference scan")

    queries, ties = record["queries"], record["stored_cutoff_ties"]
    hits, misses = record["total_hits"], record["queries_with_misses"]
    tied, equal = record["misses_on_tied_queries"], record["misses_equal_distance_profile"]
    # Hits count neighbors; the three diagnostics count queries. Each
    # affected query can lose anywhere from one to ten neighbors.
    check(all(type(v) is int for v in (hits, misses, tied, equal))
          and 0 <= equal <= misses <= queries and misses <= 10 * queries - hits <= 10 * misses
          and 0 <= tied <= min(ties, misses) and misses - tied <= queries - ties
          and record["recall_at_10"] == hits / queries / 10, "vector hits or cutoff ties")

    # SIFT's Euclidean-to-cosine lift stores 140 f32s. Both indexes also
    # keep an f64 norm per base row, independently of resident memory.
    width = 140 if name == "sift" else record["dimensions"]
    check(type(record["index_bytes"]) is int and record["index_bytes"] == record["base"] * (4 * width + 8)
          and type(record["worker_peak_rss_bytes"]) is int and record["worker_peak_rss_bytes"] > 0,
          "vector index or memory")
    search = record["wall_s"]
    balance(job_s, record["build_s"], search)
    check(record["qps"] == round(queries / search, 3) > 0
          and min(record["host_load_1m_before_after"]) >= 0, "vector throughput or load")
    times = [record["batch_ms"][p] for p in ("p50", "p95", "p99")]
    check(0 < times[0] <= times[1] <= times[2] <= search * 1000, "vector batch percentiles")
    ns = [round(v * 1e6) for v in times]
    batches = queries // record["batch"]
    # The callers overlap; the elapsed search wall encloses both streams.
    check([v / 1e6 for v in ns] == times
          and minimum_elapsed_ns(batches, ns) <= record["callers"] * round(search * 1e9),
          "vector batch clocks exceed caller time")
