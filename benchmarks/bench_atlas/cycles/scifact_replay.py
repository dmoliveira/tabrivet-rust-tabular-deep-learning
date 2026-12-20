"""Check the direct SciFact BM25 oracle, index payload and serial timing budget."""
from evidence import check
from ieee_report import minimum_elapsed_ns


def check_scifact(record, original, manifest, job_s):
    counts = ("documents", "queries", "oracle_exact_top100_queries",
              "over_default_limit", "largest_document_bytes")
    check(record["track"] == original["track"]
          and all(type(record[k]) is int and record[k] == original[k] for k in counts)
          and record["documents"] == 5183 and record["queries"] == record["oracle_exact_top100_queries"] == 300,
          "SciFact documents or oracle coverage")

    # The independent scan fixes the ordered IDs *and* f32 score bits.
    # Compare with direct.json, not the codebook's different summation order.
    pins = record["sha256"]
    check(pins["worker"] == manifest["workers"]["scifact_direct"]
          and all(pins[k] == v for k, v in original["sha256"].items() if k != "worker")
          and record["quality"] == original["quality"], "SciFact source, ranking or score drift")

    sample = record["sample"]
    check(sample["python"] == manifest["python"] and sample["platform"][::2] == manifest["system"],
          "SciFact runtime")
    # The 64-bit CSR has one offset per term plus a sentinel, one String
    # header per term, all UTF-8 bytes and one (u32, f32) per distinct
    # (term, document). None of these counts includes query workspace.
    terms = sample["terms"]
    check(type(terms) is int and terms == 35_948
          and type(sample["index_bytes"]) is int
          and sample["index_bytes"] == 8 * (terms + 1) + 24 * terms + 276_425 + 8 * 633_949
          and type(sample["worker_peak_rss_bytes"]) is int and sample["worker_peak_rss_bytes"] > 0,
          "SciFact index or worker memory")

    calls = sample["calls"]
    times = [sample["query_ns"][p] for p in ("p50", "p95", "p99")]
    build = sample["build_ns"]
    check(type(calls) is int and calls == 3 * record["queries"]
          and all(type(t) is int and t > 0 for t in (build, *times)) and times == sorted(times)
          and build + minimum_elapsed_ns(calls, times) <= job_s * 1e9,
          "SciFact build or query clocks")
