"""Reconcile the two recommendation paths with the complete event replay."""
from math import isclose

from cycles.companion_times import balance
from evidence import check
from ieee_report import minimum_elapsed_ns

COUNTS = ("requests", "targets", "reachable", "repeat_targets")
SCORES = ("native_recall", "native_ndcg", "pop_recall", "pop_ndcg")


def check_scores(slices, original):
    for name, row in slices.items():
        # Eligibility and repeat status depend on the timeline, not the ranker.
        check(all(row[k] == original[name][k] for k in row if k not in SCORES)
              and all(type(row[k]) is int for k in (*COUNTS, "distinct_items")),
              "event slice or coverage changed")
        check(all(0 <= row[k] <= min(1, row["reachable"] / row["requests"]) for k in SCORES),
              "unreachable recommendation score")
        for model in ("native", "pop"):
            recall, ndcg = row[model + "_recall"], row[model + "_ndcg"]
            check((recall > 0) == (ndcg > 0), "inconsistent recommendation hits")
            if row["requests"] == row["targets"]:
                hits = recall * row["requests"]
                check(abs(hits - round(hits)) < 1e-8 and ndcg <= recall + 1e-11,
                      "single-target score")
    known, fallback, total = (slices[k] for k in ("known_seed", "fallback", "all"))
    check(all(fallback["native_" + m] == fallback["pop_" + m] for m in ("recall", "ndcg")),
          "fallback must serve popularity")
    check(all(known[k] + fallback[k] == total[k] for k in COUNTS), "event request partition")
    # These are means over timestamp groups. A transaction or cold-user
    # slice can overlap either route and must never be added a second time.
    for key in SCORES:
        score = sum(r["requests"] * r[key] for r in (known, fallback)) / total["requests"]
        check(isclose(score, total[key], rel_tol=0, abs_tol=1e-11), "event score partition")


def check_clock(row, count):
    times = [row[k] for k in ("p50", "p95", "p99")]
    check(all(type(v) is int for v in row.values()) and row["n"] == count
          and 0 <= times[0] <= times[1] <= times[2]
          and minimum_elapsed_ns(count, times) <= row["sum"], "event timing ranks")
    if count == 5:
        # The third and fifth samples are the median and both tail ranks.
        check(0 < times[0] and times[1] == times[2]
              and row["sum"] <= 3 * times[0] + 2 * times[2], "event build clocks")


def check_replay(record, original, python, wall):
    data, costs, quality = record["data"], record["performance"], record["quality"]
    check(type(record["k"]) is int
          and all(record[k] == original[k] for k in ("dataset", "k", "protocol_sha256", "oracle"))
          and record["python"] == python
          and all(data[k] == original["data"][k] for k in data if k != "native_items_returned")
          and type(data["native_items_returned"]) is int
          and record["k"] <= data["native_items_returned"] <= data["catalogue"], "event input or oracle")
    check_scores(quality, original["quality"])
    check(type(costs["distinct_pairs"]) is int
          and costs["distinct_pairs"] == original["performance"]["distinct_pairs"]
          and all(type(v) is int and v > 0 for k, v in costs.items() if k.endswith("_bytes")),
          "event index or memory")
    known = costs["known_seed_request_ns"]
    native, pop = costs["native_request_ns"], costs["pop_request_ns"]
    build, popularity = costs["native_build_ns"], costs["pop_build_ns"]
    for clock in (build, popularity):
        check_clock(clock, 5)
    for clock in (native, pop):
        check_clock(clock, quality["all"]["requests"])
    check_clock(known, quality["known_seed"]["requests"])
    check(0 < known["sum"] <= native["sum"]
          and all(popularity[k] <= build[k] for k in ("p50", "p95", "p99", "sum")),
          "event subset time")
    # The index build includes popularity. The known-seed calls are a
    # subset of native requests; the popularity control runs separately.
    measured = build["sum"] + native["sum"] + pop["sum"]
    check(measured <= costs["worker_with_pipe_s"] * 1e9, "event clocks exceed worker time")
    balance(wall, costs["prepare_s"], costs["worker_with_pipe_s"], costs["verify_and_score_s"])
