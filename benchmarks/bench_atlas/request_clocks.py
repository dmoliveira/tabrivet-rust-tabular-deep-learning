"""Nearest-rank worker clocks, including calls shorter than one timer tick."""
import math

from evidence import check
from ieee_report import minimum_elapsed_ns

SCHEDULE = (("single", 512), ("batch", 128))


def clocks(s):
    """Validate the summary and return a lower bound on measured nanoseconds."""
    check(all(type(s[k]) is int and s[k] > 0 for k in ("peak_rss_bytes", "first_ns", "load_ns")),
          "serving cost")
    elapsed = s["load_ns"] + s["first_ns"]
    for key, n in SCHEDULE:
        zeros = s[key + "_zeros"]
        times = s[key + "_ns"]
        p50, p95, p99 = times
        rank95 = (95 * n + 99) // 100
        check(all(type(t) is int for t in (zeros, p50, p95, p99))
              and 0 <= zeros < rank95 and (p50 == 0) == (zeros >= n // 2)
              and 0 <= p50 <= p95 <= p99 and p95 > 0, "request quantiles or unresolved samples")
        # Every nonzero interval before the first resolved rank took at least 1 ns.
        first = n // 2 if p50 else rank95
        elapsed += first - 1 - zeros + minimum_elapsed_ns(n, times)
    return elapsed


def request_clocks(raw):
    result = {key: raw[key] for key in ("peak_rss_bytes", "load_ns", "first_ns")}
    elapsed = raw["load_ns"] + raw["first_ns"]
    for key, n in SCHEDULE:
        times = sorted(raw[key])
        check(len(times) == n and all(type(t) is int and t >= 0 for t in times), "request schedule")
        result[key + "_ns"] = [times[(q * n + 99) // 100 - 1] for q in (50, 95, 99)]
        result[key + "_zeros"] = times.count(0)
        elapsed += sum(times)
    check(clocks(result) <= elapsed <= raw["wall_s"] * 1e9 < math.inf, "impossible request time")
    return result
