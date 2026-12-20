"""Account for serial process walls without pooling requests or double-counting fits."""
from datetime import datetime, timedelta
from math import fsum

from evidence import check
from report import NAMES


def attempt_times(data):
    jobs = data["processes"]
    failures = [p for group in data["failures"].values() for p in group]
    main = fsum(jobs[k]["wall_s"] for k in data["main"])
    follow = jobs["followup"]["wall_s"]
    companions = fsum(jobs[k]["wall_s"] for k in data["companions"])
    successful = fsum(v["wall_s"] for v in jobs.values())
    check(abs(successful - main - follow - companions) < 1e-6, "unaccounted job")
    totals = (main, follow, companions, successful)
    if None in failures:
        return *totals, None, None, None
    intervals = []
    for p in [*jobs.values(), *failures]:
        start = datetime.fromisoformat(p["started"])
        intervals.append((start, start + timedelta(seconds=p["wall_s"])))
    intervals.sort()
    gaps = sum((b[0] - a[1]).total_seconds() for a, b in zip(intervals, intervals[1:]))
    span = (intervals[-1][1] - intervals[0][0]).total_seconds()
    return *totals, fsum(p["wall_s"] for p in failures), gaps, span


def phases(data, job):
    tasks = data["followup"].values() if job == "followup" else [data["main"][job]]
    rows = [r for t in tasks for r in t["runs"]]
    clocks = [pair for t in tasks for pair in t["clocks"]["score_serve_s"]]
    prep = fsum(t["preparation_s"] for t in tasks)
    fit = [fsum(r["fit"]["wall_s"] for r in rows if r["engine"] in engines)
           for engines in (("native", "ramps"), ("tree",), ("linear",))]
    score, serve = [fsum(column) for column in zip(*clocks, strict=True)]
    parts = (prep, *fit, score, serve)
    wall = data["processes"][job]["wall_s"]
    other = wall - fsum(parts)
    check(other >= -1e-6, "supervised clocks exceed job wall")
    return wall, *parts, other


def cells(values, *, signed=False):
    fmt = "+,.2f" if signed else ",.2f"
    return " | ".join("—" if v is None else format(v, fmt) for v in values)


def durations(passes):
    yield "# Where did the benchmark time go?"
    yield ""
    yield ("Wall seconds, one job at a time. The 34 main jobs, one follow-up job and 23 companion "
           "jobs add up to the successful time. The window also includes failed attempts and gaps "
           "between processes. It starts with the first workload attempt and excludes initial "
           "setup and final reporting. A dash means an interrupted attempt lacked a clock.")
    yield ""
    yield "| Pass | Main | Follow-up | Companions | Successful | Failed | Gaps | Window |"
    yield "|---|---:|---:|---:|---:|---:|---:|---:|"
    for label, data in passes.items():
        yield f"| [{label}]({label}.md#run-log) | {cells(attempt_times(data))} |"
    yield ""
    yield "## Inside the successful supervised jobs"
    yield ""
    yield ("These columns break down main plus follow-up, including all 227 fits. TabRivet includes "
           "ramps. Export and serving are entire worker processes, including startup. Other is the "
           "unassigned balance, which includes encoding, compatibility checks and orchestration. "
           "Preparation covers the split and its files. All columns use unrounded inputs.")
    yield ""
    header = "Total | Prep | TabRivet fit | XGBoost fit | sklearn fit | Export | Serving | Other |"
    yield "| Pass | " + header
    yield "|---|" + "---:|" * 8
    for label, data in passes.items():
        totals = [fsum(column) for column in zip(*(phases(data, k) for k in [*data["main"], "followup"]), strict=True)]
        yield f"| {label} | {cells(totals)} |"
    if len(passes) < 2:
        return
    prev, last = list(passes)[-2:]
    a, b = passes[prev], passes[last]
    delta = {k: p["wall_s"] - a["processes"][k]["wall_s"] for k, p in b["processes"].items()}
    slower = [v for v in delta.values() if v > 0]
    faster = [v for v in delta.values() if v < 0]
    yield ""
    yield f"## Pass {last} minus pass {prev}"
    yield ""
    yield (f"The 58 successful jobs changed by **{fsum(delta.values()):+,.2f} s** in total. "
           f"{len(slower)} jobs took longer ({fsum(slower):+,.2f} s) and "
           f"{len(faster)} took less time ({fsum(faster):+,.2f} s). "
           "The largest absolute changes come first. These are separate runs on a shared host, "
           "not paired estimates of a release effect.")
    yield ""
    yield "| Supervised job · Δ seconds | " + header
    yield "|---|" + "---:|" * 8
    order = sorted(delta, key=lambda k: -abs(delta[k]))
    for job in order:
        if job in b["companions"]:
            continue
        changes = [y - x for x, y in zip(phases(a, job), phases(b, job), strict=True)]
        name = "Follow-up · five splits" if job == "followup" else NAMES[job]
        yield f"| {name} | {cells(changes, signed=True)} |"
    yield ""
    yield ("Companion jobs use different training and evaluation procedures. The names match "
           f"the [run log]({last}.md#run-log). Compare whole jobs only.")
    yield ""
    yield f"| Companion job | {prev} s | {last} s | Δ seconds |"
    yield "|---|---:|---:|---:|"
    for job in order:
        if job in b["companions"]:
            walls = [d["processes"][job]["wall_s"] for d in (a, b)]
            yield f"| `{job}` | {cells(walls)} | {delta[job]:+,.2f} |"
    yield ""
    yield "[Full-pass history](trends.md) · [Clocks and limits](README.md#reading-the-clocks)"
