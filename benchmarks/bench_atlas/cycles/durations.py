"""Account for serial process walls without pooling requests or double-counting fits."""
from math import fsum

from cycle_timeline import finish, utc
from cycles.companion_times import phases as companion_phases
from cycles.higgs_replay import pilot_layout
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
        return *totals, None, None, None, None
    intervals = sorted((utc(p["started"]), finish(p)) for p in [*jobs.values(), *failures])
    gaps = fsum((b[0] - a[1]).total_seconds() for a, b in zip(intervals, intervals[1:]))
    span = (intervals[-1][1] - intervals[0][0]).total_seconds()
    failed = fsum(p["wall_s"] for p in failures)
    measured = [p for p in [*jobs.values(), *failures] if "finished" in p or "handoff" in p]
    delta = fsum((finish(p) - utc(p["started"])).total_seconds() - p["wall_s"] for p in measured)
    check(abs(span - successful - failed - gaps - delta) <= len(intervals) * 1e-6, "window balance")
    return *totals, failed, gaps, delta if measured else None, span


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


def companion_table(passes, *jobs):
    rows = {}
    for label, data in passes.items():
        for job in jobs:
            wall = data["processes"][job]["wall_s"]
            rows[label, job] = companion_phases(job, data["companions"][job], wall)
    fields = dict.fromkeys(k for row in rows.values() for k in row if k != "Other")
    fields["Other"] = None
    yield "| Pass · job | " + " | ".join(fields) + " |"
    yield "|---|" + "---:|" * len(fields)
    for (label, job), values in rows.items():
        line = " | ".join(f"{values[k]:,.4f}" if k in values else "—" for k in fields)
        yield f"| {label} · `{job}` | {line} |"


def detail(passes):
    yield "## Inside the companion jobs"
    yield ""
    yield ("Seconds per successful job. **Other** is the whole process time left after subtracting "
           "the named phases. It includes startup and checks. A dash means the job has no separate "
           "clock for that column. Predict, Generate and Score use the full measured workload. "
           "Where only a rate was saved, divide its item count by that rate to recover seconds.")
    yield ""
    yield "### HIGGS"
    yield ""
    yield ("**Pilot.** Predict sums three workers on the same 500,000 test rows each. Other includes "
           "decoding and staging, input matrix construction and score checks.")
    yield ""
    yield from companion_table(passes, "pilot")
    yield ""
    yield ("The [one-epoch Rust classifier](../../atlas_higgs/layout-scores.md) and the two controls "
           "run in separate processes. Worker peaks include their input matrices. The group column "
           "is the highest sample across the whole pilot, including the driver. It can miss short peaks. "
           "Pass 001 used a different allocator. Compare layouts using the paired study above.")
    yield ""
    yield "| Pass | Rust input | Rust ROC-AUC ↑ | Rust prediction ms | Rust MiB | XGBoost MiB | MLP MiB | Group MiB |"
    yield "|---|---|---:|---:|---:|---:|---:|---:|"
    for label, data in passes.items():
        engines = data["companions"]["pilot"]["engines"]
        layout = pilot_layout(data["manifest"]) or "Unrecorded"
        rust = engines["tabrivet"]
        peaks = [engines[k]["peak_rss_bytes"] for k in ("tabrivet", "xgboost", "sklearn")]
        group = data["processes"]["pilot"]
        peaks.append(group["sampled_group_bytes"] if group["samples"] else None)
        yield (f'| [{label}]({label}.md) | {layout} | {rust["roc_auc"]:.6f} | {rust["infer_s"]*1000:,.3f} | '
               f'{cells([n / 2**20 if n is not None else None for n in peaks])} |')
    yield ""
    yield ("**Four-epoch dense trainer.** Prepare writes the three CSV partitions. Fit covers the full Rust training "
           "process. Encode converts the test split. Export, serving and compatibility checks fall under Other.")
    yield ""
    yield from companion_table(passes, "dense")
    yield ""
    yield ("**Streaming.** Three sklearn networks use all features, low-level features or derived "
           "features. Fit and prediction include clipping and copying the selected columns. "
           "Predict sums all three test passes. Verify checks the source; Other includes CSV decoding.")
    yield ""
    yield from companion_table(passes, "higgs")
    yield ""
    yield "### OTTO"
    yield ""
    yield ("Read + fit includes waiting for input, parsing prefixes and building popularity lists. "
           "The Python control scores held-out suffixes. The Rust workers time generating three "
           "lists per session in blocks of up to 4,096 sessions. Their archive checks and hit counting "
           "fall under Other. Compare the same job across passes.")
    yield ""
    yield from companion_table(passes, "otto", "session", "fill")
    yield ""
    yield "### M5, user churn and click parsing"
    yield ""
    yield ("M5 loads the panel and computes revenue weights before copying the last week and "
           "forecasting 28 days. Other includes scoring 12 levels. Churn builds a time index; fit and "
           "prediction include feature extraction. The single click shard checks decoding only.")
    yield ""
    yield from companion_table(passes, "m5", "churn", "click")


def durations(passes):
    yield "# Where did the benchmark time go?"
    yield ""
    yield ("Wall seconds, one job at a time. The 34 main jobs, one follow-up job and 23 companion "
           "jobs add up to the successful time. The window also includes failed attempts and gaps "
           "between processes. It starts with the first workload attempt and excludes initial "
           "setup and final reporting. A missing window means an interrupted attempt lacked a clock.")
    yield ""
    yield ("Gaps use UTC boundaries. Clock Δ is the sum of the UTC job intervals minus their "
           "monotonic durations. It includes supervisor overhead and clock differences. "
           "For older jobs without finish stamps we estimate the end from elapsed time, "
           "except where the run log documents a verified process-write bound. "
           "A dash in Clock Δ means no independent end stamps.")
    yield ""
    yield "| Pass | Main | Follow-up | Companions | Successful | Failed | Gaps | Clock Δ | Window |"
    yield "|---|---:|---:|---:|---:|---:|---:|---:|---:|"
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
           f"the [run log]({last}.md#run-log). See [phase times](#inside-the-companion-jobs) below.")
    yield ""
    yield f"| Companion job | {prev} s | {last} s | Δ seconds |"
    yield "|---|---:|---:|---:|"
    for job in order:
        if job in b["companions"]:
            walls = [d["processes"][job]["wall_s"] for d in (a, b)]
            yield f"| `{job}` | {cells(walls)} | {delta[job]:+,.2f} |"
    yield ""
    yield from detail(passes)
    yield ""
    yield "[Full-pass history](trends.md) · [Clocks and limits](README.md#reading-the-clocks)"
