"""Build one full pass from private receipts, or check all published reports offline."""
import argparse
from collections import Counter
from datetime import timedelta
import hashlib
import json
from pathlib import Path
import re
from statistics import median

from atlas_paths import resolve
from cycle import JOBS
from cycle_clocks import check_requests
from cycle_records import collect, trial, validate
from cycle_timeline import finish, utc
from cycle_tracks import MIB, parsers, tracks
from evidence import HERE, check, read
from report import ENGINES, GROUPS, METRICS, NAMES, detail, leaders, observations, score


def compared(data, reference):
    for group in ("main", "followup"):
        for key, task in data[group].items():
            for row, old in zip(task["runs"], reference[group][key]["runs"], strict=True):
                yield group, key, row, trial(old)


def comparison(data, reference):
    pairs = list(compared(data, reference))
    totals = {k: Counter() for k in ENGINES}
    differences, probes = [], []
    tests = 0
    for group, name, row, old in pairs:
        engine, seed = row["engine"], row["seed"]
        label = f'{group} · {NAMES[name]} · {ENGINES[engine]}' + (f" · {seed}" if seed else "")
        tests += reference[group][name]["partitions"]["test"]["rows"]
        totals[engine]["fits"] += 1
        changes = []
        for field in ("model", "selected", "answers", "metrics"):
            if row[field] != old[field]:
                totals[engine][field] += 1
                changes.append(field)
        if changes:
            differences.append(f"* {label}: {', '.join(changes)} changed.")
        probe = row["probe"]
        if probe["outside_tolerance"]:
            probes.append(f'* {label}: {probe["outside_tolerance"]} score(s) outside tolerance, '
                          f'maximum absolute difference {probe["max_abs"]:.9g}, '
                          f'{probe["decisions_changed"]} decision changes.')

    yield "## Fresh fits versus the published baseline"
    yield ""
    yield (f'**{len(pairs):,} fits** · {tests:,} scored test rows across fits · '
           f'{640 * len(pairs):,} timed requests. These counts include repeated evaluations '
           'of the same rows. Each comparison uses the same seed, split, targets and encoded inputs.')
    if "request_hashes" in data["manifest"]:
        yield ""
        yield (f'Checked {2 * len(pairs):,} distinct [ordered request series](README.md#reading-the-clocks), '
               'one per worker and request size.')
    yield ""
    yield "| Engine | Fits | Changed model hashes | Changed checkpoints | Changed score files | Changed metrics |"
    yield "|---|---:|---:|---:|---:|---:|"
    for key, t in totals.items():
        selected = t["selected"] if key != "linear" else "—"
        yield (f'| {ENGINES[key]} | {t["fits"]} | {t["model"]} | {selected} | '
               f'{t["answers"]} | {t["metrics"]} |')
    yield ""
    yield ("Model comparisons use SafeTensors content hashes for Rust and file hashes for the "
           "two references. A changed file alone does not establish a prediction regression. "
           "Checkpoint means selected epoch or round. Metrics compare the recorded scalar test scores.")
    yield ""
    yield from differences or ["No changes in the four comparisons above."]
    yield ""
    n = totals["native"]["fits"] + totals["ramps"]["fits"]
    k = totals["tree"]["fits"]
    yield (f'**Saved-model replay:** {n} native models checked against `5e70b7e`; {k} trees '
           'checked under XGBoost 3.2.0 and 3.4.1. Both tree runtimes score the same '
           '3.4.1 fits. [Retraining under different versions](../refit-scores.md) is a separate test.')
    yield ""
    yield "**Single-row and batch probes versus full exports**"
    yield ""
    yield from probes or ["No probe scores outside tolerance."]


def tables(data, reference):
    yield "## Scores, latency and RAM"
    yield ""
    yield ("Earlier is the [published study](../scores.md). Fresh scores are means ± population "
           "SD when repeated. Arrows indicate the preferred direction. Costs are medians across "
           "the indicated fits. Times are wall seconds to fit and warm p95 microseconds per "
           "request. RAM is worker peak RSS in MiB, measured separately for fit and serving.")
    yield ""
    yield ("The neural CLI reads CSV and learns preprocessing. References and native text start "
           "with encoded files. The XGBoost clock builds a DMatrix, while sklearn includes Python. "
           "These timings do not measure the [in-place API](../direct.md).")
    for i, (title, names) in enumerate(GROUPS):
        group = "followup" if i == 3 else "main"
        yield ""
        yield "### " + title
        yield ""
        yield "| Split · fit / validation / test | Model · n | Metric | Earlier → fresh | Accuracy ↑ | Log loss ↓ | Fit s | Fit MiB | 1 row µs | 64 rows µs | Serve MiB |"
        yield "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"
        for name in names:
            if name not in data[group]:
                continue
            task = data[group][name]
            base = reference[group][name]
            count = " / ".join(f'{r["rows"]:,}' for r in base["partitions"].values())
            for row, old in zip(observations(task), observations(base), strict=True):
                cost = row["center"]
                engine = ENGINES[row["engine"]]
                yield (f'| {NAMES[name]} · {count} | {engine} · {len(row["values"])} | {METRICS[task["primary"]]} '
                       f'| {score(old["center"][0])} → {detail(row)} | {score(cost[1])} | {score(cost[2])} '
                        f'| {cost[3]:.3f} | {cost[4]:.2f} | {cost[10]:.3f} | {cost[13]:.3f} | {cost[5]:.2f} |')


def cost_flags(data, reference):
    # Column numbers follow report.observations: seconds, MiB and microseconds.
    checks = [(3, "Fit s", .25, 1.), (4, "Fit MiB", .10, 16.), (5, "Serve MiB", .10, 4.),
              (10, "One row µs", .25, 1.), (13, "64 rows µs", .25, 10.)]
    for group in ("main", "followup"):
        for name, task in data[group].items():
            earlier = observations(reference[group][name])
            for current, old in zip(observations(task), earlier, strict=True):
                for i, unit, relative, absolute in checks:
                    pairs = [(x[i], y[i]) for x, y in zip(old["values"], current["values"], strict=True)]
                    before, after = [median(v) for v in zip(*pairs)]
                    flagged = sum(b - a >= max(absolute, relative * a) for a, b in pairs)
                    if flagged > len(pairs) // 2 and after - before >= max(absolute, relative * before):
                        yield (group, name, current["engine"], unit, before, after, flagged, len(pairs))


def costs(data, reference):
    yield "## Cost increases to investigate"
    yield ""
    flags = list(cost_flags(data, reference))
    yield (f'**{len(flags)} flags** against the original supervised study. Both the median and a '
           'majority of matching seeds must cross the [screening thresholds](README.md#cost-screen). '
           'Clocks come from separate runs on a shared host. A flag alone cannot establish a regression.')
    if not flags:
        return
    yield ""
    yield "| Track · split | Model | Cost ↑ | Earlier → fresh | Change | Seeds flagged |"
    yield "|---|---|---|---:|---:|---:|"
    for group, name, engine, unit, before, after, count, n in flags:
        yield (f"| {group} · {NAMES[name]} | {ENGINES[engine]} | {unit} | {before:,.3f} → {after:,.3f} "
               f"| {100 * (after / before - 1):+.1f}% | {count}/{n} |")


def fit_clocks(data, reference):
    yield "## Where did the fit time go?"
    yield ""
    yield ("Seconds summed over supervised fit processes, including startup, input and model saving. "
           "CPU is user plus system time charged to each worker. It excludes the supervising Python "
           "driver and can exceed wall time with concurrent threads. A gap does not identify its cause.")
    yield ""
    yield "| Model | Fits | Wall s | User CPU s | System CPU s | Total CPU s |"
    yield "|---|---:|---:|---:|---:|---:|"
    for key, label in ENGINES.items():
        fits = [row["fit"] for _, _, row, _ in compared(data, reference) if row["engine"] == key]
        if fits:
            wall = sum(f["wall_s"] for f in fits)
            user, system = [sum(f["cpu_s"][k] for f in fits) for k in ("user", "system")]
            yield f"| {label} | {len(fits)} | {wall:,.3f} | {user:,.3f} | {system:,.3f} | {user+system:,.3f} |"
    flagged = [flag for flag in cost_flags(data, reference) if flag[3] == "Fit s"]
    if flagged:
        yield ""
        yield ("Fit-wall flags only. Each column is a median across the same seeds. "
               "The original study recorded wall time alone.")
        yield ""
        yield "| Track · split | Model | Original wall s | Fresh wall s | Fresh CPU s |"
        yield "|---|---|---:|---:|---:|"
        for group, name, engine, _, old, wall, _, _ in flagged:
            cpu = median(sum(r["fit"]["cpu_s"].values()) for r in data[group][name]["runs"] if r["engine"] == engine)
            yield f"| {group} · {NAMES[name]} | {ENGINES[engine]} | {old:,.3f} | {wall:,.3f} | {cpu:,.3f} |"


def resources(data):
    yield "## Run log"
    yield ""
    procs = data["processes"]
    limits = data["manifest"]["guard_mib"]
    yield (f"{len(procs)} of {len(JOBS)} jobs verified. Sampled group limit {limits[0]:,} MiB; "
           f"disk reserve {limits[1]:,} MiB. Group samples include the driver and children. "
           "Short jobs can finish between samples. See [clock definitions](README.md#reading-the-clocks).")
    yield ""
    failures = data["failures"]
    if not failures:
        yield "No failed attempts recorded."
    for job, attempts in failures.items():
        for i, item in enumerate(attempts, 1):
            why = "no sealed result" if item is None else (
                item["stop"] or f'exit {item["exit"]}, failed to verify')
            details = "" if item is None else (
                f' Wall {item["wall_s"]:.2f} s; sampled group {item["sampled_group_bytes"]/MIB:,.1f} MiB; '
                f'minimum free disk {item["minimum_free_bytes"]/MIB:,.1f} MiB.')
            yield f"* {job}, attempt {i}: {why}.{details}"
    for job in JOBS:
        for i, item in enumerate([*failures.get(job, []), procs.get(job)], 1):
            if item and "allocator" in item:
                env = " ".join(f"{k}={v}" for k, v in sorted(item["allocator"].items()))
                yield f"* {job}, attempt {i}: macOS allocator settings `{env}`."
    for job, p in procs.items():
        if "handoff" in p:
            note = p["handoff"]
            next_job = min((k for k in procs if utc(procs[k]["started"]) > utc(p["started"])),
                           key=lambda k: utc(procs[k]["started"]))
            start = utc(procs[next_job]["started"])
            estimate = utc(p["started"]) + timedelta(seconds=p["wall_s"])
            yield ""
            yield (f'**Clock check · {job} → {next_job}.** Adding the monotonic duration to the UTC '
                   f'start projects an end {(estimate-start).total_seconds()*1000:.3f} ms after '
                   f'the next start. The supervisor wrote the process record by {finish(p):%H:%M:%S.%f}, '
                   f'the result by {utc(note["result_written"]):%H:%M:%S.%f} and the receipt by '
                   f'{utc(note["receipt_written"]):%H:%M:%S.%f} UTC. The next attempt directory '
                   f'was created at {utc(note["next_created"]):%H:%M:%S.%f} and the job started at '
                   f'{start:%H:%M:%S.%f} UTC. Both receipts verify. The process write bounds the '
                   'finish; both elapsed times are unchanged.')
    yield ""
    yield "| Job | Start UTC | Wall s | Highest group sample MiB | Lowest free disk sample MiB |"
    yield "|---|---|---:|---:|---:|"
    for key, p in sorted(procs.items(), key=lambda item: item[1]["started"]):
        peak = f'{p["sampled_group_bytes"] / MIB:,.1f}' if p["samples"] else "—"
        yield (f'| {key} | {p["started"][:19].replace("T", " ")} | {p["wall_s"]:.2f} '
               f'| {peak} | {p["minimum_free_bytes"] / MIB:,.0f} |')


def render(data, reference, label, digest):
    meta = data["manifest"]
    yield f"# Bench Atlas · pass {label}"
    yield ""
    pending = [job for job in JOBS if job not in data["processes"]]
    if pending:
        yield f"**Incomplete.** Missing jobs: {', '.join(pending)}."
    else:
        yield ("**50 catalogue entries:** 36 full sources with native results, eight full references "
               "only, five parser checks, one unavailable archive. "
               "[Source sizes and verification](../scores.md#catalogue-coverage) · [Method](README.md)")
    yield ""
    procs = list(data["processes"].values())
    if procs:
        start = min(utc(p["started"]) for p in procs)
        end = max(map(finish, procs))
        yield (f'Jobs: {start:%Y-%m-%d %H:%M} – {end:%Y-%m-%d %H:%M} UTC. '
               f'TabRivet `{meta["revision"][:12]}` · XGBoost 3.4.1 · '
               f'scikit-learn {meta["packages"]["scikit-learn"]} · {" ".join(meta["system"])}.')
        yield ""
    if not pending:
        wins = leaders(data, data["main"])
        yield (f'**Primary-score leads on the 34 main splits:** TabRivet {len(wins["native"])}, '
               f'XGBoost {len(wins["tree"])}, sklearn {len(wins["linear"])}. '
               'This counts the original recipes only. Folds and related targets are not independent datasets.')
        yield ""
    yield from comparison(data, reference)
    yield ""
    yield from costs(data, reference)
    yield ""
    if "fit_cpu" in meta:
        yield from fit_clocks(data, reference)
        yield ""
    yield from tables(data, reference)
    yield ""
    yield from tracks(data, reference["catalogue"])
    yield ""
    yield from parsers(data, reference["catalogue"])
    yield ""
    yield from resources(data)
    if not pending:
        yield ""
        yield f"[Aggregate measurements]({label}.json) · SHA-256 `{digest}`"


def serialize(data):
    """Keep one line per job or split to make review practical."""
    sections = []
    for name, values in data.items():
        lines = [f'    {json.dumps(k)}: {json.dumps(v, allow_nan=False, separators=(",", ":"))}'
                 for k, v in values.items()]
        sections.append(f'  "{name}": {{\n' + ",\n".join(lines) + "\n  }")
    return ("{\n" + ",\n".join(sections) + "\n}\n").encode()


def report(data, reference, label, *, preview=False):
    validate(data, reference, partial=preview)
    raw = serialize(data)
    digest = hashlib.sha256(raw).hexdigest()
    text = "\n".join(render(data, reference, label, digest)) + "\n"
    return raw, text


def archive(paths, reference):
    """Yield verified reports in time order, rejecting duplicate or overlapping work."""
    receipts = set()
    clocks = set()
    requests = set()
    file_sizes = {}
    previous = None
    for path in paths:
        data = read(path)
        raw, text = report(data, reference, path.stem)
        check(raw == path.read_bytes() and text == path.with_suffix(".md").read_text(encoding="utf-8"),
              f"{path.name}: aggregate or Markdown drift")
        for record in data["processes"].values():
            check(record["receipt"] not in receipts, f"{path.name}: reused job receipt")
            receipts.add(record["receipt"])
        for group in ("main", "followup"):
            for task in data[group].values():
                digest = task["clocks"]["sha256"]
                check(digest not in clocks, f"{path.name}: reused split clocks")
                clocks.add(digest)
                if "requests" in task["clocks"]:
                    check_requests(task["clocks"]["requests"], len(task["runs"]), requests)
                for row in task["runs"]:
                    if row["engine"] in ("tree", "linear"):
                        size = file_sizes.setdefault(row["model"], row["model_bytes"])
                        check(size == row["model_bytes"], f"{path.name}: conflicting model file sizes")
        attempts = [*data["processes"].values(),
                    *(p for failures in data["failures"].values() for p in failures if p)]
        starts = [utc(p["started"]) for p in attempts]
        check(previous is None or previous <= min(starts), f"{path.name}: overlapping or out-of-order pass")
        previous = max(map(finish, attempts))
        yield path.stem, data


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--collect", type=resolve, help="private pass with receipts")
    mode.add_argument("--input", type=resolve, help="verify one aggregate and adjacent Markdown")
    cli.add_argument("--publish", type=resolve, help="new NNN.json output, requires all jobs")
    args = cli.parse_args()
    reference = read(HERE / "results.json")
    if args.collect:
        data = collect(args.collect, reference)
        if not args.publish:
            print(report(data, reference, "preview", preview=True)[1], end="")
            return
        path = args.publish
        check(re.fullmatch(r"\d{3}\.json", path.name) and not path.with_suffix(".md").exists(),
              "choose a new pass number")
        raw, text = report(data, reference, path.stem)
        with path.open("xb") as f:
            f.write(raw)
        with path.with_suffix(".md").open("x", encoding="utf-8") as f:
            f.write(text)
        print(path.name, "published locally")
        return
    check(not args.publish, "--publish requires --collect")
    paths = [args.input] if args.input else sorted((HERE / "cycles").glob("[0-9][0-9][0-9].json"))
    check(paths, "no passes found")
    for label, _ in archive(paths, reference):
        print(f"{label}.json verified: 50 catalogue entries, 227 supervised fits, 23 companion jobs")


if __name__ == "__main__":
    main()
