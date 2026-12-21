"""Compare warm batches with full test exports from the same supervised fits."""
from collections import defaultdict
from math import fsum
from statistics import mean, median
from typing import NamedTuple

from cycles.engines import CONTROLS, SPLITS, lead_chart
from evidence import SCALE, SEEDS, check
from report import ENGINES, METRICS, NAMES


class Fit(NamedTuple):
    score: float
    batch_ns: int
    export_s: float
    total_s: float


def samples(task, name):
    rows = {key: {} for key in ("native", *CONTROLS)}
    for run, (export, _) in zip(task["runs"], task["clocks"]["score_serve_s"], strict=True):
        engine, seed = run["engine"], run["seed"]
        if engine == "ramps":
            continue
        check(seed not in rows[engine], "duplicate export")
        rows[engine][seed] = Fit(run["metrics"][task["primary"]], run["serving"]["batch_ns"][1],
                                 export, run["fit"]["wall_s"] + export)
    seeds = SEEDS[:1] if name in SCALE else SEEDS
    check(list(rows["native"]) == list(rows["tree"]) == seeds and list(rows["linear"]) == [None],
          "export seed coverage")
    return rows


def center(fits):
    scores, *times = zip(*fits.values(), strict=True)
    return Fit(mean(scores), *map(median, times))


class Leads(NamedTuple):
    batch: bool
    export: bool
    total: bool
    joint: bool
    every: bool | None
    batch_only: bool
    export_only: bool


def compare(rows, primary, control):
    native, other = rows["native"], rows[control]
    higher = METRICS[primary].endswith("↑")

    def joint(a, b):
        return a.total_s < b.total_s and (a.score > b.score if higher else a.score < b.score)

    a, b = center(native), center(other)
    every = all(joint(r, other[s]) for s, r in native.items()) if control == "tree" else None
    batch, export = a.batch_ns < b.batch_ns, a.export_s < b.export_s
    return Leads(batch, export, a.total_s < b.total_s, joint(a, b), every,
                 batch and a.export_s > b.export_s, export and a.batch_ns > b.batch_ns)


def comparisons(data):
    return {e: {name: compare(samples(data["main"][name], name), data["main"][name]["primary"], e)
                for name in SPLITS} for e in CONTROLS}


def counts(rows):
    return [sum(column) if column[0] is not None else "—" for column in zip(*rows.values(), strict=True)]


def accounting(data, reference):
    files = defaultdict(list)
    for track in ("main", "followup"):
        for name, task in data[track].items():
            source = reference[track][name]
            rows = source["partitions"]["test"]["rows"]
            width = max(source["classes"], 1)
            for run, (wall, _) in zip(task["runs"], task["clocks"]["score_serve_s"], strict=True):
                files[track, run["engine"]].append((rows, rows * width, wall))
    totals = {}
    for key, group in files.items():
        rows, values, times = zip(*group, strict=True)
        totals[key] = len(group), sum(rows), sum(values), fsum(times)
    counts, rows, values, _ = zip(*totals.values(), strict=True)
    check((sum(counts), sum(rows), sum(values)) == (227, 6_983_389, 25_029_443), "test file coverage")
    return totals


def exports(passes, reference):
    history = {label: comparisons(data) for label, data in passes.items()}
    latest = next(reversed(history))
    tree, linear = (counts(history[latest][e]) for e in CONTROLS)
    yield "# Scoring an entire test file"
    yield ""
    yield (f"In [pass {latest}]({latest}.md), TabRivet exported the test predictions faster than XGBoost "
           f"on **{tree[1]} of 34** main splits and faster than sklearn on **{linear[1]}**. "
           f"Counting training too, TabRivet finished sooner and had a better mean test score on "
           f"**{tree[3]}** splits against XGBoost and **{linear[3]}** against sklearn.")
    yield ""
    yield ("The [export clock](export.md) includes process startup, model loading, reading the prepared "
           "matrix, scoring and writing every output. Rust and XGBoost use slices of up to 512 rows, "
           "including a fresh DMatrix per XGBoost slice. The sklearn worker starts Python and scores "
           "the matrix in one call. These clocks cannot isolate kernel speed or disk cost.")
    yield ""
    yield "![Main splits where TabRivet led, by clock and reference. Counts below.](exports.svg)"
    yield ""
    yield "## Do the two inference clocks agree?"
    yield ""
    yield ("Count strictly lower median times. **Batch** uses warm batch-64 p95 on prepared rows. "
           "**Batch only** and **Export only** require a lead on that clock and a loss on the other. "
           "A tie counts toward neither reversal. **Joint** requires both lower fit + export and "
           "a better [mean primary score](engines.md). **Every seed** requires both on each matching "
           "seed. The scale screen has one seed; sklearn has no matching seeds.")
    yield ""
    yield "| Pass | Against | Batch | Export | Fit + export | Joint | Every seed | Batch only | Export only |"
    yield "|---|---|---:|---:|---:|---:|---:|---:|---:|"
    for label, controls in history.items():
        for e, rows in controls.items():
            values = " | ".join(map(str, counts(rows)))
            yield f"| [{label}]({label}.md) | {ENGINES[e]} | {values} |"
    yield ""
    for e in CONTROLS:
        reversals = []
        for field, title in (("batch_only", "Batch only"), ("export_only", "Export only")):
            names = [NAMES[k] for k in SPLITS if all(getattr(p[e][k], field) for p in history.values())]
            if names:
                reversals.append(f"{title} ({len(names)}): {', '.join(names)}.")
        summary = " ".join(reversals) or "No reversal held in every pass."
        yield f"* **Versus {ENGINES[e]}, across all passes.** {summary}"
    yield ""
    stable = [NAMES[k] for k in SPLITS if all(p["tree"][k].every for p in history.values())]
    yield ("**Joint lead over XGBoost on every seed in every pass:** " + (", ".join(stable) or "none")
           + ". These are repeated measurements of the same splits, including related targets and five ESC-50 folds.")
    yield ""
    yield "## Where did the XGBoost ordering reverse?"
    yield ""
    yield "Medians in **TabRivet / XGBoost** order. Smaller is faster on each clock."
    yield ""
    yield "| Pass | Split | Batch p95 µs | Test export ms | Fit + export s |"
    yield "|---|---|---:|---:|---:|"
    for label, controls in history.items():
        for k, lead in controls["tree"].items():
            if lead.batch_only or lead.export_only:
                rows = samples(passes[label]["main"][k], k)
                a, b = (center(rows[e]) for e in ("native", "tree"))
                yield (f"| {label} | {NAMES[k]} | {a.batch_ns/1000:,.3f} / {b.batch_ns/1000:,.3f} "
                       f"| {a.export_s*1000:,.3f} / {b.export_s*1000:,.3f} | {a.total_s:,.3f} / {b.total_s:,.3f} |")
    yield ""
    yield f"## Pass {latest} · all main splits"
    yield ""
    yield ("Times in **TabRivet / XGBoost / sklearn** order. Add fit and export within each model "
           "before taking the median. This sum excludes shared preparation, encoding, scoring metrics, "
           "compatibility checks and the separate serving process. "
           f"[Test scores, fit time and RAM]({latest}.md#scores-latency-and-ram).")
    yield ""
    yield "| Split | Test rows | Values per row | Batch p95 µs | Test export ms | Fit + export s |"
    yield "|---|---:|---:|---:|---:|---:|"
    for k in SPLITS:
        source = reference["main"][k]
        rows = samples(passes[latest]["main"][k], k)
        _, batch, exported, total = zip(*(center(r) for r in rows.values()), strict=True)
        cells = [" / ".join(f"{x * scale:,.3f}" for x in column)
                 for column, scale in ((batch, .001), (exported, 1000), (total, 1))]
        yield (f'| {NAMES[k]} | {source["partitions"]["test"]["rows"]:,} | {max(source["classes"], 1)} '
               f'| {" | ".join(cells)} |')
    yield ""
    yield "## All supervised exports"
    yield ""
    yield ("Sum the [process walls](durations.md) across fits, including repeats of the same test rows. "
           "Each pass wrote 25,029,443 Float64 values across 227 files. Each regression emits one value "
           "per row, each classifier one per class. Ramps and follow-ups are separate from the comparisons above.")
    yield ""
    yield "| Pass | Track | Engine | Files | Rows | Values | Export s |"
    yield "|---|---|---|---:|---:|---:|---:|"
    for label, data in passes.items():
        totals = accounting(data, reference)
        for (track, engine), (n, rows, values, wall) in totals.items():
            yield f"| {label} | {track} | {ENGINES[engine]} | {n} | {rows:,} | {values:,} | {wall:,.4f} |"
    yield ""
    yield ("[Comparison rules](export.md) · [Rebuild and verify](README.md#generate-and-verify-a-report) · "
           "[Time per row on warm requests](batch-cost-scores.md)")


def chart(passes):
    latest = next(reversed(passes))
    results = comparisons(passes[latest])
    labels = ("Batch-64 p95", "Test export", "Fit + export", "Joint with score")
    description = ("Main splits out of 34 with lower warm batch p95, lower test export wall, "
                   "lower fit plus export wall, or both lower fit plus export wall and better quality.")
    yield from lead_chart(latest, labels, {e: counts(v)[:4] for e, v in results.items()}, description)
