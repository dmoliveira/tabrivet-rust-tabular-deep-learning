"""Check complete pass reports together and summarize recurring cost and quality flags."""
import argparse
from pathlib import Path
from statistics import median
import sys
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from companions import published_tracks
from cycle_report import ENGINES, MIB, NAMES, archive, compared, cost_flags
from cycle_tracks import rows
from cycles.durations import durations
from cycles.engines import chart as engine_chart, engines
from cycles.exports import chart as export_chart, exports
from cycles.fit_clocks import fit_clocks
from cycles.recommendations import chart as recommendation_chart, recommendations
from cycles.sessions import chart as session_chart, sessions
from cycles.startup import chart as startup_chart, startup
from evidence import check, read

MEMORY = {"m5": "M5", "dense": "HIGGS dense", "pilot": "HIGGS pilot", "fashion": "Fashion-MNIST",
          "porto": "Porto Seguro", "santander": "Santander", "credit": "Home Credit"}


def memory_chart(passes):
    """Show successful group samples on one common scale, even if future guards differ."""
    ceiling = max(d["manifest"]["guard_mib"][0] for d in passes.values())
    width = 108 + 132*len(MEMORY)
    height = 156 + 62*len(passes)
    yield (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
           'role="img" aria-labelledby="title desc">')
    yield '<title id="title">Peak sampled group memory by pass, in MiB</title>'
    yield (f'<desc id="desc">Every track runs from zero to {ceiling:,} MiB. '
           'Numbers are the largest process-group sample in each successful job. '
           'Failed attempts and individual worker peaks are in the pass reports.</desc>')
    yield f'<rect width="{width}" height="{height}" fill="#f6f8fb" rx="12"/>'
    yield '<g font-family="system-ui,sans-serif" fill="#172e49">'
    yield '<text x="26" y="36" font-size="23" font-weight="700">Highest group sample · MiB</text>'
    yield (f'<text x="26" y="63" font-size="16" fill="#465c70">Successful jobs only · '
           f'Each track spans 0–{ceiling:,} MiB</text>')
    yield '<g font-size="15" font-weight="600" text-anchor="middle">'
    yield '<text x="48" y="102">Pass</text>'
    for j, label in enumerate(MEMORY.values()):
        yield f'<text x="{154+132*j}" y="102">{label}</text>'
    yield '</g>'
    for i, (number, data) in enumerate(passes.items()):
        y = 116 + 62*i
        color = "#ffffff" if i % 2 == 0 else "#edf2f7"
        yield f'<rect x="14" y="{y}" width="{width-28}" height="60" rx="6" fill="{color}"/>'
        yield f'<text x="48" y="{y+36}" font-size="17" font-weight="700" text-anchor="middle">{number}</text>'
        for j, key in enumerate(MEMORY):
            proc = data["processes"][key]
            value = proc["sampled_group_bytes"]/MIB
            x = 100 + 132*j
            mark = "*" if "allocator" in proc else ""
            label = f"{value:,.1f}{mark}" if proc["samples"] else "—"
            yield f'<text x="{x+54}" y="{y+25}" font-size="17" text-anchor="middle">{label}</text>'
            yield f'<rect x="{x}" y="{y+36}" width="108" height="9" rx="3" fill="#d7e1eb"/>'
            if proc["samples"]:
                yield (f'<rect x="{x}" y="{y+36}" width="{108*value/ceiling:.2f}" '
                       'height="9" rx="3" fill="#08766d"/>')
    yield (f'<text x="26" y="{height-13}" font-size="14" fill="#465c70">'
           '* Nonstandard allocator. A dash means no sample was taken.</text>')
    yield '</g></svg>'


def summarize(data, reference, prior):
    trials = [(row, old) for _, _, row, old in compared(data, reference)]
    changes = [sum(row[k] != old[k] for row, old in trials) for k in ("model", "selected", "answers", "metrics")]
    values = [(a[3], b[3]) for job, item in data["companions"].items()
              for a, b in zip(rows(job, item), rows(job, prior[job]), strict=True)]
    check(len(trials) == 227 and len(values) == 33, "changed study schedule")
    flags = {(group, key, engine, unit): (before, after, count, n)
             for group, key, engine, unit, before, after, count, n in cost_flags(data, reference)}
    return changes, sum(a != b for a, b in values), flags


def flagged(history):
    latest = next(reversed(history))
    current = history[latest]
    previous = list(history.values())[-2] if len(history) > 1 else {}
    repeated = current.keys() & previous.keys()
    yield "## Which costs keep crossing the threshold?"
    yield ""
    if len(history) == 1:
        yield "Only one full pass is available. A recurring flag needs two consecutive passes."
        return
    yield (f'Of **{len(current)}** flags in pass {latest}, **{len(repeated)}** also crossed both '
           f'limits in the preceding pass. {len(previous.keys() - current.keys())} earlier flags '
           "fell below the screen. Each pass uses the same published baseline. "
           "A repeated flag warrants a paired measurement. It does not identify the cause.")
    if not current:
        return
    yield ""
    yield "| Track · split | Model | Cost | Original → latest | Seeds | Passes flagged | Consecutive now |"
    yield "|---|---|---|---:|---:|---|---:|"

    def streak(key):
        count = 0
        for flags in reversed(history.values()):
            if key not in flags:
                break
            count += 1
        return count

    for key in sorted(current, key=lambda k: (-streak(k), k)):
        group, name, engine, unit = key
        a, b, count, n = current[key]
        labels = ", ".join(label for label, flags in history.items() if key in flags)
        yield (f"| {group} · {NAMES[name]} | {ENGINES[engine]} | {unit} | {a:,.3f} → {b:,.3f} "
                f"| {count}/{n} | {labels} | {streak(key)} |")


class ServingFlag(NamedTuple):
    group: str
    name: str
    engine: str
    rows: int
    original: list[float]
    fresh: list[float]
    higher: int
    seeds: int

    @property
    def spread(self):
        return self.fresh[1] / self.fresh[0]


def request_times(data, reference):
    """Pair each serving flag with the same workers' p50 and p99, without pooling requests."""
    sizes = {"One row µs": ("single_ns", 1), "64 rows µs": ("batch_ns", 64)}
    for group, name, engine, unit, before, after, _, n in cost_flags(data, reference):
        if unit not in sizes:
            continue
        key, rows = sizes[unit]
        clocks = [{r["seed"]: r["serving"][key] for r in source[group][name]["runs"] if r["engine"] == engine}
                  for source in (reference, data)]
        old, fresh = clocks
        check(old.keys() == fresh.keys() and len(old) == n, "serving seed mismatch")
        a, b = [[median(v)/1000 for v in zip(*values.values(), strict=True)] for values in clocks]
        check((a[1], b[1]) == (before, after), "flag and serving times disagree")
        higher = sum(fresh[seed][0] > old[seed][0] for seed in old)
        yield ServingFlag(group, name, engine, rows, a, b, higher, n)


def serving(passes, reference):
    yield "# Serving flags · typical and slow requests"
    yield ""
    yield ("A higher p95 can coincide with a lower median. These tables show every warm request "
           "size that crossed the [p95 screen](README.md#cost-screen). The other percentiles "
           "describe those flags; they do not change the decision. Compare each pass to the "
           "[original study](../results.json).")
    yield ""
    yield "| Pass | One-row flags | Batch-64 flags | p50 unchanged or lower | p99 higher | Largest fresh p95 / p50 |"
    yield "|---|---:|---:|---:|---:|---:|"
    for label, data in passes.items():
        flags = list(request_times(data, reference))
        singles = sum(r.rows == 1 for r in flags)
        lower = sum(r.fresh[0] <= r.original[0] for r in flags)
        higher = sum(r.fresh[2] > r.original[2] for r in flags)
        widest = max((r.spread for r in flags), default=None)
        ratio = "—" if widest is None else f"{widest:.2f}×"
        yield f"| [{label}]({label}.md) | {singles} | {len(flags)-singles} | {lower} | {higher} | {ratio} |"
    yield ""
    yield ("Counts are split × engine × request size, with main and follow-up splits kept separate. "
           "Each process contributes nearest ranks from 512 rotating singles or 128 batches of 64. "
           "For batches p95 is the seventh slowest request and p99 the second slowest. "
           "For each percentile take the median over seeds, never a pooled sample. "
           "A large spread alone cannot identify its cause.")
    yield ""
    yield f"## Pass {label} · original → fresh, µs per request"
    yield ""
    if not flags:
        yield "No warm p95 crossed the screen in this pass."
        return
    yield ("Sorted by fresh p95 divided by fresh p50. The last column counts matching seeds "
           "with a higher p50, even if the increase was small. sklearn has one deterministic fit.")
    yield ""
    yield "| Track · split | Engine | Rows | p50 | p95 | p99 | Fresh p95 / p50 | p50 higher |"
    yield "|---|---|---:|---:|---:|---:|---:|---:|"
    for r in sorted(flags, key=lambda r: -r.spread):
        spans = " | ".join(f"{x:,.3f} → {y:,.3f}" for x, y in zip(r.original, r.fresh, strict=True))
        yield (f"| {r.group} · {NAMES[r.name]} | {ENGINES[r.engine]} | {r.rows} | {spans} | "
               f"{r.spread:.2f}× | {r.higher}/{r.seeds} |")
    yield ""
    yield "[Cost history](trends.md) · [Clock definitions](README.md#reading-the-clocks)"


def render(passes, reference):
    prior = published_tracks()
    history = {}
    yield "# Bench Atlas · full-pass history"
    yield ""
    yield ("Each linked report covers 50 catalogue entries: 44 full-data evaluations, five parser "
           "checks and one missing archive. Changes are relative to the [original scores](../scores.md). "
           "Models, checkpoints, predictions and metrics count affected fits out of 227. The companion "
           "column counts changed primary values before rounding, out of 33 method rows.")
    yield ""
    yield "| Pass | Revision | Models | Checkpoints | Prediction files | Scalar metrics | Companion | Native flags | Other flags | Failed attempts |"
    yield "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    for label, data in passes.items():
        changes, other, flags = summarize(data, reference, prior)
        history[label] = flags
        native = sum(key[2] in ("native", "ramps") for key in flags)
        failed = sum(map(len, data["failures"].values()))
        yield (f'| [{label}]({label}.md) | `{data["manifest"]["revision"][:8]}` | '
               f'{changes[0]} | {changes[1]} | {changes[2]} | {changes[3]} | {other} | '
               f'{native} | {len(flags)-native} | {failed} |')
    yield ""
    yield ("Flags count [supervised cost increases](README.md#cost-screen) by split, engine and "
           "cost. Native includes numeric ramps. Other flags are XGBoost and sklearn. Failed "
           "attempts count workload attempts, excluding setup. Click a pass number for the "
           "full scores, worker peaks, serving latency and retry log. "
           "[Compare p50, p95 and p99 on flagged requests](serving.md). "
           "[Compare job times, retries and gaps](durations.md). "
           "[Compare elapsed and CPU time for training](fit-clocks-scores.md). "
           "[Compare TabRivet to each reference engine](engines.md). "
           "[Compare loading, first predictions and warm latency](startup.md). "
           "[Compare warm batches with full test exports](exports.md). "
           "[Separate cosine search from popularity fallback](recommendations.md). "
           "[Compare repeat and new-product hits on OTTO](sessions.md).")
    yield ""
    yield "## Resource-intensive jobs"
    yield ""
    yield "![Highest sampled memory across seven large jobs per pass. Full numbers in each linked run log.](memory.svg)"
    yield ""
    yield ("Successful process groups only. Each entry shows **highest sampled MiB / whole-job seconds**. "
           "An asterisk identifies a special allocator. Group samples are not worker high-water marks. "
           "Separate runs on a shared host cannot measure an isolated speedup.")
    yield ""
    yield "| Pass | M5 | HIGGS pilot | HIGGS dense | Fashion-MNIST | Highest group sample · MiB | Lowest free disk · MiB |"
    yield "|---|---:|---:|---:|---:|---:|---:|"
    for label, data in passes.items():
        jobs = data["processes"]
        high = max(jobs, key=lambda k: jobs[k]["sampled_group_bytes"])
        low = min(v["minimum_free_bytes"] for v in jobs.values())
        costs = []
        for k in ("m5", "pilot", "dense", "fashion"):
            p = jobs[k]
            mark = " \\*" if "allocator" in p else ""
            peak = f'{p["sampled_group_bytes"]/MIB:,.1f}' if p["samples"] else "—"
            costs.append(f'{peak} / {p["wall_s"]:,.1f}{mark}')
        yield (f'| [{label}]({label}.md#run-log) | {" | ".join(costs)} | '
               f'{high} · {jobs[high]["sampled_group_bytes"]/MIB:,.1f} | {low/MIB:,.1f} |')
    yield ""
    yield "### Preparation versus training"
    yield ""
    yield ("Preparation covers the split and its files. Fashion-MNIST fit times sum the three native "
           "fits and the three XGBoost fits separately. sklearn and dense HIGGS each have one fit. "
           "The whole job also includes encoding, export and compatibility checks.")
    yield ""
    yield "| Pass | Fashion prep s | Native fits s | XGBoost fits s | sklearn fit s | Dense HIGGS prep s | Native fit s |"
    yield "|---|---:|---:|---:|---:|---:|---:|"
    for label, data in passes.items():
        fashion = data["main"]["fashion"]
        dense = data["companions"]["dense"]
        times = [sum(r["fit"]["wall_s"] for r in fashion["runs"] if r["engine"] == key)
                 for key in ("native", "tree", "linear")]
        yield (f'| {label} | {fashion["preparation_s"]:.2f} | {times[0]:.2f} | {times[1]:.2f} | '
               f'{times[2]:.2f} | {dense["preparation_s"]:.2f} | {dense["run"]["fit"]["wall_s"]:.2f} |')
    yield ""
    yield ("[M5 paired study](../../atlas_temporal/#lower-memory-m5-evaluation) · "
           "[HIGGS bounded replay](../../atlas_higgs/memory-scores.md) · "
           "[Fashion reader pairs](fashion-scores.md)")
    yield ""
    yield from flagged(history)
    yield ""
    yield ("[Bike pairs](bike-scores.md) · [Bank and HAR](classifiers-scores.md) · "
           "[Cancer and Fashion](latency-scores.md) · [Housing and Ames](homes-scores.md) · "
           "[Four native pass 003 flags](native-003-scores.md)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="regenerate full-pass summaries and charts")
    args = parser.parse_args()
    base = read(HERE.parent / "results.json")
    files = sorted(HERE.glob("[0-9][0-9][0-9].json"))
    check(files and [p.stem for p in files] == [f"{i:03}" for i in range(1, len(files)+1)], "pass numbering")
    verified = dict(archive(files, base))
    for name, lines in (("trends.md", render(verified, base)), ("serving.md", serving(verified, base)),
                         ("durations.md", durations(verified)), ("memory.svg", memory_chart(verified)),
                         ("fit-clocks-scores.md", fit_clocks(verified)),
                         ("engines.md", engines(verified)), ("engines.svg", engine_chart(verified)),
                         ("exports.md", exports(verified, base)), ("exports.svg", export_chart(verified)),
                         ("startup.md", startup(verified)), ("startup.svg", startup_chart(verified)),
                         ("recommendations.md", recommendations(verified)),
                         ("recommendations.svg", recommendation_chart(verified)),
                         ("sessions.md", sessions(verified)), ("sessions.svg", session_chart(verified))):
        text = "\n".join(lines) + "\n"
        dest = HERE / name
        if args.write:
            dest.write_text(text, encoding="utf-8")
        else:
            check(text == dest.read_text(encoding="utf-8"), f"{name}: full-pass history drift")
    print(f"Verified {len(verified)} full passes and their cost history")
