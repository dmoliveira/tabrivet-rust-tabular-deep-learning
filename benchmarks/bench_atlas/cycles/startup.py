"""Compare saved file sizes, loading and first predictions with warm one-row p95."""
from statistics import median
from typing import NamedTuple

from cycles.engines import CONTROLS, SPLITS
from evidence import SCALE, SEEDS, check
from report import ENGINES, NAMES

WORKERS = ("native", *CONTROLS)


class Cost(NamedTuple):
    size: int
    load: int
    first: int
    total: int
    warm: int


def samples(task, name):
    """Add the two clocks *within* one process before comparing across fits."""
    rows = {e: {} for e in WORKERS}
    for run in task["runs"]:
        engine, seed = run["engine"], run["seed"]
        if engine == "ramps":
            continue
        check(seed not in rows[engine], "duplicate startup worker")
        s = run["serving"]
        load, first = s["load_ns"], s["first_ns"]
        rows[engine][seed] = Cost(run["model_bytes"], load, first, load + first, s["single_ns"][1])
    seeds = SEEDS[:1] if name in SCALE else SEEDS
    check(list(rows["native"]) == list(rows["tree"]) == seeds and list(rows["linear"]) == [None],
          "startup seed coverage")
    return rows


def center(rows):
    return Cost(*map(median, zip(*rows.values(), strict=True)))


def history(passes):
    for label, data in passes.items():
        check(data["main"].keys() == set(SPLITS), "startup split coverage")
        yield label, {k: samples(data["main"][k], k) for k in SPLITS}


def summary(splits, control):
    leads = [0] * len(Cost._fields)
    reversals = []
    every = 0
    for name, rows in splits.items():
        a, b = center(rows["native"]), center(rows[control])
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            leads[i] += x < y
        if a.warm < b.warm and a.total > b.total:
            reversals.append(NAMES[name])
        if control == "tree":
            every += all(v.total < rows[control][seed].total for seed, v in rows["native"].items())
    return Cost(*leads), every if control == "tree" else "—", reversals


def startup(passes):
    records = dict(history(passes))
    label = next(reversed(records))
    latest = records[label]
    tree, linear = (summary(latest, e)[0] for e in CONTROLS)
    yield "# Model loading and the first prediction"
    yield ""
    yield (f"In [pass {label}]({label}.md), TabRivet took less time to load and score one row on "
           f"**{tree.total} of {len(latest)}** main splits against XGBoost and **{linear.total}** "
           f"against sklearn. For warm one-row p95 the counts were **{tree.warm}** and **{linear.warm}**.")
    yield ""
    yield ("**Load + first** adds the two measured intervals in each fresh serving process. "
           "It excludes process launch, input preparation and the gap between timers. The export worker "
           "has already read the model, so these runs do not measure cold storage or service startup.")
    yield ""
    yield "## When does the warm result reverse?"
    yield ""
    yield ("Counts show how often TabRivet had the smaller file or lower median time, excluding ties. "
           "The last column lists splits where TabRivet had lower warm p95 but higher load + first. "
           "**Every seed** requires lower load + first on each matching seed. sklearn ran once.")
    yield ""
    yield "| Pass | Against | File | Load | First | Load + first | Every seed | Warm p95 | Reversals |"
    yield "|---|---|---:|---:|---:|---:|---:|---:|---|"
    for number, splits in records.items():
        for engine in CONTROLS:
            c, every, reversals = summary(splits, engine)
            yield (f"| [{number}]({number}.md) | {ENGINES[engine]} | {c.size} | {c.load} | {c.first} | "
                   f"{c.total} | {every} | {c.warm} | {', '.join(reversals) or '—'} |")
    yield ""
    yield "## IMDb · sparse classification"
    yield ""
    pairs = [(v, splits["imdb"]["tree"][s]) for splits in records.values()
             for s, v in splits["imdb"]["native"].items()]
    count = sum(a.first < b.first and a.total > b.total for a, b in pairs)
    a, b = (center(latest["imdb"][e]) for e in ("native", "tree"))
    yield (f"In **{count} of {len(pairs)}** matching IMDb seed comparisons, TabRivet scored the first row "
           "faster than XGBoost but spent longer on load + first. The same three seeds recur in each pass. "
           f"In pass {label}, the median TabRivet file was {a.size:,} bytes and the XGBoost file was "
           f"{b.size:,} bytes. Median load times were {a.load/1e6:.3f} and {b.load/1e6:.3f} ms respectively. "
           "These clocks do not separate disk reads from decoding and setup.")
    yield ""
    yield "![IMDb median load plus first call and warm one-row p95 in microseconds, on separate scales](startup.svg)"
    yield ""
    yield "## What the workers time"
    yield ""
    yield ("* [TabRivet](../../native/bench_atlas/native.rs) checks the input layout and loads the "
           "SafeTensors model, including its saved mappings. The sparse text fits store column IDs as strings.")
    yield ("* [XGBoost](../../native/bench_atlas/tree.rs) loads the shared library and UBJ model and sets "
           "the CPU and thread count. Each prediction builds a fresh DMatrix.")
    yield ("* [sklearn](../linear.py) imports Python libraries and constructs the estimator before the load timer. "
           "The NPZ file contains coefficients and intercepts. Predictions include the Python call.")
    yield ""
    yield ("File sizes cover these artifacts only. All workers read prepared features. "
           "The [first call](../../native/bench_atlas/common.rs) scores the first probe row once. "
           "Warm p95 uses 512 rotating calls after 64 warm-ups. These clocks describe the measured "
           "paths on a shared host. Compare [quality, fit time and memory](engines.md) alongside latency.")
    yield ""
    yield f"## Pass {label} · file and latency by split"
    yield ""
    yield ("Times in µs. Each column shows its own median across fits, so load + first can differ "
           "from the sum of the two medians. The range gives the lowest and highest per-fit totals. "
           "The [scale screen](../scale.md) uses one seed. Ramps and follow-ups are excluded.")
    yield ""
    yield "| Split | Engine · n | File KiB | Load | First | Load + first | Total range | Warm p95 |"
    yield "|---|---|---:|---:|---:|---:|---:|---:|"
    for name, rows in latest.items():
        for engine, fits in rows.items():
            c = center(fits)
            totals = [v.total / 1000 for v in fits.values()]
            span = f"{min(totals):,.3f}–{max(totals):,.3f}" if len(fits) > 1 else "—"
            yield (f"| {NAMES[name]} | {ENGINES[engine]} · {len(fits)} | {c.size/1024:,.2f} | "
                   f"{c.load/1000:,.3f} | {c.first/1000:,.3f} | {c.total/1000:,.3f} | {span} | {c.warm/1000:,.3f} |")
    yield ""
    yield "[Pass history](trends.md) · [Rebuild from numbered reports](README.md#generate-and-verify-a-report)"


def chart(passes):
    rows = [(label, e, center(splits["imdb"][e])) for label, splits in history(passes) for e in WORKERS]
    height = 122 + 94 * len(passes)
    yield (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 850 {height}" '
           'role="img" aria-labelledby="title desc">')
    yield '<title id="title">IMDb · one-row latency by pass</title>'
    yield ('<desc id="desc">Median load plus first score and warm p95 in microseconds. '
           'Each column starts at zero and has its own scale. Shorter bars mean lower time.</desc>')
    yield f'<rect width="850" height="{height}" rx="12" fill="#f6f8fb"/>'
    yield '<g font-family="system-ui,sans-serif" fill="#172e49" font-size="16">'
    yield '<text x="22" y="32" font-size="21" font-weight="700">IMDb · one row, two timing windows</text>'
    yield '<text x="22" y="58">Median µs by pass · separate scales · lower is better</text>'
    for x, label in ((22, "Pass"), (85, "Engine"), (190, "Load + first"), (538, "Warm p95")):
        yield f'<text x="{x}" y="91" font-weight="600">{label}</text>'
    colors = {"native": "#08766d", "tree": "#355ba7", "linear": "#9c4b21"}
    maxima = max(v.total for _, _, v in rows), max(v.warm for _, _, v in rows)
    for i, (label, engine, cost) in enumerate(rows):
        y = 117 + (i // 3) * 94 + (i % 3) * 26
        if engine == "native":
            yield f'<text x="22" y="{y}">{label}</text>'
        yield f'<text x="85" y="{y}">{ENGINES[engine]}</text>'
        for x, v, high in zip((190, 538), (cost.total, cost.warm), maxima, strict=True):
            width = 210 * v / high
            yield f'<rect x="{x}" y="{y-13}" width="{width:.3f}" height="15" fill="{colors[engine]}"/>'
            yield f'<text x="{x+width+8:.3f}" y="{y}">{v/1000:,.3f}</text>'
    yield '</g></svg>'
