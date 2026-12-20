"""Replay the 14 remaining repeated p95 flags across three serving builds."""
from itertools import combinations
from statistics import median

from bike_serving import BIKE
from latency import SEEDS, Replay, decision, main
from report import NAMES

SINGLE = ("single",)
BATCH = ("batch",)
BOTH = SINGLE + BATCH
# Split, XGBoost sizes, ridge sizes. Each model runs once in each order
# even when both of its request sizes triggered the screen.
CASES = (
    ("movies", BOTH, SINGLE),
    ("housing", BOTH, BOTH),
    ("mixtures", (), SINGLE),
    ("energy_heat", (), SINGLE),
    ("energy_cool", (), BATCH),
    ("ames", BATCH, ()),
    ("ecg", SINGLE, BOTH),
)


def groups():
    for name, tree, ridge in CASES:
        if tree:
            yield name, "XGBoost", tuple(f"tree-{seed}" for seed in SEEDS), tree
        if ridge:
            yield name, "Ridge", ("linear",), ridge


REPLAY = Replay(
    "recurring", {f"{name}-{model}": (name, model)
                  for name, _, models, _ in groups() for model in models},
    "5061784588c43ea10c0122009bc09882a67ef6aa30008a4fa6a4c022caa1ee29",
    builds=BIKE.builds, scripts=BIKE.scripts, trees=BIKE.trees)


def outcomes(data):
    for name, engine, models, sizes in groups():
        labels = [f"{name}-{model}" for model in models]
        for size in sizes:
            checks = [decision(data["pairs"], labels, size, builds) for builds in combinations(REPLAY.builds, 2)]
            yield NAMES[name], engine, 1 if size == "single" else 64, len(labels), checks


def report(data):
    rows = list(outcomes(data))
    hits = [a[-1] and b[-1] for *_, (a, b, _) in rows]
    yield "# Seven splits · repeated serving flags"
    yield ""
    yield (f"**{sum(hits)} of {len(rows)} flags reproduced on both pass builds.** Each comparison uses the "
           "same saved models and 64 probe rows. Model loading is outside the request clock. "
           "MovieLens keeps the sparse values, columns and offsets. The other inputs are dense.")
    yield ""
    yield "| Split | Model | Rows | Median p95 µs · original → 002 → 003 | Both? |"
    yield "|---|---|---:|---:|---|"
    for (name, engine, size, _, (a, b, _)), hit in zip(rows, hits, strict=True):
        values = " → ".join(f"{v/1000:.3f}" for v in (*a[0], b[0][1]))
        yield f'| {name} | {engine} | {size} | {values} | {"Yes" if hit else "No"} |'
    yield ""
    yield ("Each worker contributes a median over six process p95s per model. For XGBoost the table "
           "takes the median of those three seed results. Ridge has one model per split.")
    yield ""
    yield "## Which comparisons crossed both limits?"
    yield ""
    yield ("Each cell shows **models** passing / **pairs with A first** passing / **pairs with B first** "
           "passing for worker A → B. Bold requires a strict majority in all three counts and a passing "
           "overall median. The [limits](recurring.md) are +25% and +1 µs per single or +10 µs per batch.")
    yield ""
    yield "| Split | Model | Rows | Original → 002 | Original → 003 | 002 → 003 |"
    yield "|---|---|---:|---:|---:|---:|"
    for name, engine, size, n, checks in rows:
        cells = []
        for _, count, orders, passed in checks:
            a, b = orders.values()
            cell = f"{count}/{n} · {a}/{3*n} · {b}/{3*n}"
            cells.append(f"**{cell}**" if passed else cell)
        yield f'| {name} | {engine} | {size} | {" | ".join(cells)} |'
    yield ""
    yield ("The last column is descriptive. The two pass builds have identical Python scripts "
           "and the same tree serving source. All three contrasts share observations. A miss "
           "cannot establish equal speed or explain a slower pass.")
    yield ""
    yield "## Process spread"
    yield ""
    yield ("Medians (ranges) over all six execution orders. The one-row and batch-64 clocks include "
           "Python calls or building a DMatrix. Peaks are worker high-water marks.")
    yield ""
    yield "| Saved model | Worker | One p95 µs | Batch-64 p95 µs | Peak MiB |"
    yield "|---|---|---|---|---|"
    for model in REPLAY.models:
        for build in REPLAY.builds:
            records = [t["pair"][build] for t in data["pairs"] if t["case"] == model]

            def span(values):
                return f"{median(values):.3f} ({min(values):.3f}–{max(values):.3f})"

            cells = [span([r[k][1]/1000 for r in records]) for k in BOTH]
            cells.append(span([r["peak_rss_bytes"]/2**20 for r in records]))
            yield f'| {model} | {build} | {" | ".join(cells)} |'
    yield ""
    yield ("All 324 processes matched their 129 saved probe rows byte for byte, including all five "
           "class margins on ECG5000. All 207,360 timed requests count. The other three recurring "
           "p95 flags use the [Bike protocol](bike-serving.md).")
    yield ""
    yield "[Protocol](recurring.md) · [Measurements](recurring.json) · [Reproduction](README.md)"


if __name__ == "__main__":
    main(REPLAY, report, __doc__)
