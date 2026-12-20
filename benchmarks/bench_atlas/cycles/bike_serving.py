"""Check Bike Sharing p95 with the original, pass 002 and pass 003 workers."""
from itertools import combinations
from statistics import median

from latency import BUILDS, SCRIPTS, SEEDS, TREES, Replay, decision, main

TREE = tuple(f"bike-tree-{seed}" for seed in SEEDS)
RIDGE = ("bike-linear",)
BIKE = Replay(
    "bike-serving", {name: tuple(name.split("-", 1)) for name in (*TREE, *RIDGE)},
    "12d70fde10056b17c37de879f25f8b5615924a20b607c7df7e0706be4c82823c",
    builds=(*BUILDS, "003"), scripts=(*SCRIPTS, SCRIPTS[1]),
    trees=(*TREES, "34b349c41a7c4d22a3194595ea69b107bed133a9a59842ef28829c68311d99d4"))
FLAGS = (("XGBoost", TREE, "single"), ("XGBoost", TREE, "batch"), ("sklearn ridge", RIDGE, "single"))


def report(data):
    checks = {}
    repeated = 0
    for label, models, size in FLAGS:
        comparisons = {pair: decision(data["pairs"], models, size, pair) for pair in combinations(BIKE.builds, 2)}
        checks[label, size] = comparisons
        repeated += all(comparisons["original", arm][-1] for arm in BIKE.builds[1:])
    yield "# Bike Sharing · three-worker serving replay"
    yield ""
    yield (f"**{repeated} of 3 flags reproduced on both pass builds.** Each row compares fresh processes "
           "on the same saved models. The first two comparisons per flag decide the result. "
           "The 002 → 003 check is descriptive: the Python scripts are identical and the two "
           "tree executables use the same serving source.")
    yield ""
    yield "| Model | Rows | A → B | Median p95 µs ↓ | Models | A first | B first | Crossed? |"
    yield "|---|---:|---|---:|---:|---:|---:|---|"
    for label, models, size in FLAGS:
        n = len(models)
        for (a, b), (center, count, orders, passed) in checks[label, size].items():
            yield (f'| {label} | {1 if size == "single" else 64} | {a} → {b} | '
                   f'{center[0]/1000:.3f} → {center[1]/1000:.3f} | {count}/{n} | '
                   f'{orders[a]}/{3*n} | {orders[b]}/{3*n} | {"Yes" if passed else "No"} |')
    yield ""
    yield ("The [screen](bike-serving.md) requires increases of at least 25% and 1 µs for singles "
           "or 10 µs for batches. Both limits apply to the median of model medians, a strict "
           "majority of models and a strict majority of pairs in each relative order.")
    yield ""
    yield "## Spread across the six execution orders"
    yield ""
    yield "| Model | Worker | One p95 µs | Batch-64 p95 µs | Peak MiB |"
    yield "|---|---|---|---|---|"
    for name in BIKE.models:
        for build in BIKE.builds:
            rows = [p["pair"][build] for p in data["pairs"] if p["case"] == name]

            def span(values):
                return f"{median(values):.3f} ({min(values):.3f}–{max(values):.3f})"

            times = [span([r[size][1]/1000 for r in rows]) for size in ("single", "batch")]
            peak = span([r["peak_rss_bytes"]/2**20 for r in rows])
            yield f'| {name} | {build} | {times[0]} | {times[1]} | {peak} |'
    yield ""
    yield ("Medians (ranges) over six processes. All 72 processes matched their 129 original "
           "served values byte for byte, including the ridge rounding difference against full "
           "scoring. The 46,080 timed requests include the Python boundary or a fresh DMatrix. "
           "Each triple supplies all three contrasts, so they share observations. A negative "
           "result cannot establish equivalence or explain the earlier slowdowns.")
    yield ""
    yield "[Protocol](bike-serving.md) · [Measurements](bike-serving.json) · [Reproduction](README.md)"


if __name__ == "__main__":
    main(BIKE, report, __doc__)
