"""Replay the four recurring Housing and Ames flags against retained regression models."""
from statistics import median

from latency import BUILDS, Replay, SEEDS, decision, main

HOUSING, AMES = [tuple(f"{split}-tree-{s}" for s in SEEDS) for split in ("housing", "ames")]
RIDGE = ("ames-linear",)
MODELS = {name: tuple(name.split("-", 1)) for name in (*HOUSING, *AMES, *RIDGE)}
HOMES = Replay("homes", MODELS, "7d217f629e5bd0bae3ea4bf6eca942dc8a7c0f732d0251aa16fe92bfb1823e90")
FLAGS = (("Housing · XGBoost", HOUSING, "single"), ("Housing · XGBoost", HOUSING, "batch"),
         ("Ames · XGBoost", AMES, "batch"), ("Ames · sklearn ridge", RIDGE, "batch"))


def report(data):
    yield "# Housing and Ames · serving the same saved models"
    yield ""
    yield ("Six alternating pairs per model, original worker → pass 002 worker. The screen requires "
           "a p95 increase of at least 25% and 1 µs for one row or 10 µs for 64. Both limits must "
           "hold on the median of model medians, on most models and in most pairs in each order.")
    yield ""
    yield "| Flag | Rows | Median p95 µs ↓ | Models | Original first | 002 first | Reproduced? |"
    yield "|---|---:|---|---:|---:|---:|---|"
    for title, group, size in FLAGS:
        center, count, orders, found = decision(data["pairs"], group, size)
        n = len(group)
        yield (f'| {title} | {1 if size == "single" else 64} | {center[0]/1000:.3f} → {center[1]/1000:.3f} '
               f'| {count}/{n} | {orders["original"]}/{3*n} | {orders["002"]}/{3*n} '
               f'| {"Yes" if found else "No"} |')
    yield ""
    yield "| Model | Single p95 µs (range) | Batch-64 p95 µs (range) | Worker peak MiB |"
    yield "|---|---|---|---|"
    for name in MODELS:
        pairs = [r["pair"] for r in data["pairs"] if r["case"] == name]

        def cell(size):
            def show(key):
                if size == "peak_rss_bytes":
                    return f'{median(r[key][size] for r in pairs)/2**20:.3f}'
                p95 = [r[key][size][1]/1000 for r in pairs]
                return f"{median(p95):.3f} ({min(p95):.3f}–{max(p95):.3f})"
            return " → ".join(map(show, BUILDS))

        yield f'| {name} | {cell("single")} | {cell("batch")} | {cell("peak_rss_bytes")} |'
    yield ""
    yield ("All 84 processes reproduced their 129 saved outputs byte for byte. The largest "
           "Ames ridge difference against the full test export was 9.5367431640625e-07, within "
           "the original tolerance. The 53,760 timed requests include the Python boundary or a "
           "fresh DMatrix. Each range spans six process p95s. Other request sizes are descriptive. "
           "A negative result cannot establish equivalence or explain a previous slowdown.")
    yield ""
    yield "[Protocol](homes.md) · [Measurements](homes.json) · [Reproduction](README.md)"


if __name__ == "__main__":
    main(HOMES, report, __doc__)
