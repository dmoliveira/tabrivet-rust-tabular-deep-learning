"""Replay the five pass 003 serving flags on expanded Bike and Concrete inputs."""
from dataclasses import replace
from statistics import median

from bike_serving import BIKE, RIDGE, TREE
from cycle_clocks import fingerprint
from latency import decision, main

REPLAY = replace(
    BIKE, name="expanded", track="followup",
    models={**BIKE.models, "concrete-linear": ("concrete", "linear")},
    served="0cd2064b954385600b19f0aa61bb8244aecbc76537b6eca0ece5f2df25126790",
    recovery="197b09c280f05c6a68d95e3919fb99406714e0f61b9f1c4247843b3e878e5711")
FLAGS = (("Bike · XGBoost", TREE, "single"), ("Bike · XGBoost", TREE, "batch"),
         ("Bike · ridge", RIDGE, "single"), ("Bike · ridge", RIDGE, "batch"),
         ("Concrete · ridge", ("concrete-linear",), "batch"))
PRIMARY = ("original", "003")
TAIL_NS = 852_208


def report(data):
    pairs = data["pairs"]
    checks = [(label, size, len(models), decision(pairs, models, size, PRIMARY))
              for label, models, size in FLAGS]
    yield "# Expanded inputs · pass 003 serving replay"
    yield ""
    yield (f"**{sum(result[-1] for *_, result in checks)} of five flags reproduced.** "
           "Only original → 003 determines the outcome. Bike uses 111 channels and random-split "
           "Concrete uses 30. The [main Bike replay](bike-serving-scores.md) uses 14.")
    yield ""
    yield "| Split · worker | Rows | Median p95 µs ↓ original → 003 | Models | Original first | 003 first | Reproduced? |"
    yield "|---|---:|---:|---:|---:|---:|---|"
    for label, size, n, ((a, b), count, orders, passed) in checks:
        yield (f'| {label} | {1 if size == "single" else 64} | {a/1000:.3f} → {b/1000:.3f} | '
               f'{count}/{n} | {orders["original"]}/{3*n} | {orders["003"]}/{3*n} | {"Yes" if passed else "No"} |')
    yield ""
    yield ("Both thresholds (25% and 1 µs per single or 10 µs per batch) must hold on the median "
           "of model medians, most models and most pairs in each order. Each model contributes "
           "six processes per worker.")
    yield ""
    yield "## Recovery after the pressure stop" if "recovered" in data else "## Collection"
    yield ""
    note = data.get("recovered")
    if note:
        yield (f'The interrupted run supplied {note["groups"]} complete triples (prefix digest '
               f'`{note["retained"]}`). The next Bike ridge worker wrote its predictions but no '
               'timings. The retry restarted that triple and ran the remaining 81 processes. '
               f'The [recovery record](expanded.json) has SHA-256 `{fingerprint(note)}`.')
    else:
        yield "No stopped-prefix recovery was used."
    yield ""
    yield "## Bike ridge · slow batches"
    yield ""
    yield ("In [pass 003](003.md) the seventh slowest of 128 batches took 852.208 µs. "
           "These counts use that same p95 cutoff. Each batch contains 64 rows.")
    yield ""
    yield "| Worker | Processes at or above cutoff | Six process p95s in block order, µs |"
    yield "|---|---:|---|"
    for build in REPLAY.builds:
        tails = [p["pair"][build]["batch"][1] for p in pairs if p["case"] == "bike-linear"]
        values = ", ".join(f"{v/1000:.3f}" for v in tails)
        yield f"| {build} | {sum(v >= TAIL_NS for v in tails)}/{len(tails)} | {values} |"
    yield ""
    yield "## Pass 002 diagnostics"
    yield ""
    yield ("The pass workers use identical Python scripts and the same tree serving source. "
           "These comparisons reuse the same triples. Each cell gives the median p95 in µs "
           "and whether the paired thresholds held.")
    yield ""
    yield "| Split · worker | Rows | Original → 002 | 002 → 003 |"
    yield "|---|---:|---|---|"
    for label, models, size in FLAGS:
        cells = []
        for builds in (("original", "002"), ("002", "003")):
            (a, b), _, _, passed = decision(pairs, models, size, builds)
            cells.append(f'{a/1000:.3f} → {b/1000:.3f} · {"Yes" if passed else "No"}')
        yield f'| {label} | {1 if size == "single" else 64} | {" | ".join(cells)} |'
    yield ""
    yield "## Typical and slow requests"
    yield ""
    yield ("Median nearest-rank p50 / p95 / p99 in µs across six processes, with the range "
           "of the six p95s in parentheses. Worker high-water RSS excludes the supervisor.")
    yield ""
    yield "| Saved model | Worker | One row | Batch of 64 | Peak MiB |"
    yield "|---|---|---|---|---:|"
    for model in REPLAY.models:
        for build in REPLAY.builds:
            rows = [p["pair"][build] for p in pairs if p["case"] == model]
            cells = []
            for size in ("single", "batch"):
                samples = [r[size] for r in rows]
                times = " / ".join(f"{median(x)/1000:.3f}" for x in zip(*samples, strict=True))
                tails = [x[1]/1000 for x in samples]
                cells.append(f"{times} ({min(tails):.3f}–{max(tails):.3f})")
            peak = median(r["peak_rss_bytes"] for r in rows) / 2**20
            yield f'| {model} | {build} | {" | ".join(cells)} | {peak:.3f} |'
    yield ""
    yield ("All 90 processes matched the 129 saved outputs per model byte for byte. Each ran "
           "512 timed singles and 128 timed batches. All 57,600 requests count, including "
           "the Python boundary or fresh DMatrix. A miss cannot establish equivalence or explain "
           "the earlier delay.")
    yield ""
    yield "[Protocol](expanded.md) · [Measurements](expanded.json) · [Reproduction](README.md#expanded-inputs)"


if __name__ == "__main__":
    main(REPLAY, report, __doc__)
