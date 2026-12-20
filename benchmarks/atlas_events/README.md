# Full event replay

[Frozen design](PROTOCOL.md) · [Amazon aggregates](amazon.json) ·
[RetailRocket aggregates](rocket.json) · [Across visits](history-scores.md)

## What changed when we used the shopper's history?

On **RetailRocket**, recent products followed by likely next items
increased Recall@20 from **0.19244 to 0.24729** against cosine. Of the
13,615 additional hits, 10,916 were repeats and 2,699 were products new
to the shopper. The transaction slice had just 57 new-product targets:
11 hits against three. On **All Beauty** the new rule found six new
products that cosine missed and lost five. A net gain of one hit gives
little reason to switch there.

| Source | Primary metric ↑ | Cosine | Recent | Recent + next | First-time hits in the same order |
|---|---|---:|---:|---:|---:|
| All Beauty | NDCG@10 | 0.008387 | 0.008066 | 0.008410 | 266 → 259 → 267 |
| RetailRocket | Recall@20 | 0.192440 | 0.203741 | 0.247292 | 10,171 → 2,122 → 12,870 |

All three methods use the same time cutoff and popularity fallback.
For the two recency methods, keep the latest distinct available items
from **earlier** timestamps. Only the last method inserts successors
before popularity. Fit the index once on chronological pre-test histories.
An unavailable last item has no successors, even if the shopper has
other products in the catalogue.

```rust
use tabrivet::ranking::{NextItems, RecentItems};

// Two shoppers, in chronological order within each history.
let index = NextItems::fit(5, &[0, 3, 5], &[1, 0, 3, 0, 2], 3, 1024)?;
let mut shelf = RecentItems::new(3)?;
shelf.set_history(&[4, 0]); // oldest first; the current group is still hidden
let popular = [0, 1, 2];
assert_eq!(shelf.fill(&popular), [0, 4, 1]);
assert_eq!(shelf.fill_from([index.after(0), &popular]), [0, 4, 2]);
```

The [scores and costs](history-scores.md) include eligible and ineligible
targets, repeat and first-time hits, gains and losses and known-seed
timings. These are exploratory comparisons on known holdouts. The
[protocol](history.md) did not select a new default.

## Popularity and cosine

Native cosine improved both primary metrics in this replay. The Amazon
gain was small: 12,962 of 14,212 requests used the popularity fallback.
On Rocket, 52,168 of 246,924 targets were repeats. Transaction-only
Recall@20 rose from 0.016619 to 0.732153 on 1,765 groups, but 1,840 of
1,897 purchased targets had prior interactions. This is weak evidence
for recommending *new* products.

| Source | Train / validation / test rows | Requests | Metric ↑ | Popularity → native | Reachable targets | Distinct item coverage |
|---|---:|---:|---|---:|---:|---:|
| All Beauty | 659,565 / 27,558 / 14,405 | 14,212 | NDCG@10 | 0.007131 → 0.008387 | 11,334 / 14,212 | 71.54% |
| Rocket | 2,262,404 / 246,734 / 246,963 | 246,746 | Recall@20 | 0.011821 → 0.192440 | 232,098 / 246,924 | 86.70% |

| Native | Build ms p50/95/99 | All requests µs p50/95/99 | Known seed µs p50/95/99 | Peak Rust / Python MiB |
|---|---:|---:|---:|---:|
| All Beauty | 79 / 135 / 135 | 0.042 / 96 / 145 | 97 / 254 / 2,447 | 60.7 / 296.4 |
| Rocket | 235 / 286 / 286 | 0.042 / 414 / 1,330 | 244 / 592 / 3,010 | 158.0 / 1,040.8 |

Both overall request medians reflect fallback, not index search. See JSON
for control timings, exact boundaries, coverage slices and storage.
The [full-pass comparison](../bench_atlas/cycles/recommendations.md) shows
how often cosine search ran and how much of the request time it used.

## Visiting only shared products

The [paired follow-up](paired.md) compared the original full scan with
selective posting visits. All **260,958** request lists matched in order,
including **5,077,040** returned IDs per pass. Both datasets passed the
predeclared gate in all three pairs. The index, CSR and session byte
budgets matched. The table gives medians of three processes **per build**
on the same shared host. These timings cover known seeds, including fill.

| Replay | Known requests | p50 µs ↓ | p95 µs ↓ | p99 µs ↓ | Total s ↓ | Worker peak MiB ↓ |
|---|---:|---:|---:|---:|---:|---:|
| All Beauty | 1,250 | 99.58 → 3.50 | 204.75 → 46.46 | 378.25 → 137.50 | 0.159 → 0.014 | 63.38 → 62.53 |
| Rocket | 113,370 | 296.96 → 21.75 | 1,661.96 → 341.00 | 8,385.58 → 990.08 | 75.916 → 12.331 | 157.28 → 162.20 |

The [three individual pairs](paired.json) varied considerably: on Rocket
the ratios of total time before/after were 8.90, 5.97 and 3.40. The extra
4.92 MiB in the median Rocket process peak is a measured cost, even though
the logical session size stayed at 1,804,216 bytes. Amazon's 91.2% fallback
rate limits how often its users benefit.

## Reproduction

Use Python 3.11+ (stdlib, Unix) and a release build of `main.rs`. From the
repository root with the `atlas_events` example registered:

```sh
cargo build --locked --offline --no-default-features --release -j2 --example atlas_events
python3 benchmarks/atlas_events/evaluate.py amazon --data-root ../BenchAtlas
python3 benchmarks/atlas_events/evaluate.py rocket --data-root ../BenchAtlas
```

For the [cross-visit study](history.md), use a fresh private directory.
The first command checks the published report offline. The collector
verifies the fixture, then the two archives in sequence. It retains
individual recommendation lists and clocks locally. The recorded run
used one thread, macOS AArch64 and Rust 1.100.1 with the repository's
release profile.

```sh
python3 -B benchmarks/atlas_events/history.py
mkdir -p runs
python3 -B benchmarks/atlas_events/history.py --atlas "${BENCH_ATLAS:-../BenchAtlas}" \
  --collect runs/events-history --worker target/release/examples/atlas_events
python3 -B benchmarks/atlas_events/history.py --input runs/events-history/history.json
```

For the [paired cosine study](paired.md), use the same cosine-only
`main.rs` against both releases. The later history worker uses APIs
introduced after `7ed8b30`.

```sh
set -e
mkdir -p runs/events-old runs/events-new
git archive 7ed8b30 | tar -x -C runs/events-old
git archive 82c5d54 | tar -x -C runs/events-new
mkdir -p runs/events-old/benchmarks/atlas_events
cp runs/events-new/benchmarks/atlas_events/main.rs runs/events-old/benchmarks/atlas_events/
cat >> runs/events-old/Cargo.toml <<'EOF'

[[example]]
name = "atlas_events"
path = "benchmarks/atlas_events/main.rs"
EOF
for dir in runs/events-old runs/events-new; do
  cargo build --manifest-path "$dir/Cargo.toml" --no-default-features \
    --locked --release -j1 --target-dir "$dir/target" --example atlas_events
done
python3 benchmarks/atlas_events/paired.py \
  runs/events-old/target/release/examples/atlas_events runs/events-new/target/release/examples/atlas_events
```

Use a fresh output (`--out`), the same Cargo release profile on both sides,
and `--atlas` for another Bench Atlas checkout. The recorded pair used
isolated path-dependency builds with the standard Cargo release profile.

`--worker PATH` selects a standalone executable. The driver reads
`docs/datasets/{amazon,rocket}/metadata.json` under the supplied checkout,
checks archive bytes and SHA-256 under `data/raw/<dataset>/<revision>/`,
then streams decompression into memory. Obtain access separately under
each provider's terms. No downloads or extraction to disk.

* [McAuley Lab, Amazon Reviews 2023](https://amazon-reviews-2023.github.io/),
  [Hou et al., 2024](https://arxiv.org/abs/2403.03952).
  `amazon-2023-all-beauty/All_Beauty.jsonl.gz` is the complete category,
  not all 33 categories. Reviews are neither confirmed purchases nor
  necessarily positive feedback.
* [Retail Rocket, Ecommerce dataset on Kaggle](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset).
  `ecommerce-dataset/rocket.zip`: complete event stream only. The two
  time-varying property tables and category tree are not features.

## Evidence scope

`bounds_utc` gives first event, validation start, test start and exclusive
end. The fit combines `train` and `validation`. User and product keys must
be present. Cosine deduplicates fitted pairs. The transition index
counts each adjacent product change within a shopper's history.
`repeat_targets` counts distinct targets already observed for that user
strictly earlier, including earlier test history. `cold_user` means absent
at fit; such users can acquire known seeds later. `contains_unseen` includes
the *whole* group if any target is absent at fit. Slices overlap.

Python checks the entire popularity prefix and distinct pair count using a
separate set representation. It recomputes cosine rankings from user
intersections for up to 33 seeds spaced through the requested frequency
ordering, checks those lists and all fallbacks exactly, and validates length,
uniqueness and catalogue membership everywhere. A small fixture checks
ties, duplicates, isolation, fill, cold fallback and an impossible target
in both recall and ideal DCG. Only aggregate JSON is emitted.

The recorded runs use Apple M5 Pro, macOS 26.4.1, rustc 1.100.1, standalone
offline release `-j2` (isolated manifest, root dependency without default
features, lockfile versions, standard Cargo release profile). One Rust
thread per dataset. Two tmux jobs launched together on a shared machine;
timings describe that load, not isolated service capacity. Each build
starts with decoded pairs. Native build includes the entire popularity
build, CSR and inversion; session setup is outside both clocks. Each request
copies the control prefix, then separately generates a native list into a
reused buffer. Timers exclude transport, seed preparation and metrics.
`known_seed_request_ns` isolates actual searches. Nanosecond-scale copies
are near clock resolution. Five builds give the same order statistic for
p95 and p99. One replay, no confidence intervals or speedup claims.

Storage is logical bytes: control top K; native also retains CSR, inverted
index and one session budget. Excludes containers, allocator overhead,
raw pairs, query buffers and ID maps. RSS peaks cover each entire process
separately (including input and verification where applicable), not a
synchronized sum. Worker wall time includes binary pipe I/O and all builds.
No fitted model or per-request data is persisted.
