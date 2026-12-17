# Search only available titles

**Choose the best ten a reader can open.** If you find the ten highest
scores first and then remove unavailable titles, a good match at rank
eleven never gets a chance. In one news archive, the shortcut left
**15,468 empty lists**. Ranking available titles first cut that to **157**.

<img class="tr-cover" src="assets/story-filter.webp" width="1200" height="400" alt="A bird picks a lighthouse card from a tray with three choices: the lighthouse, a market and a ferry.">

## Try it with three cards

The [Harbor catalog](story-search.md#try-three-queries) has six headlines.
Suppose a reader can open only **1, 3 and 4**. Keep the original row
numbers in a CSV with one column called `index`, in increasing order:

```csv
{{#include ../examples/harbor/available.csv}}
```

Run this from the repository root with a fresh output path:

```sh
cargo tabrivet text search examples/harbor/catalog.csv --query examples/harbor/queries.csv --text title --within examples/harbor/available.csv --top-k 2 -o runs/three-cards.csv
```

For **Harbor lighthouse**, the original pair was **0, 1**. Removing 0
leaves only *Lighthouse tours*. Look at the second result in the new
CSV: **3**, *Harbor market moves indoors*, also contains *Harbor*.
The *Ferry* query gets one result and *Orchard* gets none. A full
list still requires enough titles with a positive score.

Use the same `--within` option with a [saved index](story-search.md#search-only-available-titles).
For a different list per request, borrow the IDs in Rust:

```rust,ignore
{{#include ../examples/story_search.rs:within}}
```

Run `cargo run --locked --no-default-features --example story_search`
to try both BM25 and TF-IDF. An empty list means nothing is available.
If only a few titles are unavailable, `search_excluding` takes those
IDs instead.

## Fill the empty places

Here are four examples from a much larger news archive. Each is the
first query in file order where the shortcut misses the story and
filling more places finds it. The numbers are catalog IDs.

<div class="tr-response" data-replacements role="group" aria-label="Recover related news titles by filling the places left by a filter" hidden>
<template><!--
{{#include ../design/story-replacements.json}}
--></template>
</div>

**July–August · 1 in 16 · Query 5.** Only ID **6944** survives the
original ten. It moves from seventh to first, but covers a different
story. Choose **Fill to 7**, then **Fill to 8**. The eighth title,
ID **16**, covers the same story. There are two possible hits, so
recall rises from zero to **½**. Neither of the last two titles adds a hit.

**June · Query 1.** Neither filter keeps any of the original ten.
With one title in 256 available, ID **0** is the first match. With one
in 16, five other titles come before it. The score of ID 0 stays the
same: the index always uses word frequencies from the complete catalog.

## How many stories did we find?

We used the [same two news archives](story-search.md#find-the-same-story)
from Fabio Gasparetti’s [UCI News Aggregator](https://doi.org/10.24432/C5F61C)
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). After preparation,
June 2014 had **67,257** titles and July–August had **80,508**. We kept
every fifth title as a query and used the rest as that window’s catalog.
The search saw only the titles. A hit means the story IDs match.

We used the earlier validation choice, **BM25** with `k1 = 1.2`, `b = 0.75`.
For **1 in 256**, only catalog IDs 0, 256, 512, … were available.
For **1 in 16**, we used multiples of 16 starting at zero. These are synthetic lists.
They let us repeat the comparison without knowing what any reader
could actually open. The archives can include titles newer than the query.

* **Shortcut** keeps the available results from the original ten and
  closes gaps. **Exact** takes the first ten available positive results
  in the same order, breaking ties by smaller ID.
* **Hit rate@10 ↑** counts the fraction of queries with at least one hit.
  **Recall@10 ↑** measures the share of all available related titles found.
  **NDCG@10 ↑** gives more credit for [earlier hits](story-search.md#find-the-same-story).
  Higher is better for all three.
* We average over queries with at least one available related title.
  An empty answer scores zero. **Skipped** queries have no possible hit.
  **Better**, **Tied** and **Worse** compare Exact to Shortcut on NDCG@10.

{{#include ../design/story-filter-queries.md}}

For July–August with **252** titles available, **5,516** queries could
have found a related title. The shortcut found at least one for **6.69%**
of those queries. Exact did so for **78.88%**. The remaining **10,585**
queries still count toward list lengths, time and memory.

<div class="tr-figures">
<img src="assets/benchmark-filter-ndcg.svg" loading="lazy" alt="NDCG@10 ↑ rose in all four cases. With 252 titles available it rose from 0.0668 to 0.6486.">
<img src="assets/benchmark-filter-recall.svg" loading="lazy" alt="Recall@10 ↑ rose from 0.0667 to 0.7887 with 252 titles and from 0.1063 to 0.5328 with 4,026 titles.">
</div>

**Matches** counts all returned titles, including unrelated ones.
**Empty ↓** counts queries with no results, **Full** those with ten.

{{#include ../design/story-filter-scores.md}}

Why no losses on NDCG? Every title the shortcut keeps stays at the
same rank in the exact list. Extra hits can only add credit, and
both lists use the same ideal score. The [prefix proof](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/proofs/Within.lean)
requires a fixed ranking. Rebuilding the index on a subset could change it.
The same rule holds for [a dense cosine search](dense-filter.md#find-the-bag).
With [two searches that vote](hybrid-stock.md#try-three-products),
even the winner can change when you remove a product.

**More titles can lower precision.** With one in 16 titles available,
mean precision@10 ↑ fell from **0.2971 to 0.2656** in June and from
**0.2940 to 0.2541** in July–August.
Precision divides hits by the number actually shown, with zero for an
empty answer. An extra unrelated title can lower this score. Higher
precision is better.

## Which list should I pass?

**Pass the available IDs for these four lists.** With 252 titles
available in July–August, the median warm query took **9.39 µs** with
Within and **86.23 µs** with Exclude. Within handled **106,658**
queries per second versus **11,597**. Even the slower calls improved:
p99 fell from **175.02 to 21.10 µs**.

We timed **two ways to get the exact answer**. Both returned identical
IDs in the same order, with identical `f32` scores, across **59,104**
query and availability combinations. We measured the shortcut only for
quality because it answers a different question.

* **Exclude**: `search_excluding` takes the unavailable IDs. With 252
  available titles out of 64,407, that means **64,155 IDs** per call.
* **Within**: `search_within` takes the **252 available IDs**. It checks
  each ID, then accumulates scores only for those candidates.

<div class="tr-response" data-filter-costs role="group" aria-label="Compare two exact searches by query speed, process time and peak RAM" hidden>
<template><!--
{{#include ../design/story-filter.json}}
--></template>
</div>

**Warm time ↓** divides a complete pass by the number of queries.
**Throughput ↑** counts queries per second. For each measure we show
the median of six processes per method. **Paired Δ** takes *Within
minus Exclude* in each round before taking the median. Subtracting
the two medians can give a different result. **Change** divides the
paired difference by the Exclude median.

{{#include ../design/story-filter-warm.md}}

Within was faster in **all 24 warm pairs**. In July–August, the paired
savings were **89.2%** with 252 titles available and **71.7%** with
4,026. In June, they were **87.2%** with 211 and **70.2%** with 3,363.

<div class="tr-figures">
<img src="assets/benchmark-filter-warm.svg" loading="lazy" alt="Warm time per query ↓ in microseconds for both exact searches. The table above reports nanoseconds.">
<img src="assets/benchmark-filter-p99.svg" loading="lazy" alt="Query p99 ↓ in microseconds on the separate latency clock. The table below gives all three percentiles.">
</div>

**Passed?** requires at least five faster warm runs out of six, at
least 10% paired warm savings, at most a 5% paired p99 increase and at
most 1 MiB paired peak RAM increase with every peak recorded. These
[rules](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/7ad8eef/benchmarks/story-filter-protocol.md)
apply to each case separately. Neither list length predicts where the
crossover will be for a different catalog.

We used one CPU caller on an Apple M5 Pro, macOS 26.4.1, Rust 1.100.1,
in release mode with training disabled. We discarded an earlier run
that overlapped with builds. The replacement run checked for other
builds before each pair and after each side. We kept the first clear
pair in every slot, continuing after a break between archives. Short
jobs between checks can still affect timings. Compare the two methods
within a row. The two archives were timed in different sessions.

<details>
<summary>Latency, index load, session setup and first call ↓</summary>

**p99** is the time by which at least 99% of queries in one pass
finished, measured in a separate process. We report the median of the
six such values. **Load** includes reading and verifying the index.
**Setup** includes creating and hashing the ID list. **First call**
uses the first query before the full verification pass.

{{#include ../design/story-filter-latency.md}}

{{#include ../design/story-filter-startup.md}}

</details>

## What stays in memory?

One shared index holds the full vocabulary and postings. Each caller
supplies a sorted slice of four-byte IDs and reuses a session. With
252 available titles the slice took **1,008 bytes**. The Within session
retained **18,440 bytes**, compared with **520,204** for Exclude.
Use `session.buffer_bytes()` to measure the capacity after a request.
It includes buffers retained from earlier calls, so these measurements
use separate sessions.

<div class="tr-figures">
<img src="assets/benchmark-filter-buffers.svg" loading="lazy" alt="Retained session capacity ↓. Within used 15 to 48 KiB across the four cases, excluding the ID list.">
<img src="assets/benchmark-filter-ram.svg" loading="lazy" alt="Peak process RAM ↓ in MiB. The process includes the shared index, queries and verification. Exact bytes follow.">
</div>

Each arrow reads **Exclude → Within**. The index and ID columns count
logical bytes. Session capacity excludes allocator overhead. **Exit
peak** is the highest resident memory of the whole process through exit.
It includes all query strings and the checks. **Wall** includes startup,
loading, first search, verification, one timed pass and exit.

{{#include ../design/story-filter-bytes.md}}

{{#include ../design/story-filter-process.md}}

With 252 titles available, median wall time fell from **2,790.99 to
316.79 ms**. Peak RAM fell from **10.539 to 9.836 MiB**. The index
itself still took **5,755,980 bytes**. Smaller sessions helped, but
peak RAM did not fall in every pair: it rose by **64 KiB** in one
June run and **352 KiB** in one July–August run.

## Replay the comparison

Run the saved comparison offline, including the empty lists and all
six pairs. Use `--json` for per-round clocks, exact bytes, score
digests, example IDs and the other ranking metrics.

```sh
cargo xtask story-filter --archive
cargo xtask story-filter --archive --json
```

To collect new results on a quiet Unix host:

```sh
cargo xtask news data/headlines --include-test
cargo xtask story-filter --news data/headlines/news --guard-builds
```

Skip the first command if you already prepared those files. The build
guard uses `ps` between calls to the process supervisor. On other hosts
omit `--guard-builds` and arrange a quiet run. See the [data, clock
boundaries, build checks and independent audit](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#search-only-available-titles).
