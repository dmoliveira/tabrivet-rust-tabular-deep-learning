# Compare three Rust BM25 engines

What changes if you keep the headlines, search words and BM25 settings
but switch libraries? We asked **TabRivet**, **Tantivy 0.27.0** and
the **`bm25` 2.3.2 crate** to find other articles about the same event.

<img class="tr-cover" src="assets/story-engines.webp" width="1200" height="400" alt="A bird looks at three stacks of news cards. Each shows the same orange ferry from a different angle.">

**All three averaged 0.596 NDCG@10 ↑** to three decimal places on the
July–August archive. The lists sometimes differed even when the score
for the query stayed the same. On this machine, **TabRivet took the
least time** to build an index and export 256 searches. **Tantivy used
the least peak RAM**. [Compare the costs](#compare-time-and-memory).

## Follow one title

In July–August, query **3,733** has 155 related titles in the catalog.
All three engines found three of them. Watch the last hit, **ID 14936**.
It moved up one place in `bm25`. Choose **3859** to see the title
that traded places with it.

<div class="tr-response" data-engine-ranks role="group" aria-label="Follow a catalog ID through three top-ten lists and compare its rank and score" hidden>
<template><!--
{{#include ../design/story-engines-ranks.json}}
--></template>
</div>

| Engine | Rank 9 · ID and score | Rank 10 · ID and score | Query NDCG@10 ↑ |
| --- | --- | --- | ---: |
| TabRivet | 3859 · 18.28279 | **14936** · 18.28279 | 0.271914 |
| Tantivy | 3859 · 18.282791 | **14936** · 18.282791 | 0.271914 |
| `bm25` | **14936** · 18.282791 | 3859 · 18.28279 | 0.274548 |

All three put the smaller ID first **on a tie**. TabRivet and Tantivy
each saw a tie. In `bm25`, the two scores were adjacent numbers in
32-bit floating point. Printing six significant digits would have
hidden the difference. A hit at rank nine earns slightly more credit
than a hit at ten. This was the **only** query where `bm25` and
TabRivet differed in NDCG@10 across both archives.

Try **Tantivy better**. In July–August, title 2238 moves from fourth
to third. Try **Tantivy worse**: title 199 slips from second to third.
Each example is the first eligible query with that outcome compared
with TabRivet. The menu skips outcomes that never occurred.

## How often did the lists differ?

We used two static archives from Fabio Gasparetti’s
[UCI News Aggregator](https://doi.org/10.24432/C5F61C)
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
The [preparation](news.md) starts with 422,937 headlines. It removes
duplicates and filters out stories and close copies from earlier periods.
In each 2014 archive, every fifth title became a query. The other
titles formed that archive’s catalog. A result can be newer than its query.

{{#include ../design/story-engines-scope.md}}

Only the title goes into the search. Each engine uses each distinct
query word once, with `k1 = 1.2` and `b = 0.75`. We kept up to ten
positive scores. The engines use different arithmetic for
[the BM25 calculation](story-search.md#how-the-scores-work).
Even adding the same numbers in a different order can change a close call.

Compare each row below with **TabRivet** on **all queries**. In July–August:

* `bm25` returned the same set of IDs every time. It changed the order
  in **7** lists.
* Tantivy differed on **1,774** lists. In **375**, at least one ID
  changed. The other **1,399** contained the same IDs in a different order.
* All three returned an empty list for one query. That counts as the
  same set and order, but there is no first ID.

{{#include ../design/story-engines-agreement.md}}

The last three columns count **positions**, not queries. For example,
TabRivet and `bm25` put the same ID at **160,970** positions on test.
At **105,437** of those positions, every bit of the score matched too.
An equal list of IDs is a weaker condition than an equal CSV.

## Did readers get a relevant title?

A hit is a title with the same story ID as the query. This is a way
to check relevance without click data. **NDCG@10 ↑** rewards earlier
hits. **Hit rate@10 ↑** asks only whether there was at least one.
Tantivy found a hit for **14,806** test queries, two more than the
other engines, even though its mean NDCG was slightly lower.

<div class="tr-figures">
<img src="assets/benchmark-engines-ndcg.svg" loading="lazy" alt="Mean NDCG@10 ↑ on a zero to one scale. All three engines scored about 0.598 in June and 0.596 in July–August.">
<img src="assets/benchmark-engines-changed.svg" loading="lazy" alt="Compared with TabRivet, Tantivy changed 1,550 ordered lists in June and 1,774 in July–August. The bm25 crate changed one and seven.">
</div>

We skipped one query in each window for quality because its story
had no catalog entry. An eligible query with no results scores zero.
**Equal-story** gives each story one vote after averaging its queries.
**Matches** counts all results exported, including unrelated titles.
A **full list** has ten results.

{{#include ../design/story-engines-scores.md}}

**Better, tied and worse** compare the other engine with TabRivet on
each eligible query, before rounding. **Δ** is the other engine’s mean
minus TabRivet’s. We show extra digits to explain the swaps. Headlines
in one story are related and these archives have been studied before.
The small differences give little reason to choose one engine on quality.

{{#include ../design/story-engines-outcomes.md}}

<details>
<summary>Compare seven measures at 1, 3, 5 and 10 results ↑</summary>

**Precision** divides hits by the number shown. **Recall** divides by
all related titles in the catalog. **MRR** rewards the first hit.
[**MAP**](rank-map.md) averages precision at the hit positions using
the smaller of the cutoff and the total number of related titles as
the denominator. **MAP all** always uses the total. Higher is better
for all seven measures.

{{#include ../design/story-engines-cutoffs.md}}

</details>

## Compare time and memory

Each fresh process read the **full catalog**, built one index and
exported answers for the **same 256 queries** spread across the archive.
The quality results above use all queries. These smaller timing runs
measure a batch job, including CSV work. For a service with a ready
index, see [warm searches](story-filter.md#which-list-should-i-pass).
To plan a TabRivet build, [check the index size and peak RAM](story-build.md#choose-a-limit).

* **Build** includes reading both input files, indexing and setting
  up a caller. **Search + CSV** includes preparing queries, ranking
  and writing and flushing the results.
* **Operation** adds those two times in each process. **Wall** also
  includes startup and exit. **Peak RAM** is the highest resident
  memory of the whole process through exit. 1 MiB = 1,048,576 bytes.
* **↓ Lower is better** for each cost. Each column gives the median of
  six fresh processes, so the displayed parts may not sum to the total.

{{#include ../design/story-engines-costs.md}}

<div class="tr-figures">
<img src="assets/benchmark-engines-total.svg" loading="lazy" alt="Operation time ↓ for the July–August batch: 75.38 ms with TabRivet, 107.97 with Tantivy and 946.41 with bm25.">
<img src="assets/benchmark-engines-ram.svg" loading="lazy" alt="Peak RAM ↓ was lowest for Tantivy in both archives. On test it used 23.914 MiB, TabRivet 25.836 and bm25 37.898.">
</div>

Select **Round 3** to see the order: `bm25` ran first, then TabRivet,
then Tantivy. Switch from **Operation** to **Peak RAM**. On test,
TabRivet finished sooner than Tantivy in all six rounds and used more
RAM in all six. The median paired differences were **−32.862 ms**
and **+1.945 MiB**.

<div class="tr-response" data-engine-costs role="group" aria-label="Compare three search engines by process order, batch time and peak RAM" hidden>
<template><!--
{{#include ../design/story-engines-costs.json}}
--></template>
</div>

**Where did the time go?** In July–August the median search and export
took **9.70 ms** for TabRivet, **15.02 ms** for Tantivy and **853.08 ms**
for `bm25`. The `bm25` adapter gets all matches from the crate’s scorer
and resolves ties before keeping ten. Tantivy asks for the best ten
directly. TabRivet reuses a [sparse search session](story-search.md#reuse-the-index-in-rust).
We measured the whole step, so these numbers cannot isolate the cost
of any one choice.

<div class="tr-figures">
<img src="assets/benchmark-engines-build.svg" loading="lazy" alt="Load and build time ↓ on test: 65.51 ms with TabRivet, 92.97 with Tantivy and 91.50 with bm25.">
<img src="assets/benchmark-engines-query.svg" loading="lazy" alt="Search and CSV time ↓ was lower than build time for TabRivet and Tantivy. The bm25 crate spent most of its time on search and export.">
</div>

<details>
<summary>Paired changes and strict wins for all costs ↓</summary>

For costs, subtract the other engine from TabRivet **within each round**,
then take the median. Negative means TabRivet used less. The last column
counts rounds with a strictly lower value. The same TabRivet process
appears in both comparisons for that round.

{{#include ../design/story-engines-paired.md}}

</details>

One Apple M5 Pro, one CPU caller and one release executable for all
three libraries. We discarded one warm-up per engine and ran the six
possible orders. These results describe the adapters and batch size
tested here. They do not measure concurrent requests or index updates.

## Try six headlines

Start with the [Harbor example](story-search.md#try-three-queries).
Run from the repository root with a new output filename. The benchmark
package has its own lockfile. Only this package needs the external engines.

```sh
cargo run --locked --release --manifest-path benchmarks/engines/Cargo.toml -- quality tantivy examples/harbor/catalog.csv examples/harbor/queries.csv harbor-tantivy.csv
```

Change `tantivy` to `tabrivet` or `bm25` and change the filename too.
All three exports have six rows: four matches for *Harbor lighthouse*,
two for *Ferry* and none for *Orchard*. Look at the two ferry scores.
They tie within each engine, even though the last digit can differ
across engines.

## Replay the news comparison

With the usual Rust dependencies cached, replay the published lists
and clocks offline. The second command includes each example, all
four cutoffs, the exact process order and both sets of paired changes.

```sh
cargo xtask story-engines --archive
cargo xtask story-engines --archive --json
```

For a fresh run, see the [commands and numerical checks](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#three-rust-bm25-engines)
and the [protocol fixed before building the adapters](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/b70a82e/benchmarks/story-engines-protocol.md).
