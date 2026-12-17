# Recommend what is in stock

Suppose the first product a shopper would see just sold out. Should the
next product move up one place? That works for a [fixed list of
headlines](story-filter.md#fill-the-empty-places) or a [single cosine
search](dense-filter.md#find-the-bag). When two searches
vote, a product that was **outside** the final list can become the
new winner.

On 2,877 products, voting only on available items raised **recall@50 ↑
from 1.90% to 4.15%**. It also returned almost four times as many
suggestions. For a page with just ten places, [the result was less
clear](#which-purchases-count).

<img class="tr-cover" src="assets/hybrid-stock.webp" width="1200" height="400" alt="An orange bird holds a mug card. There are two mugs on the shelf, but only a chalk outline where a jug used to be.">

## Try three products

The descriptions favor **0, 1, 2**, in that order. The products bought
by similar shoppers favor **2, 0, 1**. Keep two per list. Each search
gives its first choice `1/61` and its second choice `1/62`.

| When does product 0 leave? | Text votes for | Buyers vote for | Result |
| --- | --- | --- | --- |
| Always available | 0, 1 | 2, 0 | **0**, 2 |
| After the vote | 0, 1 | 2, 0 | **2** |
| Before both votes | 1, 2 | 2, 1 | **1**, 2 |

In the last row each product gets one first and one second place.
Product **1** wins the tie because it has the smaller ID. This is why
filtering a fused list and asking for the next few products can give
different answers from ranking only the available products.

## Change the shopping list

Try this offline with the bundled 128 products. Restrict suggestions
to eight product IDs and hide anything already purchased:

```sh
cargo run --locked --no-default-features --example hybrid_query -- --shopper 0 --within 0,4,8,12,16,20,24,28 --exclude-seen
```

The **Count** row starts with **4**, a lunch bag, followed by **28**
and **12**. Remove `4` from the command and run it again. Product
**8**, a shopping bag, enters the top three. The harmonica (**28**)
moves up to first and its vote rises from **0.03200 to 0.03252**.
A sold-out product can still tell us what the shopper likes. We keep
all earlier purchases in both searches.

The [Rust example](features.md#recommend-only-available-products) also
shows how to change just the text query or just the purchase weights.
For a service, borrow a different list of available IDs on each call:

```rust,ignore
use tabrivet::matrix::HybridQuery;

let index = index.exclude_seen();
let mut session = index.session();
let query = HybridQuery::new(history);
let ids = &[0, 4, 8, 12, 16, 20, 24, 28];
let ranked = session.search_within(query.row(0)?, ids, 50)?;
for (product, score) in ranked.iter().take(10) {
    println!("{product}: {score:.5}");
}
```

The **50** affects both searches and the final vote. To display just
ten items, take the first ten after voting. Use `index.search_within`
for a batch or `index.search_each_within` to stream ranked lists in
shopper order. Both apply one sorted ID list to the entire batch.

## Follow a buyer

For the comparison below we used **every fourth product**, starting
with product 0. The two catalogs overlap, but each has its own IDs.
The stock lists are synthetic. The data records sales, not whether
something was on the shelf.

* **After** keeps up to 50 unseen products from each search, takes
  the top 50 by combined vote, then drops unavailable IDs.
* **Within** gives only available, unseen products a place in either
  top 50. Both searches vote using those new ranks.

<div class="tr-response" data-stock-examples role="group" aria-label="Compare two recommendation lists against a buyer’s later purchases" hidden>
<template><!--
{{#include ../design/hybrid-stock-examples.json}}
--></template>
</div>

Choose **Better**, **Tied** or **Worse** to see the first buyer by
local ID with that outcome on NDCG@10. **Show first** shortens the
view of the same two recommendations. It never reruns a smaller search.
The bars average over **all returning buyers** in the selected window.

Try **Oct–Nov · 2,877**:

* **Better · Shopper 15.** After has no hits in its 12 suggestions.
  Within finds an oven glove (**352**) at rank seven and a trinket
  box (**408**) at rank 25. Switch from five to ten to see the glove.
  Both hits count toward recall@50, but only the glove earns NDCG@10.
* **Worse · Shopper 1.** After puts a metal sign (**836**) third.
  Within moves it to rank 14 and puts the oven glove sixth. At ten,
  the earlier hit wins. At fifty, Within has two hits to After’s one.
* **Tied · Shopper 3.** Neither finds a purchase in the first ten.
  Within finds a doll (**1556**) at rank 38.

## Which purchases count?

We used D. Chen’s [UCI Online Retail](https://doi.org/10.24432/C5BW33)
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). We kept
product descriptions known before April 2011, and counted the days
each shopper purchased each product. The small catalog has **79,150**
shopper–product–day records, the full one **302,614**.

We used earlier purchases by shoppers with **even** IDs to connect
each product to up to ten others with [shared buyers](related.md).
Shoppers with **odd** IDs supplied the queries. They had shopped
before the cutoff but contributed no links. We paired the same
graph with the same [TF-IDF descriptions](hybrid.md) for both methods.
We rehearsed on August–September and evaluated on October–November
2011, rebuilding the graph from earlier purchases at each cutoff.

Each distinct product a shopper bought in the following 61 days counts
once, even a repeat or a product we marked unavailable. Only the
available, previously unseen purchases can be hits. For example, if a
buyer bought five products and only one was available and new to them,
finding it earns **1/5 recall**, even at the top of the list.

{{#include ../design/hybrid-stock-scope.md}}

For shopper 15, just **two of 29** later purchases were available
and new. Within found both. That still gives **2/29 recall**, because
the rest were also purchases. Across the 854 buyers in that window,
**3,553 of 23,285** purchases were available and new.

**NDCG@10 ↑** rewards early hits. **Recall@50 ↑** is the fraction of
later purchases in the list. Higher is better. A buyer who receives an
empty list scores zero. We report the average over buyers, with **Δ**
equal to Within minus After. Each of the 10,000 draws for the 95%
intervals resamples the same buyers for both methods. The intervals
describe variation across buyers within one window and catalog.

**Did the first ten get better?** In our main comparison, 2,877 products
in October–November, 118 buyers gained, 90 lost and 646 tied.
Mean NDCG@10 rose from **0.046371 to 0.048211**, but the 95% interval
for the change runs from **−0.000840 to +0.004448**. It includes zero,
so we can’t conclude that Within improved the top ten. The earlier
August–September result was more favorable.

<div class="tr-figures">
<img src="assets/benchmark-stock-ndcg.svg" loading="lazy" alt="Mean buyer NDCG@10 ↑ by window and catalog. The table gives both scores, the paired difference and its interval.">
<img src="assets/benchmark-stock-recall.svg" loading="lazy" alt="Mean buyer recall@50 ↑ for After and Within on the same four groups. Each buyer’s denominator includes every later purchase.">
</div>

{{#include ../design/hybrid-stock-scores.md}}

**Who saw a recommendation?** Here we include every incoming shopper,
even those who never returned. Each pair reads **After → Within**.
Displayed counts every suggestion, while distinct products count each
ID once across all lists. Short lists have fewer than 50 suggestions,
including empty lists. With only 32 products available, even a perfect
match cannot fill 50 places.

{{#include ../design/hybrid-stock-lists.md}}

With 720 products available in October–November, After averaged
**12.5 suggestions** per shopper. Within averaged **49.4**.
Only **40 of 1,801** Within lists fell short of fifty. That difference
in length matters when interpreting the gain in recall.

## Give both lists the same space

We did this extra check after seeing the results. For each buyer, take
the shorter list’s length and display that many items from both lists.
Keep the same votes and count all purchases as before.

For shopper 15 this means **12 places**. Within still finds the glove,
but the trinket box at rank 25 no longer counts. With equal space,
mean recall ↑ across the 854 buyers was **1.90% → 1.98%**. Most of
the original gain came from the extra places. On 128 products in
October–November, recall even fell slightly.

{{#include ../design/hybrid-stock-matched.md}}

## Time and memory per caller

With **32** available products, Within was faster in all six rounds.
With **720**, it was slower in all six: **11.18 → 15.00 µs** per shopper
and **23.37 → 30.98 µs** at p99. On that larger catalog, each caller
retained **36,324 → 23,104 bytes**. Peak process RAM stayed close:
**16.555 → 16.539 MiB**.

These methods return **different lists**. The times include looking up
one history, scoring both sources, voting, applying the stock rule and
writing the results to a reusable buffer. We timed ten passes over
each October group, using separate processes for throughput and latency.

<div class="tr-response" data-stock-costs role="group" aria-label="Explore six rounds of recommendation times and memory" hidden>
<template><!--
{{#include ../design/hybrid-stock-costs.json}}
--></template>
</div>

Each entry reads **After → Within**. We report medians of six processes
per side. For the paired change, subtract After from Within in each
round before taking the median. **Faster** counts strict wins.
We used one CPU caller on an Apple M5 Pro, macOS 26.4.1, Rust 1.100.1.

{{#include ../design/hybrid-stock-warm.md}}

<div class="tr-figures">
<img src="assets/benchmark-stock-warm.svg" loading="lazy" alt="Warm time per shopper ↓ in microseconds. The table above gives nanoseconds and throughput.">
<img src="assets/benchmark-stock-p99.svg" loading="lazy" alt="Shopper p99 ↓ in microseconds, measured separately from throughput on both catalogs.">
</div>

**p99 ↓** is the time by which at least 99% of calls in a process finished.
Load includes reading the CSVs and building the graph and text index.
Setup includes the session, IDs and output buffer. Each process also
makes one first call and checks a full pass before timing.

{{#include ../design/hybrid-stock-latency.md}}

{{#include ../design/hybrid-stock-startup.md}}

The **index** and **ID list** can be shared. Each **caller** retains
its own session and space for 50 output pairs. Those capacities exclude
allocator overhead. **Wall time ↓** and **peak RAM ↓** cover the whole
throughput process through exit, including inputs and verification.

<div class="tr-figures">
<img src="assets/benchmark-stock-buffers.svg" loading="lazy" alt="Caller capacity ↓ in KiB, excluding the index and the available IDs. Exact byte counts follow.">
<img src="assets/benchmark-stock-ram.svg" loading="lazy" alt="Peak process RAM ↓ in MiB on the two October workloads. The tables give bytes, paired differences and strict wins.">
</div>

{{#include ../design/hybrid-stock-bytes.md}}

{{#include ../design/hybrid-stock-process.md}}

## Replay offline

```sh
cargo xtask hybrid-stock --archive
cargo xtask hybrid-stock --archive --json
```

For a fresh run, prepare the full catalog, then collect on a quiet
Unix host. Omit `--guard-builds` on systems without Unix `ps`.

```sh
cargo xtask retail --all-items
cargo xtask hybrid-stock --full data/shopping/retail-full --guard-builds
```

Pass the directory that the command prints to `--archive` to check
your own run. The replay verifies the original shopper histories,
later purchases, product order, score bits and timing records.

See the [data, frozen rules, reference calculation and timings](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#recommend-what-is-in-stock).
