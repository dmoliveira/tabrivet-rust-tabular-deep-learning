# Should both searches favor recent purchases?

**Start with purchase counts.** Giving recent purchases more weight in
both searches improved the top ten for **445 buyers** and made it worse
for **445 others**. Changing only the text search found more purchases
in the top 50 on the larger catalog, but fewer on the smaller one.

<img class="tr-cover" src="assets/hybrid-age.webp" width="1200" height="400" alt="A dotted line from a coffee cup and a curved line from a teapot lead to the same shopping basket.">

Imagine someone who buys coffee every month and just started buying
tea. One search looks for **similar descriptions**. The other looks for
products with **buyers in common**. You can give tea a louder vote in
one search while keeping every purchase day equal in the other.

## Change one search

Start with **2,877 products** and **All** shoppers. Select **Text** and
**Recall@50**. Then switch to **128 products**. Which kind of purchase
accounts for most of the change?

<div class="tr-response" data-purchase-age="hybrid" hidden>
<template><!--
{{#include ../design/hybrid-age.json}}
--></template>
</div>

**Recall@50 ↑** is the share of each buyer’s purchases found in the first
50 suggestions, averaged over buyers. With **Text**, it rose from
**30.35% to 31.23%** on the larger catalog. We found **203 more repeats**
and **one fewer first-time purchase**. On the smaller catalog, recall fell
from **73.24% to 72.52%**. We lost 60 repeat and 11 first-time hits.

**NDCG@10 ↑** rewards putting purchases near the front. A better top 50
needn’t mean a better first page. For **Both**, the 445 gains and 445
losses differed in size. Another 816 buyers tied. The mean slipped from
**0.26092 to 0.26039**, with a 95% interval for the change that includes
zero.

Try **Incoming**. These shoppers have purchase histories, but none helped
build the links between products. On 2,877 products, **Text** still raised
recall, from 29.75% to 30.65%. Its average top-ten score fell slightly.

## What changes in the query?

Count each distinct day a shopper bought an item once. Under the recent
rule, a purchase 60 days ago counts as ½ and one 120 days ago as ¼.
Add those weights for each product. The two searches always run.

| Rule | Similar descriptions | Shared buyers |
| --- | --- | --- |
| Count | Count days | Count days |
| Both | Favor recent days | Favor recent days |
| Text | Favor recent days | Count days |
| Buyers | Count days | Favor recent days |

The descriptions and links stay fixed. Each search returns up to 50
products. We [combine their ranks](hybrid.md#why-the-teapot-wins)
and keep up to 50. A past purchase can reappear. The separate
[repeat-bonus study](decay.md) adds points directly to past purchases;
here we change which products the two searches find and where they rank.

Try the **August–September** example on the bundled 128 products:

```sh
cargo run --locked --release --no-default-features --example hybrid_query -- --shopper 0
```

For shopper 0, **Count** puts three alarm clocks first: pink, red and
green. With **Both**, the green teacup and saucer moves into second
place. With **Text**, the three clocks stay put. Try `--half-life-days 30`.

```rust,ignore
let count = HybridQuery::new(past.history());
let text_only = count.with_content(&recent);
let mut session = index.session();
let hits = session.search_with(text_only.row(i)?, 50)?;
```

The [Rust example](features.md#different-signals-for-text-and-buyers)
builds the index once. The query borrows the history and the recent
weights. `with_behavior` changes the shared-buyer search instead.
If some items sell out, [restrict both searches before they vote](hybrid-stock.md#try-three-products)
while keeping the complete purchase history.

## Compare the same buyers

These results use **October–November 2011** on [UCI Online Retail](retail.md).
Each dot shows the average change from Count. The line spans a 95%
interval. Right of zero is better. The row labels are catalog sizes;
recall is a fraction, so +0.01 means one percentage point.

<div class="tr-figures">
<img src="assets/benchmark-hybrid-age-both.svg" alt="Both minus Count ↑. With 2,877 products the intervals for NDCG at 10 and recall at 50 cross zero. With 128 products both intervals are below zero.">
<img src="assets/benchmark-hybrid-age-text.svg" alt="Text minus Count ↑. The NDCG intervals cross zero. Recall changes by +0.00882 on 2,877 products and −0.00720 on 128. Neither recall interval crosses zero.">
</div>

We chose **Both versus Count** on the larger catalog as the main test
before scoring this period. We required a gain of at least 0.003 in
NDCG@10, a positive lower bound and an improvement for incoming shoppers.
All three checks failed. Fewer buyers got a first-time hit in the top ten:
**50 gained one or more and 54 lost their last one**, taking the total
from 280 to 276. Only the recall check passed. Text and Buyers help
explain what happened; they need a fresh test before changing the default.

<details>
<summary>Who was scored? Shoppers, buyers and purchases</summary>

| Products | Shoppers | Built links | Queried | Bought again | No purchase | Buyer–product pairs |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 2,877 | All | 3,602 | 3,602 | 1,706 | 1,896 | 47,453 |
| 2,877 | Incoming | 1,801 | 1,801 | 854 | 947 | 23,285 |
| 128 | All | 3,351 | 3,351 | 1,521 | 1,830 | 11,327 |
| 128 | Incoming | 1,676 | 1,675 | 724 | 951 | 5,343 |

**All** uses everyone with an earlier purchase to build links and make
queries. **Incoming** builds links on even shopper IDs and queries odd
IDs. The two groups overlap, as do the catalogs. Count every distinct
product bought in the next 61 days, including products missing from every
list. Buyers with zero matches still count. People who bought nothing in
that catalog contribute to coverage, time and RAM.

</details>

<details>
<summary>All four rules · scores, repeat hits and first-time hits</summary>

{{#include ../design/hybrid-age-scores.md}}

A new hit is a purchase the shopper hadn’t made before October in these
records. Several hits can belong to one buyer.

</details>

<details>
<summary>Changes from Count · intervals, wins, ties and losses</summary>

{{#include ../design/hybrid-age-pairs.md}}

Each buyer counts once. We resampled buyers in pairs 10,000 times, keeping
the same months and graph. Differences within 10⁻¹² count as ties. The
intervals describe each comparison separately. The purchases were recorded
before these lists were made, so the study measures prediction, not the
effect of showing a recommendation.

</details>

<details>
<summary>Both versus Count · how long since the last purchase?</summary>

With 2,877 products, recall improved by **1.43 percentage points** for
buyers active in the last 30 days. It fell by **0.59 points** for buyers
with a longer gap. We used the same rule for everyone.

{{#include ../design/hybrid-age-gaps.md}}

</details>

<details>
<summary>How many buyers gained or lost their only first-time matches?</summary>

Gained means going from no first-time hits to at least one. Lost means
going from one or more to zero. The last two columns count changes in
hits, rather than buyers.

{{#include ../design/hybrid-age-changes.md}}

</details>

<details>
<summary>All shoppers · filled slots, short lists and catalog coverage</summary>

Count and Both returned the same number of suggestions for every shopper.
Matching each pair to the shorter list therefore gives the same scores.
**Short** counts lists with fewer than the requested number of items.
**Distinct** counts different products across all those lists.

{{#include ../design/hybrid-age-exposure.md}}

</details>

## Time and RAM

For 3,602 shoppers, median wall time went from **108.53 to 107.82 ms**
with Both. It was faster in five of eight rounds. Peak RAM rose in
every round. The extra sparse matrix held **1,332,488 bytes** (1.27 MiB);
the median paired rise in process peak was **2.28 MiB**.

<div class="tr-figures">
<img src="assets/benchmark-hybrid-age-peak.svg" alt="Batch peak RAM ↓. Count to Both: 20.500 to 22.781 MiB on 2,877 products and 7.625 to 8.039 MiB on 128.">
<img src="assets/benchmark-hybrid-age-p95.svg" alt="Warm p95 ↓. Count to Both: 22.730 to 23.083 microseconds on 2,877 products and 5.750 to 5.792 on 128.">
</div>

We used one CPU caller. **Prefix** prepares the histories and queries.
**Build** includes the graph and index. **Batch** measures retrieval.
**Wall** also includes loading, text preparation and checksums. A separate
process measured individual requests with the index and rows ready.
**p95** is the time by which 95% of those calls finished, including copying
the answer.

The tables show medians and ranges over eight rounds. **Paired Δ** takes
the difference in each round before finding the median. Percentages use
each round’s Count as the baseline, so the two medians can have different
signs. **Lower** counts rounds where the new rule cost less than Count.

<details>
<summary>Both versus Count · time and RAM</summary>

{{#include ../design/hybrid-age-times-both.md}}

</details>

<details>
<summary>Text versus Count · time and RAM</summary>

{{#include ../design/hybrid-age-times-text.md}}

</details>

<details>
<summary>Buyers versus Count · time and RAM</summary>

{{#include ../design/hybrid-age-times-buyers.md}}

</details>

Rebuild the comparisons offline from the recorded lists and call times:

```sh
cargo xtask hybrid-age --archive
```

[Read the study plan](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/hybrid-age-protocol.md)
or [repeat the measurements](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#which-hybrid-query-should-use-purchase-age).
