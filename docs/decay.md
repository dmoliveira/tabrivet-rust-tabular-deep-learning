# Should recent purchases count more?

**Keep the count bonus for ranking.** On 2,877 products, weighting recent
purchases more heavily put a first-time purchase in the top ten for
**71 buyers instead of 34**. But the new lists missed 246 more repeat
purchases there. The average ranking got worse.

<img class="tr-cover" src="assets/decay.webp" width="1200" height="400" alt="A rolled polka-dot doormat, a red alarm clock and a glass candle holder on a shop shelf.">

```sh
cargo xtask decay --archive
```

This checks the recorded [Online Retail](retail.md) lists offline. A
**hit** is a suggestion the shopper bought in October or November 2011.
A hit is **first-time** if the product was absent from that shopper’s
earlier purchase history. The records tell us what people bought, not
whether showing a suggestion would have changed their choices.

For a two-search recommender, you can instead [change the text or
shared-buyer query](hybrid-age.md) before the two lists are combined.

## Compare the same buyers

Start with **2,877 products**. Set **Last purchase** to **Over 30 days
ago**. How many buyers gained a first-time hit? Now try **1–30 days ago**.

<div class="tr-response" data-purchase-age hidden>
<template><!--
{{#include ../design/decay.json}}
--></template>
</div>

Of the **38 buyers** who gained a first-time hit in the top ten, **36**
had gone more than 30 days without a purchase. One other buyer lost their
last first-time hit. That explains the change from 34 to 71.

The longer gap also came with a larger drop in **NDCG@10 ↑**, which
rewards putting purchases near the top. The drop was **0.01823** for
the 903 buyers with a longer gap and **0.00505** for the other 803.
The second group’s interval includes zero. These groups describe this
period; we didn’t use them to choose different rules.

Switch to **Recall@50 ↑**. It measures the share of each buyer’s purchases
in the first 50 suggestions. Both metrics count products that retrieval
missed. Count and decay returned exactly the same **number** of suggestions
for every shopper, even when that number was below 50.

<details>
<summary>Both catalogs · scores, paired intervals and buyer counts</summary>

{{#include ../design/decay-pairs.md}}

Each buyer counts once. Δ is decay minus count, before rounding.
Recall here is a fraction. A change of −0.00488 is a loss of about
0.49 percentage points. A difference within 10⁻¹² counts as a tie.
The 95% intervals resample buyers 10,000 times in pairs, keeping the
same graph and months.

</details>

## Follow the red clock

Try this smaller example on the bundled 128 products. We’ll go back to
**August–September** and give both rules a multiplier of **1** to make
the arithmetic easy to see.

```sh
cargo run --locked --release --no-default-features --example decay -- --half-life-days 60 --shopper 0
```

A **half-life** is how long it takes a purchase day to lose half its
weight. At 60 days it contributes ½, at 120 days ¼. Add up the days for
each product. Buying several units on one day still counts only once.

| Product | Days before 1 August | Count | Decay | Position with count → decay |
| --- | --- | ---: | ---: | --- |
| Red clock (83) | 8, 13, 185, 243 | 4 | 1.951 | 1 → 1 |
| Polka-dot doormat (20) | 13, 81, 165, 185 | 4 | 1.519 | 3 → 5 |
| Glass candle holder (117) | 8, 13, 70 | 3 | 2.218 | Outside first five → 3 |

The candle holder now gets the largest bonus of the three. The clock
still wins because the final score also includes [votes from other
shoppers](peer-votes.md). Try `--weight 0`: both lists use only votes.

[Use the Rust API](features.md#give-recent-purchases-more-weight) to
change the half-life or supply your own function of age. Keep the
original history for exclusions and first-time hits, even if an old
weight rounds down to zero.

## Is it the dates or just a smaller bonus?

Decay changes two things. It can move the candle holder ahead of the
doormat, and it shrinks the total bonus. **Scale** gives a shopper the
same total as decay but divides it in proportion to their original counts.
The clock and doormat keep equal bonuses.

<div class="tr-figures">
<img src="assets/benchmark-decay-ndcg.svg" alt="NDCG@10 ↑ on 2,877 products: count 0.35468, decay 0.34266, scale 0.34581, votes 0.19832. Count also leads these four on 128 products.">
<img src="assets/benchmark-decay-new.svg" alt="Buyers with at least one first-time hit@10 ↑ on 2,877 products: count 34, decay 71, scale 80, votes 420. On 128 products: 178, 249, 245, 449.">
</div>

On the larger catalog, scale reached **80 buyers** with first-time hits.
Decay’s NDCG@10 difference from scale was **−0.00316** with a 95% interval
of **−0.00838 to +0.00192**. We didn’t find a clear advantage from
weighting the individual dates.

If discovery matters most, also compare **votes alone**. Of the 420
buyers with first-time hits under votes, **349 lost them all** with
decay. [Reserving every third slot](repeats.md#reserve-every-third-slot)
reached 273 buyers, with NDCG@10 of 0.30363.

<details>
<summary>All seven rules · scores and purchases found</summary>

{{#include ../design/decay-scores.md}}

Count, decay and scale use the weights selected below. **Count +1**
is the earlier fixed rule. **History** ranks by purchase days alone.
**1 in 3** starts with count +1 and gives unseen products priority at
every third position. Hits count buyer–product pairs; several may
belong to one buyer.

</details>

<details>
<summary>Which buyers gained or lost their first-time hits?</summary>

{{#include ../design/decay-changes.md}}

Read “Decay − count” as switching from count to decay. Gained means
going from zero first-time hits to at least one. Lost means going from
one or more to zero. The last two columns count changes in **hits**.

</details>

<details>
<summary>All shoppers · filled slots, short lists and distinct products</summary>

{{#include ../design/decay-exposure.md}}

**Short** counts lists with fewer than the requested number of products.
**Distinct** counts products shown anywhere across these lists. Count
showed 1,898 products in the first ten. History alone showed more, yet
could never suggest something new to an individual shopper.

</details>

## How we chose the weights

1. Freeze the catalog before April. At each forecast, use only earlier
   purchases to build a graph with up to 20 links per product. Add the
   bonus to the same vote scores **before** selecting up to 50 products.
2. Try **0, 0.1, 0.25, 0.5 and 1** separately for each rule. Average
   buyer NDCG@10 equally across April–May and June–July. Count chose
   **0.5**, decay and scale chose **1**. The [earlier study](repeats.md)
   optimized recall@50 instead.
3. Check August–September against the earlier rankings. [Save the
   choices](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/e7445f8/benchmarks/results/native-decay-lock.json)
   before comparing October–November. Other Retail studies have used
   these months. The smaller catalog overlaps the larger one and uses
   the same weights.

| Products | Earlier shoppers | Buyers scored | No purchase | Distinct buyer–product purchases |
| ---: | ---: | ---: | ---: | ---: |
| 2,877 | 3,602 | 1,706 | 1,896 | 47,453 |
| 128 | 3,351 | 1,521 | 1,830 | 11,327 |

Everyone with earlier history gets a list. Only buyers with at least one
later purchase count toward ranking. IDs are local to each catalog.

## Time and RAM

For 2,877 products, the extra sparse matrix held **1,332,488 bytes**
(1.27 MiB). The median **paired** increase in process peak RAM was
**3.54 MiB**. Peak RAM includes temporary storage and spare capacity.
Median wall time for all 3,602 shoppers went from **74.02 to 74.79 ms**.

<div class="tr-figures">
<img src="assets/benchmark-decay-peak.svg" alt="Batch peak RAM ↓ in MiB, count to decay: 19.062 to 22.594 on 2,877 products and 7.609 to 7.992 on 128.">
<img src="assets/benchmark-decay-p95.svg" alt="Warm p95 ↓ in microseconds, count to decay: 8.562 to 9.000 on 2,877 products and 1.834 to 1.854 on 128.">
</div>

<details>
<summary>Prefix, graph, batch search, wall time, RAM and warm requests</summary>

{{#include ../design/decay-times.md}}

Lower is better. Each value is a median of 12 runs, with the observed
range in brackets. Paired changes compare the two runs in each round.
**Lower** counts rounds where decay cost less. Wall time includes parsing,
catalog preparation and checksums. Warm requests time one shopper’s
search with history, bonus and graph ready. p95 is the time by which
95% of calls finished within a process.

</details>

The [decision rule](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/decay-protocol.md#decision-and-trade-offs)
required a ranking gain and limited the loss in recall. Decay missed
both requirements and exceeded the 3 MiB RAM limit. Keep it optional.
[Reproduce the measurements](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#purchase-day-decay).
