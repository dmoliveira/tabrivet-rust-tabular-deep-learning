# Which buyers should connect two products?

Two shoppers bought a clock and a mug. One bought just those two items.
The other bought 18 more. Which shopper gives you a stronger reason to
recommend the mug to someone who bought the clock?

<img class="tr-cover" src="assets/buyer-bm25.webp" width="1200" height="400" alt="A goldfinch balances two baskets on a scale. Both hold a green clock and a red mug, but one also holds a jug, a bottle and bowls.">

[Cosine](related.md#explore-the-links) counts each shared buyer once.
**Buyer BM25** gives the smaller basket more weight. On 2,877 products
this put purchases closer to the top, but **two fewer buyers** got a
first-time match in their first ten suggestions. We kept cosine as the
default. The small difference hides a much larger change in *who* got a
match.

## Who gets a match?

A **hit** is a suggested product the shopper bought in October or November
2011. Pick **First-time** to count only products missing from that
shopper’s earlier purchases in these records. Pick **Repeat** to count
only products they had bought before.

Start with **2,877 products**, **All** and **First-time**. Switch from
**Top 10** to **Top 20**. Both methods now reach 617 buyers. How many of
those buyers does only cosine reach?

<div class="tr-response" data-buyer-reach role="group" aria-label="Compare which buyers cosine and BM25 reach at each list length" hidden>
<template><!--
{{#include ../design/buyer-bm25.json}}
--></template>
</div>

| List length | Cosine only | Both methods | BM25 only | Neither | Net change in buyers ↑ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 83 | 302 | 81 | 1,240 | −2 |
| 20 | 100 | 517 | 100 | 989 | 0 |
| 50 | 71 | 902 | 93 | 640 | +22 |

At 20, **517** buyers got at least one first-time match from each method.
The methods could match different products. Switching to BM25 removes
every first-time match for **100** buyers and gives **100 others** their
first one. The four columns add up to all **1,706** returning buyers.

Try **Repeat** at ten. BM25 found **69 more repeat purchases** but
**12 fewer first-time purchases**. One buyer can account for several
hits. That’s why counting purchases and counting people answer different
questions.

## Follow shopper 2738

On the **128-product** catalog, this shopper bought a felt flower kit
on three days and butterfly hearts on one. In October–November they
bought three products: the hearts again, a pack of Snap cards and a
second card game. Start at **Top 4**. What changes at **Top 5**?

<img class="tr-cover" src="assets/snap.webp" width="1200" height="400" loading="lazy" alt="A thread leads from a butterfly on a felt heart to two matching picture cards. A goldfinch looks on.">

<div class="tr-response" data-snap role="group" aria-label="Compare each suggestion and cumulative recall for shopper 2738" hidden>
<template><!--
{{#include ../design/snap.json}}
--></template>
</div>

| Through slot | Cosine · last suggestion | Hits ↑ | BM25 · last suggestion | Hits ↑ |
| ---: | --- | ---: | --- | ---: |
| 2 | Butterfly hearts | 1 of 3 | Butterfly hearts | 1 of 3 |
| 4 | Easter chicks | 1 of 3 | Easter chicks | 1 of 3 |
| 5 | Red lunch bag | 1 of 3 | Snap cards | 2 of 3 |

Both methods find the **repeat** at slot 2. Only BM25 finds the
**first-time** purchase at slot 5. Choose **Full lists**. BM25 stops
at 14 suggestions and cosine at 16. Neither finds the second card
game, but it still counts in the denominator for recall.

```sh
cargo notebooks snap
```

[Lesson 42](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/snap.ipynb)
uses [only the event file](retail.md#export-a-purchase-window).
In step 3, set `slots` to `5` and rerun steps 3–6. Find shopper 2738
in `buyers.csv` and check the **BM25 only** result against `ranks.csv`.
In `depths.csv`, compare **all** returning buyers at ten. BM25 found
**two fewer** first-time purchases, yet reached **twelve more** buyers.
How many buyers went from zero first-time hits to at least one, or
the other way around?

If you already have the scores in Rust, [evaluate all 50 lengths in
one call](sparse-reports.md#how-much-heap-does-a-report-use) with
`pool.report_discovery_by_query`.

{{#include ../design/lesson-costs.md:snap}}

## Try the green clock in Rust

Run these from the repository root. The bundled example uses **128
products** and an earlier window: purchases through July predict
August–September.

```sh
cargo run --locked --release --no-default-features --example related -- --item 82
cargo run --locked --release --no-default-features --example related -- --item 82 --method bm25
```

Look at `example.closest`. The red and pink clocks stay first and second.
BM25 replaces the ivory kitchen scales with a **bird ornament**. Append
`--k1 0` to the second command. A **three-tier cake stand** moves into
third place when repeat days and total demand stop affecting the links.

Here’s how to change the graph for an existing shopper × product
`CsrMatrix`. Each entry counts distinct purchase days.

```rust,ignore
use tabrivet::features::Bm25Params;

let budget = 64 << 20; // 64 MiB per sparse output
let cosine = history.presence_neighbors(10, 1, budget)?;
let bm25 = history.bm25_neighbors(10, Bm25Params::default(), budget)?;
for graph in [&cosine, &bm25] {
    let pool = history.mul_sparse_top_k(graph, 50, budget)?;
    println!("{:?}", pool.ranked_columns().next());
}
```

Both graphs keep up to ten positive links to *other* products. Each query
uses the same original counts. A shopper can get a past purchase back
through a link from another product. To recommend only unseen products,
[exclude earlier purchases before selecting the top 50](features.md#weight-repeat-orders-with-bm25).

<details>
<summary>Work out the weight for the clock and mug</summary>

Think of a product as a document and its buyers as words. A shopper who
bought very few products gives a more specific clue, just as a rare word
does in [text search](story-search.md).

With 128 products the shopper’s factor is `ln(128 / (1 + items bought))`,
counting distinct items across the whole history. The two-item shopper
gets **3.753** and the 20-item shopper gets **1.808**. Each contributes
a weight on *both* sides of the clock–mug link. If they bought each item
on the same number of days, the first shopper contributes **4.31 times**
as much: `(3.753 / 1.808)²`.

The default `k1 = 1.2` gives extra purchase days diminishing influence.
`b = 0.75` discounts products with high total demand. BM25 sums products
of weights, so its score can exceed one. Compare the order of matches
across methods, not their raw scores.

</details>

## Why keep cosine?

We chose five checks before scoring October–November. The main comparison
uses **2,877 products · All**. **NDCG@10 ↑** rewards matches near the
front. **Recall@50 ↑** measures the share of each buyer’s purchases found
in the first 50, averaged over buyers.

| Check | BM25 minus Cosine | Result |
| --- | ---: | --- |
| NDCG@10 gain ≥ 0.003 | +0.005564 | Pass |
| Lower end of its 95% interval above zero | +0.000250 | Pass |
| Recall@50 lower end ≥ −0.005 | +0.007710 | Pass |
| No fewer buyers with a first-time hit at ten | 385 → 383 | **Fail** |
| NDCG@10 gain above zero for Incoming | +0.001077 | Pass |

**All** builds links and makes queries with everyone who bought something
before October. **Incoming** builds links with even shopper IDs and queries
with odd IDs. Incoming shoppers have history, but none helped build the
graph. Their mean NDCG rose slightly; the interval includes zero.

<div class="tr-figures">
<img src="assets/benchmark-buyer-bm25-full.svg" alt="BM25 minus cosine, 2,877 products. NDCG at ten rose by 0.00556 for All and 0.00108 for Incoming. Only the Incoming interval crosses zero. Both recall intervals are positive.">
<img src="assets/benchmark-buyer-bm25-small.svg" alt="BM25 minus cosine, 128 products. NDCG at ten rose by 0.01927 for All and 0.01367 for Incoming. Recall at 50 rose by 0.03878 and 0.03162. All four intervals are positive.">
</div>

Dots to the right of zero favor BM25. The charts use different scales;
**+0.01** in recall is one percentage point. On 128 products, BM25 also
reached **12 more** buyers with a first-time hit at ten. Neither the
smaller catalog nor a longer list can replace the original ten-slot test.

<details>
<summary>Six rules · ranking, recall and discovery</summary>

[Votes](peer-votes.md) shares a buyer’s vote across other products.
**Binary** changes every positive count to one when fitting BM25, keeping
its demand adjustment. **+ text** [combines ranks](hybrid.md#why-the-teapot-wins)
from the graph and a TF-IDF search of descriptions. Each gives
`1 / (60 + rank)` points, starting at rank one.

{{#include ../design/buyer-bm25-scores.md}}

[MAP@10 ↑](metrics.md#rankings-and-uncertainty) rewards high precision
wherever a hit occurs. On **2,877 · All**, BM25 + text had the highest
NDCG@10, but Votes reached **419** buyers with a first-time hit at ten,
against **275** for BM25 + text.

</details>

<details>
<summary>Who gained or lost a first-time match?</summary>

**Gained** counts buyers who went from zero first-time hits to one or
more. **Lost** counts those who went from one or more to zero. The final
two columns count changes in the number of purchases matched.

{{#include ../design/buyer-bm25-changes.md}}

</details>

<details>
<summary>Paired changes · intervals, wins, ties and losses</summary>

We resampled returning buyers 10,000 times with seed 42, keeping each
buyer’s two scores together. Differences within 10⁻¹² count as ties.
Intervals describe each comparison for these months and fitted graphs.
The lists predict recorded purchases; they cannot tell us whether showing
the recommendations would change what people buy.

{{#include ../design/buyer-bm25-pairs.md}}

</details>

<details>
<summary>What if the lists differ in length or the shopper has been away?</summary>

**Equal lengths** trims each buyer’s two lists to the shorter one before
scoring. On the larger catalog the recall gain still rounds to **1.19
percentage points** for All. The other rows group buyers by days since
their last purchase before October.

{{#include ../design/buyer-bm25-slices.md}}

</details>

<details>
<summary>Data, shoppers and catalog coverage</summary>

We used D. Chen’s [UCI Online Retail](https://doi.org/10.24432/C5BW33)
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). The
[two extracts](retail.md) contain 79,150 and 302,614 shopper–product–day
records. The catalogs overlap, as do the cohorts. We froze the products
and descriptions before April 2011 and rehearsed on August–September.
Earlier studies also used the October–November period.

| Products | Shoppers | Built links | Queried | Bought again |
| ---: | --- | ---: | ---: | ---: |
| 2,877 | All | 3,602 | 3,602 | 1,706 |
| 2,877 | Incoming | 1,801 | 1,801 | 854 |
| 128 | All | 3,351 | 3,351 | 1,521 |
| 128 | Incoming | 1,676 | 1,675 | 724 |

Scores include every returning buyer, even with no matches. Every distinct
product bought over the next 61 days counts, even if it never appears
in any list. Coverage counts **all queries**. **Short** counts lists with
fewer items than requested. **Distinct** counts unique products across
lists. At ten, both methods filled all 36,020 slots on the larger All
case, but BM25 showed **411 fewer distinct products**.

{{#include ../design/buyer-bm25-exposure.md}}

</details>

## Time and RAM

For 3,602 shoppers, BM25 took longer to build: **40.11 ms** versus
**34.94 ms**. Once built, its median batch time was lower, **7.85 ms**
versus **8.42 ms**, but it won only three of the six pairs. Try **Wall
time** for the cost through process exit, including input and checksums.

<div class="tr-response" data-buyer-costs role="group" aria-label="Compare graph build, batch retrieval, wall time and peak RAM by round" hidden>
<template><!--
{{#include ../design/buyer-bm25-costs.json}}
--></template>
</div>

<div class="tr-figures">
<img src="assets/benchmark-buyer-bm25-build.svg" alt="Build time ↓, cosine to BM25. 34.940 to 40.108 ms for 2,877 products and 0.809 to 0.947 ms for 128.">
<img src="assets/benchmark-buyer-bm25-peak.svg" alt="Peak RAM ↓, cosine to BM25. 12.664 to 12.406 MiB for 2,877 products and 5.328 to 5.594 MiB for 128.">
</div>

Both graphs use **252,816 bytes** on the larger catalog and **11,272
bytes** on the smaller one. Peak RAM includes the entire process.
The methods return different recommendations.

<details>
<summary>All shoppers · measured costs and paired differences</summary>

Apple M5 Pro, 64 GiB, macOS 26.4.1, Rust 1.100.1, release build, one CPU
thread. After a warm-up pair we alternated the order for six rounds per
catalog. Each method ran in a fresh process. Timed runs stopped before
the future purchases. **Paired Δ** is the median of BM25 minus cosine
within each round. Lower is better throughout.

{{#include ../design/buyer-bm25-costs.md}}

</details>

## Replay the comparison

Check all 62,574 lists, 56 paired intervals and 28 processes offline:

```sh
cargo xtask buyer-bm25 --archive
```

Add `--json` for the full results. We also fit
[`implicit` 0.7.3](https://github.com/benfred/implicit/blob/v0.7.3/implicit/nearest_neighbours.py)
on the same counts. After applying the same self-exclusion, tie rules
and count queries, all **59,113 BM25 links** and **431,582 recommendation
scores** matched in the October comparison.

[Read the study plan](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/buyer-bm25-protocol.md)
or [rebuild the inputs and compare the two implementations](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#weight-shared-buyers-with-bm25).
