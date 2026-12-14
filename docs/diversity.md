# How many clocks belong on one shelf?

RankNet put **three alarm clocks** in one shopper’s first ten suggestions.
Across shoppers, all 128 products appeared. Catalog coverage was 100%,
but that one shelf still looked repetitive.

<img class="tr-cover" src="assets/diversity.webp" width="1200" height="400" alt="A shelf of three alarm clocks beside a shelf with a clock, teacup and bag.">

```sh
cargo notebooks diversity
```

[Lesson 18](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/diversity.ipynb)
trains one ranker. The display rule then moves similar products down
the list. We can change the rule without fitting another model.

## Move the red clock

Start with **Descriptions · 8**. Choose **Show original**, then restore
the penalty. The red clock moves from **second to fifth**. At 32, both
the red and pink clocks leave the first ten.

<div class="tr-response" data-diversity hidden>
<template><!--
{{#include ../design/diversity.json}}
--></template>
</div>

The pictures follow the first shopper in the data. The bars cover
**all eligible shoppers**. Changing **Measure overlap in** leaves every
product in place. It changes which of these questions we ask:

- **Text:** do two product descriptions use the same distinctive words?
  Compare [TF-IDF](features.md) vectors from the frozen catalog.
- **Buyers:** did the same people buy these products? Give each item
  one count per shopper: the number of different days they bought it
  before August. Compare those rows of the transposed purchase history.

**Overlap ↓** averages the positive part of cosine over unordered pairs
on the **same** shelf. Ten slots give 45 pairs. Across 2,920 shelves,
that’s **131,400 pairs**. For this shopper, Text · 8 kept the same ten
products in a different order, so their shelf’s overlap stayed constant.
The average fell because other shoppers got different products.

## How much variety is enough?

Try to get **text overlap at most 0.105** while keeping **NDCG@10 at
least 0.50**. Keep measuring by descriptions as you change the penalty
signal. NDCG gives more credit for purchases near the top.

<div class="tr-figures">
<img src="assets/benchmark-diversity-overlap.svg" alt="Text overlap ↓ across both kinds of penalty. Text at 8 gives 0.10117. Buyers at 16 gives 0.10438. RankNet alone gives 0.11951.">
<img src="assets/benchmark-diversity-ndcg.svg" alt="Validation NDCG@10 ↑. Text at 8 gives 0.50712, Buyers at 16 gives 0.50156, and RankNet alone gives 0.51305.">
</div>

<details>
<summary>Which two settings work? See all 12 results</summary>

**Text · 8** and **Buyers · 16** both qualify. Text · 8 also gave
**148 buyers** at least one correct first-time suggestion, versus
**133** for Buyers · 16. Unmodified RankNet reached **157**.

{{#include ../design/diversity-scores.md}}

All columns describe the **first ten** positions. Recall ↑ averages
the fraction of a buyer’s purchases found. A **first-time hit** is a
correct suggestion absent from that shopper’s recorded history. The
last column counts buyers with at least one. Purchases missing from
the candidate list still count toward the ideal ranking and recall.

</details>

**Variety and discovery differ.** None of the nonzero penalties found
more first-time purchases than RankNet’s original 206. For that goal
try [reserving places for unseen products](repeats.md#let-ranknet-fill-the-shelf).
For recall, Text · 4 rose slightly from 50.03% to 50.20%, even though
the order of the matches got slightly worse.

### What counts as evidence?

We used [UCI Online Retail](retail.md) descriptions fixed before April
2011. RankNet trained on April–May and June–July, using history strictly
before each window. August–September selected the epoch and supplied
these **validation** results. The 1,161 returning buyers who purchased
a catalog item contribute to ranking and hits. All 2,920 shoppers
contribute to overlap and exposure. We left October–November closed
for this comparison.

These purchase records tell us which suggestions matched later buys.
They cannot tell us whether showing a different shelf would change
what someone bought.

## How to rerank in Rust

The first suggestion stays first. For each remaining slot, pick the
unused item with the **lowest** cost:

> Original rank + penalty × largest positive cosine to any previous pick.

For example, if the second clock has cosine 0.75 with the first, a
penalty of 8 makes it cost **2 + 8 × 0.75 = 8**. An unrelated item at
rank 7 wins. One at rank 8 loses the tie. Negative cosines add no cost.
A zero vector adds no cost either, but its pairs are reported as
missing rather than counted as evidence of variety.

```rust,ignore
use tabrivet::ranking::Diversifier;

let (past, labels) = log.window(243..304)?;
let keep = Diversifier::prefix_len(10, 8)?; // 17
let order = past.rerank(&model, None, 128, keep)?;
let text = past.content_diversifier()?;
let shelves = text.rerank_lists(&order, 10, 8)?;
let overlap = text.report_overlap(&shelves, 10)?;
let quality = tabrivet::ranking::report_discovery(past.history(), &labels, &shelves, &[10])?;
```

**Why only 17?** Before filling the last slot, at least one original
top-ten item remains. It costs at most **10 + 8 = 18**. Rank 18 can’t
beat it, even with zero overlap. With six penalties up to 32 we keep
**41 IDs per shopper**. This saves list storage after scoring all 128
products. It doesn’t reduce RankNet’s 373,760 network inputs.

For a different signal, pass `Diversifier::sparse(&past_counts)?` with
`let past_counts = past.history().transpose()?;`. You can also supply
[dense item embeddings](ranking.md#spread-similar-items-apart).

## Time and peak RAM

```sh
cargo xtask diversity --archive
```

**Direct** keeps only vector lengths: **1,024 bytes** for 128 items.
**Cached** adds one float64 per unordered product pair, for **66,048
bytes total**. **4 threads** uses the same cache and divides shoppers
among four workers. Every mode produced the same ordered IDs.

<div class="tr-figures">
<img src="assets/benchmark-diversity-rank.svg" alt="Median time for six reranks after caching, lower is better. One to four threads: text 13.59 to 4.78 ms, buyers 9.71 to 2.93 ms.">
<img src="assets/benchmark-diversity-ram.svg" alt="Median peak process RAM, lower is better. Across all six configurations it ranged from 8.30 to 8.86 MiB.">
</div>

{{#include ../design/diversity-times.md}}

Buyer vectors can span 2,920 shoppers. Comparing them on demand took
**1,471 ms** for the six passes. With one thread we spent **10.07 ms**
building the cache and **9.71 ms** on the passes. For a large catalog,
the cache grows quadratically. Start direct and set a budget before
trying it:

```rust,ignore
let index = Diversifier::sparse(&past_counts)?
    .with_pair_cache(1 << 20)? // refuse an index larger than 1 MiB
    .with_threads(4)?;
```

These are medians over six fresh release processes per setting on an
Apple M5 Pro. **Build** includes the transpose for buyers, caching
and thread setup when used. **Six reranks** starts with RankNet’s
orders ready. **Wall** and **peak RAM** cover the whole process,
including loading, network scoring and checking the results.
[Reproduce the comparison](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#variety-within-a-list).
