# How many links should each product keep?

You have **256 KiB** for a graph of 2,877 products. Can you keep fewer
links *and* find more of the next two months’ purchases? On this catalog, yes:
ten links per product beat fifty on both retrieval and ranking.

<img class="tr-cover" src="assets/graph-sweep.webp" width="1200" height="400" alt="The same five products before and after trimming links. The teapot stays connected to the cup but loses its link to the scales.">

```sh
cargo xtask graph-sweep --archive
```

Read the recorded validation results offline. Each section starts with
**50 links per product** and ends with **one**. The next step always
retrieves **up to 50 products per shopper**, even from a one-link graph.

## Try a storage budget

Start with ten links. Compare two ways to score a link from a mug to tea:

- **[Cosine](related.md):** how many buyers did the mug and tea share,
  relative to the size of their buyer groups?
- **[Votes](peer-votes.md):** what share of a mug buyer’s vote went to tea?
  Buyers with many other products split their vote more ways.

For each shopper, multiply every outgoing score by the number of days
they bought the source product. Add scores for the same destination.
Previously bought products can appear again.

<div class="tr-response" data-graph-sweep hidden>
<template><!--
{{#include ../design/graph-sweep.json}}
--></template>
</div>

**Try 20 links, then five.** With votes, 20 found the largest share of
purchases in 50 slots: **34.99%**. Ten came close at **34.95%** and
fit the budget: **252,760 bytes** versus 481,640. Five put purchases
earliest in the first ten, scoring **0.26853 NDCG@10**.

<div class="tr-figures">
<img src="assets/benchmark-graph-recall.svg" alt="Validation recall@50 ↑ on 2,877 products. Cosine peaks at 33.16% with ten links. Votes peak at 34.99% with twenty. Full values follow.">
<img src="assets/benchmark-graph-ndcg.svg" alt="Raw validation NDCG@10 ↑. Cosine peaks at 0.26700 with ten links. Votes peak at 0.26853 with five. Full values follow.">
</div>

Now switch to **128 products** and a **12 KiB** budget. This unlocks
the two RankNet comparisons from [lesson 15](#let-ranknet-choose-ten). Which of the
two graphs would you send to a ranking model? Would you pick the same
one if you had to show the first ten directly?

<details>
<summary>Answer and all 20 validation results</summary>

Of the limits that fit, **ten links with votes** led on recall@50
(64.39%) and **five with votes** led on raw NDCG@10 (0.31798).
Measure the final ranking too: more purchases in the pool give the
model more chances, but it still has to put them near the top.

{{#include ../design/graph-scores.md}}

- **Recall@50 ↑** averages the fraction of each buyer’s purchases found.
  Each buyer has the same weight.
- **Raw NDCG@10 ↑** rewards earlier matches in graph order, before any
  neural scoring. Missing purchases still count toward the ideal ranking.
- **Distinct@10** counts different products shown across all shoppers.
  This describes reach. At ten links on 2,877 products, cosine showed
  1,862 different products versus 1,182 for votes.
- **Candidates** counts all shopper–product scores sent on for possible
  reranking. **CSR bytes ↓** measures one graph’s entries and row offsets.

</details>

## Why can removing links change the winner?

Suppose a shopper bought a teapot and a cup. Here are the two strongest
links from each, with made-up points:

| Bought | First choice | Second choice |
| --- | --- | --- |
| Teapot | Clock · 5 | Scales · 3 |
| Cup | Tea tin · 4 | Scales · 3 |

With two links, the **scales win 6 to 5**. With one, they disappear
and the **clock wins**. Trimming an old list of recommendations would
still leave the scales first. Instead, trim the graph and **add the
shopper’s scores again**.

```rust,ignore
let budget = 64 << 20; // 64 MiB per sparse output
let mut graph = history.peer_votes(50, budget)?;
for k in [50, 20, 10, 5, 1] {
    if k < 50 {
        graph = graph.top_k(k, budget)?;
    }
    let pool = history.mul_sparse_top_k(&graph, 50, budget)?;
    println!("{k} links: {} candidate scores", pool.summary().nonzero);
}
```

[Selecting fewer links](features.md#keep-fewer-links) keeps the original
positive scores, breaking ties by smaller product ID. The result matches
building directly at that limit. To go back up, keep the original graph
or rebuild it.

## Let RankNet choose ten

```sh
cargo notebooks links
```

[Lesson 15](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/links.ipynb)
fits one [six-input network](candidates.md#send-only-retrieved-rows-to-ranknet)
on the **128-product** catalog. With 50 links the two graphs each send
146,000 shopper–product pairs to that same network.

With votes, **three different limits win**:

- **50 links** found the most purchases: 70.84% mean recall@50.
- **5 links** gave the best raw NDCG@10: 0.31798.
- **20 links** gave the best NDCG@10 after RankNet: 0.48121.

<details>
<summary>Before and after reranking · 128 products</summary>

{{#include ../design/graph-lesson.md}}

</details>

[Text retrieval with the
same network](related.md#let-ranknet-pick-ten) still did better at
**0.5119**. In step 7, change `choice` from `50` to `5`, then `20`.
Rerun just that cell. Compare the three `display-*.csv` files with
`links.csv` to see how much recall each smaller pool gave up.

## Time and peak RAM

**Rebuild → reuse** compares two ways to run **all five** limits.
Rebuilding counts shared buyers five times. Reuse counts them once
and trims the graph four times. Both retrieve and evaluate five pools.

<div class="tr-figures">
<img src="assets/benchmark-graph-wall.svg" alt="Median wall time ↓. On 2,877 products, cosine fell from 709.39 to 333.26 ms and votes from 757.45 to 377.62 ms.">
<img src="assets/benchmark-graph-peak.svg" alt="Median peak RAM ↓. Reuse raised both peaks slightly on 128 products and lowered them slightly on 2,877. Values follow.">
</div>

{{#include ../design/graph-times.md}}

Reuse finished sooner in **24 of 24 pairs** on an Apple M5 Pro. Peak
RAM rose slightly on the compact catalog. Both processes build the
largest graph, and while trimming, the old and new graphs coexist.

**Graph ms ↓** sums construction and trimming inside each trial.
**Wall ms ↓** also includes startup, file loading, retrieval, metrics,
checksums, output and exit. **Peak MiB ↓** covers the whole process.
Each arrow compares medians of six fresh processes. **Paired Δ** is
the median of the six within-round wall time differences.

## Try your own limits

```sh
cargo run --locked --release --no-default-features --example graph_sweep -- --method votes --links 30,15,8
```

Try `--method cosine` or [use purchase-day counts](features.md#weight-repeat-orders-with-bm25)
with `--method bm25`. Add `--strategy rebuild --json` for checksums.
Only need one limit? Specify just that number to build it directly.
Add `--products 128` to read just the bundled `events.csv`. A
[single byte limit](retail.md#export-a-purchase-window) covers the
shopper IDs, counts and labels. The archived trials also prepared
text features; the current sweep uses purchases alone.
[Reproduce the paired study](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#reusing-a-product-graph).

**Data:** [UCI Online Retail](retail.md), CC BY 4.0. Both catalogs use
descriptions known before April 2011. History ends in July. We evaluate
August–September purchases for **1,161 of 2,920** shoppers in the small
catalog and **1,290 of 3,138** in the large one. Exposure includes everyone.
These are validation results; the catalogs cover different sets of purchases.

**Next:** keep 20 links and [add a bonus for past purchases](repeats.md).
How many first-time hits disappear from the first ten suggestions?
