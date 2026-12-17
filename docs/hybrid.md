# Combine text and shared buyers

Two searches can find more of the next basket, even with the same number
of slots. On 128 products, **recall rose from 74.13% to 75.79%**. But if
you display the first ten immediately, text alone puts purchases closer
to the top. Here’s how to decide which list to use.

<img class="tr-cover" src="assets/hybrid.webp" width="1200" height="400" alt="A mug leads one list and kitchen scales lead the other. A green teapot comes second in both and wins the combined vote.">

```sh
cargo notebooks hybrid
```

[Lesson 12](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/hybrid.ipynb)
runs on the bundled [Online Retail](retail.md) data. It fits a neural
ranker, checks [streamed scores](indexing.md#stream-new-shoppers) and
saves five charts and `comparison.csv`. One run took **2.32 s** after
compilation and peaked at **16.14 MiB**.

## Why the teapot wins

Imagine two lists for one shopper:

| Search | First | Second |
| --- | --- | --- |
| Text · similar descriptions | Mug | Teapot |
| Buyers · similar audiences | Scales | Teapot |

The scores use different units. Give each product a vote for its **rank**
in each list instead: `weight / (constant + rank)`. Start at rank 1.
An absent product gets zero. This is **reciprocal rank fusion**.

<div class="tr-response" data-votes hidden></div>

With equal weights and a constant of 60, **2 / 62 beats 1 / 61**.
Set the constant to **0**. The first choice now gets twice as much
credit as the second. All three tie at 1 and the mug’s smaller ID wins.
Try raising the buyer weight. These controls change only the toy example.

What if a shopper just switched from coffee to tea? [Give recent purchases
more weight in one search](hybrid-age.md#change-one-search) while keeping
the same rank votes.

## Compare three windows

Use descriptions known before April 2011. On the first day of April,
June and August, rebuild each shopper’s history from earlier purchases.
Predict which products they buy over the **next 61 days**.

- **[Text](candidates.md):** match descriptions to the shopper’s
  purchase history using TF-IDF and cosine similarity.
- **[Buyers](related.md):** connect each product to ten others with
  similar buyers. Weight the links by days purchased.
- **Hybrid:** take up to 50 positive matches from each search, add
  equal-weight votes with constant 60, then keep up to 50 products.

**Recall@50 ↑** asks how much of each buyer’s basket the pool found.
For example, two matches out of five purchases score 40%. Count every
distinct purchase in the catalog, including those both searches missed.
Average the percentages, giving each buyer equal weight.

<div class="tr-figures">
<img src="assets/benchmark-hybrid-compact.svg" alt="128 products. Recall@50, text, buyers and hybrid: April–May 68.23%, 60.82%, 71.58%; June–July 75.62%, 67.50%, 78.83%; August–September 74.13%, 63.81%, 76.77%. Higher is better.">
<img src="assets/benchmark-hybrid-expanded.svg" alt="2,877 products. Recall@50, text, buyers and hybrid: April–May 27.13%, 27.39%, 30.29%; June–July 31.96%, 33.46%, 36.18%; August–September 31.58%, 33.16%, 35.96%. Higher is better.">
</div>

Hybrid led in all six comparisons. Compare methods **within** a window
and catalog: the sets of shoppers and purchases change. August–September
is validation. October–November stays reserved for testing.

## What counts as a win?

Start with **2,877 products · Aug–Sep · Top 50**. Switch from **Recall**
to **Matches**, then **Buyers hit**. Which method leads each time?

<div class="tr-response" data-hybrid hidden>
<template><!--
{{#include ../benchmarks/results/native-hybrid.json}}
--></template>
</div>

| Up to 50 products | Mean recall ↑ | Purchases found ↑ | Buyers hit ↑ |
| --- | ---: | ---: | ---: |
| Text | 31.58% | 7,478 | 1,158 |
| Buyers | 33.16% | **8,953** | 1,147 |
| Hybrid | **35.96%** | 8,824 | **1,170** |

The graph found **129 more purchases** than the hybrid but reached
**23 fewer buyers**. A buyer with a large basket can contribute many
matches. They still contribute just one percentage to mean recall.

### Ten slots: products or people?

**Coverage** counts distinct products in the first ten across **all**
shoppers. **Hit rate** counts buyers with a match. These charts use the
original search order, before RankNet.

<div class="tr-figures">
<img src="assets/benchmark-hybrid-coverage.svg" alt="Catalog coverage@10 for text, buyers and hybrid: 128 products 100%, 99.22%, 100%; 2,877 products 77.79%, 64.72%, 73.86%. Higher means wider exposure.">
<img src="assets/benchmark-hybrid-hits.svg" alt="Buyer hit rate@10 for text, buyers and hybrid: 128 products 85.36%, 72.87%, 79.93%; 2,877 products 72.56%, 69.46%, 73.33%. Higher is better.">
</div>

On the larger catalog, text showed **2,238 products** across 3,138
lists. Hybrid showed **2,125**, yet reached **946 vs 936** of the
1,290 buyers. A wider range of suggestions need not reach more buyers.

## Was it just a longer list?

On 128 products, text returned fewer than 50 items for **1,168 of
2,920 shoppers**. For a fair comparison, give the hybrid exactly as
many slots as text found for **each person**. If text found eight
products, compare those with the first eight from the hybrid.

| Validation · 128 products | Rows | Recall@50 ↑ |
| --- | ---: | ---: |
| Text | 119,852 | 74.13% |
| Hybrid · matched lengths | 119,852 | 75.79% |
| Hybrid · up to 50 | 129,538 | 76.77% |

The first gain came from changing which items got in. Filling more
slots helped too. Choose **Match buyers** in the [explorer](#what-counts-as-a-win)
to repeat the check at the graph’s lengths. Matching the output size
still requires running both searches.

## Let RankNet choose ten

Train once on April–July. Use the same [six features](retail.md#build-the-six-inputs)
and the same saved model for every August pool. **NDCG@10 ↑** gives
more credit for purchases near the top. A perfect order scores 1.

<div class="tr-figures">
<img src="assets/benchmark-hybrid-matched.svg" alt="Recall@50 for text, hybrid matched to text lengths, and full hybrid. 128 products: 74.13%, 75.79%, 76.77%. 2,877 products: 31.58%, 35.96%, 35.96%. Higher is better.">
<img src="assets/benchmark-hybrid-rank.svg" alt="NDCG@10 before and after RankNet, 128 products. Text 0.4560 to 0.5119, buyers 0.2979 to 0.4568, hybrid 0.3851 to 0.5127. Higher is better.">
</div>

**Without a ranker**, start with text on this catalog. **With RankNet**,
the hybrid reached **1,033 vs 1,027** buyers at ten slots, at the cost
of two searches and 9,686 extra rows to score. [Scoring all 128](candidates.md)
reached 1,034. Treat the small differences as validation results on one
window. The larger catalog has retrieval results only.

## Time and peak RAM

```sh
cargo xtask hybrid
cargo xtask retail --all-items
cargo xtask hybrid data/shopping/retail-full
```

The first command runs offline. The second prepares the
[optional catalog](candidates.md#run-the-larger-catalog) from UCI.
Each study saves 27 timed trials and three separate length checks in
`runs/hybrid.*/study.json`.

<div class="tr-figures">
<img src="assets/benchmark-hybrid-time.svg" alt="Median retrieval milliseconds for text, buyers and hybrid: 128 products 11.25, 8.27, 28.25; 2,877 products 111.84, 157.50, 320.81. Lower is better.">
<img src="assets/benchmark-hybrid-ram.svg" alt="Median process peak RAM in MiB for text, buyers and hybrid: 128 products 7.97, 7.20, 10.44; 2,877 products 21.27, 19.67, 24.22. Lower is better.">
</div>

**Retrieval** times the searches for all shoppers, including fusion
for the hybrid. **Wall time** also includes startup, loading, evaluation,
checksums and exit. **Peak RAM** covers the entire process. All three
exclude RankNet. Each value is the median of three fresh processes on
one Apple M5 Pro thread. The larger hybrid search ranged from **201.97
to 527.52 ms**. Inspect individual runs in the explorer before budgeting.

Running more than one batch? [Build the index once](indexing.md)
and compare separate matrices with one or four search threads. The
notebook checks every returned score against the original hybrid pool.
For one shopper at a time, step 10 creates a session and
[keeps incoming shoppers out of the buyer graph](requests.md#did-the-recommendations-change).

## Use your own scores

Align shopper rows and product columns across both sparse matrices.
`fuse_ranks` returns scores in column order. [Evaluate the scores
directly](sparse-reports.md) or [stream the best pairs](sparse-reports.md#see-the-suggestions-and-their-scores)
with `rank_each`. Use `ranked_columns()` for complete lists of IDs
and `row_lengths()` to compare equal budgets.

```rust,ignore
use tabrivet::matrix::CsrMatrix;

let sources = [(&by_text, 1.), (&by_buyers, 1.)];
let pool = CsrMatrix::fuse_ranks(&sources, 50, 60, 64 << 20)?;
let results = pool.report_recommendations(&labels, &[10, 50])?;
println!("Recall@50: {:.2}%", 100. * results.ranking.at_k[1].recall);
```

The last argument limits [sparse output bytes](features.md#check-the-memory-budget).
Try `[2., 1.]` for the weights in the notebook, or run the
[example](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/README.md#combine-text-and-purchase-history)
with `--start 182 --constant 0 --match-lengths` to favor high ranks in June.

[Protocol and raw trials](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#hybrid-retrieval)
· D. Chen (2015), [Online Retail](https://doi.org/10.24432/C5BW33),
UCI, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
