# Retrieve, then rerank

Should a network score every product? On a 128-product catalog, a
shortlist of 50 cut the number of rows sent to RankNet by **68%**.
At ten display slots, **1,027 buyers** got a match instead of **1,034**.

<img class="tr-cover" src="assets/candidates.webp" width="1200" height="400" alt="Product cards pass through a sparse matrix to find red, green and pink alarm clocks.">

```sh
cargo notebooks candidates
```

The [Rust notebook](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/candidates.ipynb)
uses the bundled products. It trains one network, saves four charts
and writes `comparison.csv`. One run took **2.28 s** and **13.98 MiB**
peak RAM after compilation.

[Time the ranker](#time-the-ranking-step) · [Search 2,877 products](#compare-speed-and-ram)
· [Compare text with shared buyers](related.md#text-or-shared-buyers)
· [Combine both searches](hybrid.md)

## Where does a match get lost?

1. **Retrieve.** Find products whose descriptions resemble earlier purchases.
   Keep up to 10 or 50 positive [cosine similarities](features.md#4-search-all-shoppers-at-once).
2. **Rerank.** RankNet scores the survivors using text, repeats, popularity
   and co-purchases. Show up to ten. A product excluded by search cannot
   come back.

Shopper 98 bought a blackboard. It was **20th by text similarity**.
Start with ten candidates, then try 50. Where does RankNet place it?

<div class="tr-response" data-pool hidden>
<template><!--
{{#include ../benchmarks/results/native-rerank-pairs.json}}
--></template>
<label>Validation example<select></select></label>
<div class="tr-cutoffs" role="group" aria-label="Products sent to RankNet"></div>
<strong></strong>
<div class="tr-tiles" aria-hidden="true"></div>
<small>One tile per product, IDs 0–127. Shaded = scored. Number = display rank. Orange outline = purchase.</small>
<p aria-live="polite" aria-atomic="true"></p>
</div>

With 50 candidates the blackboard reached **rank 5**. Two other
single-purchase examples show why the effect can go either way:

- **Shopper 1124** bought a cake stand. No description terms matched.
  Even a limit of 50 gave the ranker just 21 items. Scoring all 128
  put the cake stand sixth.
- **Shopper 2463** bought a tea set. Only five products matched by
  text. The tea set placed fourth among those five, but fell out of
  the top ten against the whole catalog.

These examples illustrate different outcomes. The following comparison
counts every buyer.

## How much quality did we keep?

The [retail recipe](retail.md#move-the-cutoff) trains on April–July.
The same six-input model scores each pool. **Validation** uses purchases
in August–September 2011. Features stop before 1 August. We score all
2,920 prior shoppers; **1,161** bought a catalog item in the window.

<div class="tr-figures">
<img src="assets/benchmark-rerank-ndcg.svg" alt="Validation NDCG@10: text alone 0.4560, RankNet on 10 candidates 0.4799, on 50 candidates 0.5119, on all 128 items 0.5131. Higher is better.">
<img src="assets/benchmark-rerank-rows.svg" alt="Rows sent to the network: text alone 0, pool of 10 28,475, pool of 50 119,852, all 128 products 373,760. Fewer rows mean less scoring work.">
</div>

| Ten display slots | Buyers hit ↑ | Recall@10 ↑ | NDCG@10 ↑ |
| --- | ---: | ---: | ---: |
| Text alone | 991 | 45.05% | 0.4560 |
| Rerank up to 10 | 991 | 45.05% | 0.4799 |
| Rerank up to 50 | 1,027 | 49.78% | 0.5119 |
| Rank all 128 | 1,034 | 50.03% | 0.5131 |

**Recall ↑** measures the fraction of each buyer’s purchases found,
then averages across buyers. **NDCG ↑** rewards placing purchases early.
Reranking ten improved the order while returning exactly the same items.
Retrieving 50 captured **74.13%** of purchases per buyer on average;
the final ten retained **49.78%**.

**Three buyers** got a match only with the 50-item pool. **Ten** got
one only with the full catalog. Both methods matched 1,024 buyers and
neither matched the other 124. The smaller pool cut network
rows from 373,760 to 119,852. That reduction measures scoring work:
search, feature building and file I/O also take time.

## Send only retrieved rows to RankNet

Start with the notebook’s sparse product vectors `text`, purchase `log`
and fitted `model`. `window` returns a snapshot and separate labels.
Each matrix row refers to the same shopper.

```rust,ignore
use tabrivet::ranking::report_shortlists;

let (past, bought) = log.window(243..304)?;
let bytes = 4 << 20; // 4 MiB per sparse output
let mut profiles = past.history().mul_sparse(&text, bytes)?;
profiles.normalize_rows();
let pool = profiles.mul_sparse_top_k(&text.transpose()?, 50, bytes)?;
let search = report_shortlists(&bought, pool.ranked_columns(), &[10, 50])?;
println!("Pool recall: {:.2}%", search.at_k[1].recall * 100.);

// Score in batches of 128, then show up to ten products per shopper.
let ranked = past.rerank(&model, Some(&pool), 128, 10)?;
let shown = report_shortlists(&bought, &ranked, &[10])?;
println!("Display recall: {:.2}%", shown.at_k[0].recall * 100.);
```

`Some(&pool)` selects products by **nonzero location**. RankNet computes
new scores. Ties favor smaller product IDs. `None` scores all products.
The result has one best-first list per shopper, even if empty. To
[count misses fairly](ranking.md#count-retrieval-misses), keep **all 9,215**
distinct shopper–product labels in `bought`.

### Rerank several pools together

When trying several searches on the same shoppers, a product can land in
more than one pool. `rerank_pools` computes its features and score once
per shopper. Each list still has its own top ten. Use `interleave_lists`
to [reserve positions for new products](repeats.md#reserve-every-third-slot)
**after** reranking:

```rust,ignore
let [regular, new] = past.rerank_pools(&model, [&pool, &unseen], 128, 10)?;
let mixed = tabrivet::ranking::interleave_lists(&regular, &new, 3, 10)?;
let result = tabrivet::ranking::report_discovery(past.history(), &bought, mixed, &[10])?;
println!("First-time hits: {}", result.at_k[0].new_hits);
```

For a variable number of pools use `rerank_pools_each`. The callback
receives one shopper ID and an ordered slice of scored lists, including
empty lists. The return value counts the pairs actually scored. Supply
1–64 pools aligned with the same snapshot. Sharing changes scoring batches;
on backends with batch-dependent rounding, close ranks can change.

```sh
cargo xtask pool-reuse --archive
```

The [three pools in lesson 16](repeats.md#let-ranknet-fill-the-shelf)
contain 374,887 entries but only **152,530 distinct shopper–product
pairs**. Sharing cut median ranking time by **54%**. Peak RAM stayed
near **10.8 MiB**. The top ten IDs and scores matched exactly.

<div class="tr-figures">
<img src="assets/benchmark-pool-rank.svg" alt="Median ranking time ↓. Separate to shared: 55.84 to 25.78 ms for retail, 56.65 to 20.40 ms for identical lists and 24.19 to 23.88 ms without overlap.">
<img src="assets/benchmark-pool-ram.svg" alt="Median peak RAM ↓. Separate to shared: 10.79 to 10.77 MiB for retail, 13.25 to 13.23 MiB for identical lists and 11.34 to 11.33 MiB without overlap.">
</div>

**Separate → shared** · 128 products, 2,920 shoppers, six process pairs
per comparison on an Apple M5 Pro:

{{#include ../design/pool-times.md}}

**Retail** uses the actual votes, bonus and unseen pools. **Votes × 3**
repeats the same pool three times. **Disjoint** assigns each overlapping
product to its first pool without refilling the lists. Sharing had no
clear wall-time advantage there: three faster runs and three slower ones.

**Rank** includes feature extraction, scoring and collecting the results.
**Wall** includes startup, retrieval, checksums and exit. **Paired Δ**
is the median wall-time change within rounds. **Peak MiB** covers the
whole process. Compare the two strategies **within each row**: preparing
the controls also costs time and memory.
[Reproduce the comparison](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#share-scores-across-pools).

<details>
<summary>Stream scores or inspect the features as CSV</summary>

`rerank_each` calls your function once per original shopper ID. It reuses
one scoring batch and a top-ten buffer. Read the scores inside the callback:

```rust,ignore
past.rerank_each(&model, Some(&pool), 128, 10, |shopper, hits| {
    if let Some(best) = hits.first() {
        println!("{shopper}: item {} · {:.3}", best.item, best.score);
    }
    Ok(())
})?;
```

To inspect the same inputs, set `export_csv = true` in notebook step 8.
`shortlist_csv` writes features in ascending item order; `recommend_csv`
writes the results in rank order. Use fresh paths in your output folder.

```rust,ignore
let input = run.join("pool.csv");
past.shortlist_csv(&input, &pool)?;
model.recommend_csv(&input, &run.join("top.csv"), 128, "query", "item", 10)?;
```

</details>

## Time the ranking step

With a limit of 50, the same 2,920 shoppers received **identical IDs,
scores and ordering** three ways. Removing the CSV round trip cut
ranking time from **93.95 to 25.25 ms**. Keeping product text sparse
brought it to **17.77 ms**. Try **Wall time** to include retrieval,
or switch from the median to an individual run.

<div class="tr-response" data-rerank hidden>
<template><!--
{{#include ../benchmarks/results/native-rerank-speed.json}}
--></template>
</div>

| Pool of 50 · ten slots | Rank ↓ | Wall ↓ | Peak RAM ↓ | CSV files ↓ |
| --- | ---: | ---: | ---: | ---: |
| CSV · dense text | 93.95 ms | 106.61 ms | 9.02 MiB | 9.74 MiB |
| Direct · dense text | 25.25 ms | 38.82 ms | 8.61 MiB | 0 |
| Sparse · direct | 17.77 ms | 30.43 ms | 8.50 MiB | 0 |

**Rank** covers building each candidate’s features, scoring and collecting
the lists. The shared product-pair table is ready before timing starts.
**Wall** also includes startup, loading, retrieval when needed, validation
and exit. **Peak RAM** covers the whole process. Each column shows a
median of three fresh CPU runs on an Apple M5 Pro, in rotating order.

**What if we skip retrieval?** The sparse path took **56.86 ms** wall time
for all 128 products. It reached seven more buyers and used **less** peak
RAM (7.12 MiB): it never built a retrieval pool. At a limit of ten,
direct dense and sparse took **19.74 and 20.22 ms** end to end.

Run the command printed at the end of `cargo notebooks candidates`.
Replace `EXAMPLE` with your run’s suffix:

```sh
cargo xtask rerank runs/lab.EXAMPLE/ranker/best.safetensors
```

This checks every returned ID and score within each pool and writes
`runs/rerank.*/study.json`. [See all three pools side by side](evaluation.md#rank-without-intermediate-files)
or [inspect the 27 trials](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/results/native-rerank-speed.json).

## Compare speed and RAM

How much does the matrix layout matter? This experiment times **retrieval
only**. All three paths start with sparse shopper profiles and the same
word × product index. All return identical IDs and float32 scores for
each catalog and limit.

| Method | What stays in memory during search? |
| --- | --- |
| Dense | Dense index and the full shopper × product score matrix. |
| Stream | Dense index and one reusable dense score row. |
| Sparse · CSR | Sparse index and a reusable accumulator for products sharing a word. |

<div class="tr-response" data-candidates hidden>
<template><!--
{{#include ../benchmarks/results/native-candidates.json}}
--></template>
</div>

On **2,877 products**, the dense score matrix alone would hold
9,028,026 floats (**34.44 MiB**). The top-10 CSR output held 31,350
scores, IDs and row offsets (**0.26 MiB**). These are logical buffer
sizes. **Peak RAM ↓** measures the whole process.

| Top 10 · 3,138 shoppers | Search ↓ | Wall ↓ | Peak RAM ↓ |
| --- | ---: | ---: | ---: |
| Dense | 106.88 ms | 126.09 ms | 64.83 MiB |
| Stream | 103.40 ms | 122.56 ms | 30.42 MiB |
| Sparse · CSR | 30.60 ms | 49.02 ms | 10.53 MiB |

Search includes converting the index for both dense methods. Wall time
includes startup, data preparation and checking the results. Each column
shows a median of three fresh, single-threaded release processes on an
Apple M5 Pro. On **128 products** all three searches took 2.07–2.17 ms.
[See both catalogs and both limits](evaluation.md#search-a-larger-catalog).

**Hit rate ↑** asks whether a buyer got at least one match. On the larger
catalog, raising the limit from 10 to 50 increased hit rate from **72.56%
to 89.77%** and mean recall from **15.76% to 31.58%**. The two catalogs
have different vocabularies, shoppers and purchases. Compare strategies
within one catalog.

<details>
<summary>Compare the three Rust calls</summary>

```rust,ignore
{{#include ../examples/candidates.rs:search}}
```

The [example](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/candidates.rs)
sets a 64 MiB budget for each matrix output. [Check scratch space and
storage](features.md#check-the-memory-budget) separately. In the neural
notebook, `PurchaseLog::from_sparse` keeps text in CSR and reuses one
dense shopper profile (up to 4 MiB). `PurchaseLog` supports 2–4,096
products. `before` and `window` defer the square co-purchase table until
you export features, call `co_purchase_cosines` or score a model using
`co_purchase`. For retrieval alone you can
[keep the product graph sparse](features.md#5-find-products-bought-by-the-same-shoppers).

</details>

## Run the larger catalog

```sh
cargo xtask candidates
cargo xtask retail --all-items
cargo xtask candidates data/shopping/retail-full
```

The first command benchmarks the bundled catalog offline. The second
downloads and checks the UCI workbook, keeping all 2,877 qualifying
products with descriptions known before 1 April. Set `RETAIL_ARCHIVE`
to use a local ZIP. The resulting **302,614** distinct purchase-day events
come from **4,277 shoppers**. IDs are local to each catalog.

Each benchmark reports medians and writes `study.json` with all 18
trials. For a single run and a new score-ordered CSV:

```sh
cargo run --locked --release --no-default-features --example candidates -- \
  --data data/shopping/retail-full --method sparse --top-k 50 --output matches.csv
```

Join `matches.csv` to `data/shopping/retail-full/catalog.csv` on `item`.
Use `--method stream` or `--method dense` to change the layout.

[36 retrieval trials](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/results/native-candidates.json)
· [Reranking results](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/results/native-rerank.csv)
· [Paired examples](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/results/native-rerank-pairs.json)
· [Filtering rules](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/README.md#retrieve-candidates-from-a-larger-catalog)
· D. Chen (2015), [Online Retail](https://doi.org/10.24432/C5BW33), UCI,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
