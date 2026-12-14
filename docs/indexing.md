# Reuse a hybrid index

**One batch or many?** For 3,138 shoppers, switching from separate
matrices to a four-thread index cut the median repeat from **152.35
to 63.19 ms**. Include the build for just one batch and the medians
were almost tied: **196.19 vs 194.65 ms**. The one-thread index used
the least RAM.

<img class="tr-cover" src="assets/indexing.webp" width="1200" height="400" alt="Four parallel paths carry product cards from one shared catalog.">

```sh
cargo xtask index
```

Start with the bundled **128 products**. The command runs three methods
in fresh processes, checks every score and prints times and peak RAM.
[Lesson 12](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/hybrid.ipynb)
shows the Rust calls, including how to stream lists in shopper order.

## What stays in memory?

All three methods build the same catalog once. They keep three sparse
matrices: product descriptions, a lookup from words back to products,
and a [graph of products with shared buyers](related.md).

| Method | How it combines the two searches |
| --- | --- |
| Matrices | One thread builds a text list and a buyer list for every shopper, then combines the two matrices. |
| 1 thread | `HybridIndex` combines one shopper’s lists at a time, reusing temporary buffers. |
| 4 threads | Four workers share the index. Each handles different shoppers and returns results in input order. |

Each search keeps up to 50 products per shopper. All methods returned
the same IDs **and** scores as the [original hybrid](hybrid.md), before
neural reranking. **Recall@50 ↑** is the average share of purchases
found per buyer. **NDCG@10 ↑** rewards putting purchases near the top.

| August validation | Shoppers | Scores | Recall@50 ↑ | NDCG@10 ↑ |
| --- | ---: | ---: | ---: | ---: |
| 128 products | 2,920 | 129,538 | 76.77% | 0.3851 |
| 2,877 products | 3,138 | 156,550 | 35.96% | 0.3057 |

## Compare nine rounds

Choose **2,877 products → Repeat search**. Four threads won seven
rounds. Select **2** or **4** to see the exceptions. Then switch to
**Peak RAM**. Which method used the least memory in all nine rounds?

<div class="tr-response" data-indexing hidden>
<template><!--
{{#include ../benchmarks/results/native-index.json}}
--></template>
</div>

Each round starts three processes in a rotating order. Each process
builds once and searches the same batch four times. The first search
has its own timer. **Repeat search** is the middle time of passes 2–4.
The summary takes the median of those nine middle times.

<div class="tr-figures">
<img src="assets/benchmark-index-reuse.svg" alt="Repeat search in ms, matrices, one and four threads. 128 products: 17.55, 14.34, 4.82. 2,877 products: 152.35, 199.78, 63.19. Lower is better.">
<img src="assets/benchmark-index-ram.svg" alt="Peak process RAM in MiB, matrices, one and four threads. 128 products: 11.02, 7.25, 8.20. 2,877 products: 26.52, 18.33, 20.20. Lower is better.">
</div>

**For a tight memory budget**, start with one thread. On the larger
catalog it peaked at **18.33 MiB**, but repeat searches took **199.78 ms**
versus **152.35 ms** for separate matrices. On 128 products it used less
RAM **and** ran faster than the matrices.

**For frequent batches**, try four threads. On the larger catalog the
nine repeat times ranged from **30.65 to 279.39 ms**. These are times
for a whole batch on one Apple M5 Pro. A single shopper’s response time
needs a separate measurement.

## What if I only search once?

**Build** starts with product vectors and shopper histories ready.
It includes the graph, the word lookup and any worker threads.
**First search** then builds shopper profiles, scores both sources
and combines their votes.

<div class="tr-figures">
<img src="assets/benchmark-index-build.svg" alt="Build time in ms, matrices, one and four threads. 128 products: 1.39, 1.38, 1.40. 2,877 products: 70.19, 106.76, 118.65. Lower is better.">
<img src="assets/benchmark-index-first.svg" alt="First search in ms, matrices, one and four threads. 128 products: 18.35, 15.17, 5.48. 2,877 products: 126.00, 189.44, 75.99. Lower is better.">
</div>

Use **Build + first** for one batch with prepared inputs. Add the two
times **within each process**, then take the median. The middle build
and the middle search can come from different rounds. For example,
on 128 products, 1.40 + 5.48 gives 6.88 ms, but the median of the nine
actual sums was **6.95 ms**.

<div class="tr-figures">
<img src="assets/benchmark-index-start.svg" alt="Build plus first search in ms, matrices, one and four threads. 128 products: 19.74, 16.34, 6.95. 2,877 products: 196.19, 300.02, 194.65. Lower is better.">
<img src="assets/benchmark-index-wall.svg" alt="Wall time in ms for the entire four-search job, matrices, one and four threads. 128 products: 102.97, 90.80, 51.84. 2,877 products: 776.52, 1,100.71, 554.15. Lower is better.">
</div>

**Wall time** includes startup, loading CSVs, building the index, all
four searches, checking results and exiting. **Peak RAM** is the most
resident memory used at any point in that process. Lower is better for
both at equal work.

## Stream new shoppers

Use a reference history to build the graph once. The next batch can
contain different shoppers. Keep **product IDs in the same order**.
Here each row counts purchase days by product. The second shopper has
no history, so the callback receives an empty list.

```rust,ignore
use tabrivet::{features::Tfidf, matrix::{CsrMatrix, HybridIndex}};

let names = ["red mug", "green mug", "teapot"];
let text = Tfidf::fit(names, 64)?.transform(names)?;
let past = CsrMatrix::from_sorted_rows(3, [[(0, 1.), (2, 1.)]])?;
let graph = past.presence_neighbors(10, 1, 1024)?;
let index = HybridIndex::new(text, graph, 4096)?.with_threads(2)?;

let next = CsrMatrix::from_triplets(2, 3, [(0, 0, 1.)])?;
index.search_each(&next, 3, |row, ranked| {
    let first = ranked.first().map(|&(id, _)| names[id as usize]);
    println!("{row}: {first:?}");
    Ok(())
})?;
```

The first shopper gets the red mug: it ties with the teapot and wins
by smaller ID. The second gets `None`. Reuse `index` for the next
batch. Rebuild it when the catalog or reference graph changes.

`search_each` avoids storing the whole output. The benchmark uses
`search` to collect comparable [sparse outputs](features.md#7-reuse-the-catalog-across-batches).
On the larger catalog, `index.sparse_bytes()` is **494,480 bytes**.
This counts the three matrices. The process also needs input data,
per-thread buffers and the output.

## Reproduce the larger run

```sh
cargo xtask retail --all-items
cargo xtask index data/shopping/retail-full
```

The first command [prepares the optional catalog](candidates.md#run-the-larger-catalog).
The second writes all 27 trials to `runs/index.*/study.json`.
[Run a different thread count](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/README.md#reuse-a-hybrid-index)
or [inspect the benchmark protocol and raw measurements](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#reusing-a-hybrid-index).

Data: D. Chen (2015), [Online Retail](https://doi.org/10.24432/C5BW33),
UCI, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
