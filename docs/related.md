# Find products with shared buyers

What connects a green alarm clock to ivory kitchen scales? Their
descriptions share no words, but **45 shoppers** bought both. That made
the scales the clock’s third-closest match by buyer similarity.

<img class="tr-cover" src="assets/related.webp" width="1200" height="400" alt="Shopping baskets connect a green alarm clock to ivory kitchen scales.">

```sh
cargo run --locked --release --no-default-features --example related -- --item 82
```

This runs offline on 128 [Online Retail](retail.md) products. It prints
three matches for item 82, then reports how well the recommendations
worked across all returning buyers.

## Explore the links

Change **Rank by** from cosine to shared buyers. What replaces the scales
in third place? Try a minimum of 50 shared buyers, then follow a link.

<div class="tr-response" data-neighbors hidden>
<template><!--
{{#include ../design/shared-buyers.json}}
--></template>
</div>

**Shared buyers** counts each shopper once. They could have bought the
products on different dates. **Cosine** adjusts this count for the
popularity of each item. The green clock had 175 buyers:

| Other product | Buyers | Shared | Cosine · closer to 1 means more overlap |
| --- | ---: | ---: | --- |
| Red alarm clock | 254 | 147 | 147 / √(175 × 254) = 0.6972 |
| Pink alarm clock | 166 | 101 | 101 / √(175 × 166) = 0.5926 |
| Ivory kitchen scales | 223 | 45 | 45 / √(175 × 223) = 0.2278 |
| Three-tier cake stand | 636 | 64 | 64 / √(175 × 636) = 0.1918 |

By count, the **cake stand** comes third. It has more buyers in common
with the clock, but also many more buyers overall. A minimum of 50 drops
the scales before sorting. Try `--min-shared 50` in the Rust command.

## What if basket size matters?

```sh
cargo run --locked --release --no-default-features --example related -- --method bm25 --item 82
```

The red and pink clocks still come first. Now the **bird ornament**
(item 114) replaces the scales in third place. The two clocks get
scores of 897.11 and 663.46, the ornament 213.82. Compare the order,
not these scores with cosine: [buyer BM25](features.md#weight-repeat-orders-with-bm25)
adds evidence across shoppers, so its scores can exceed one.

Try `--k1 0` to ignore repeat days when learning the links, or `--b 0`
to remove the adjustment for total product demand. The next step uses
the same shopper counts either way. [See who gets a first-time match](buyer-bm25.md#who-gets-a-match)
when BM25 changes the recommendations.

## From products to shoppers

The **graph** has a row for each product. Each nonzero entry is a link
to another product with a similar audience. Use three different limits:

1. **10 links per product.** Exclude the product itself. Keep its strongest
   links, breaking ties by smaller ID.
2. **50 candidates per shopper.** For each previous purchase, multiply
   its links by the number of days the shopper bought it. Sum by product.
   Keep up to 50 positive scores.
3. **10 display slots.** Show the first ten or let RankNet reorder the pool.

```rust,ignore
use tabrivet::ranking::report_shortlists;

let (past, bought) = log.window(243..304)?;
let bytes = 4 << 20; // per sparse output on these two catalogs
let history = past.history();
let graph = history.presence_neighbors(10, 1, bytes)?;
let pool = history.mul_sparse_top_k(&graph, 50, bytes)?;
let report = report_shortlists(&bought, pool.ranked_columns(), &[10, 50])?;
println!("Recall@50: {:.2}%", 100. * report.at_k[1].recall);
```

One item can appear in another’s top ten without the reverse being true.
A shopper can also get an earlier purchase back through a link from a
different item. [See the full Rust example](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/related.rs).

## Text or shared buyers?

Use purchases through July 2011 to predict **August–September validation**
purchases. Each method sees the same shoppers within a catalog. We
count every purchased catalog item, even when it never reached the pool.

<div class="tr-figures">
<img src="assets/benchmark-related-recall.svg" alt="Validation recall@50, text vs ten links vs fifty links: 128 products, 74.13%, 63.81%, 66.93%; 2,877 products, 31.58%, 33.16%, 31.73%. Higher is better.">
<img src="assets/benchmark-related-hits.svg" alt="Validation hit rate@50, text vs ten links vs fifty links: 128 products, 94.23%, 88.72%, 91.99%; 2,877 products, 89.77%, 88.91%, 89.22%. Higher is better.">
</div>

**Recall ↑** asks how much of each buyer’s basket we found, then averages
across buyers. **Hit rate ↑** asks how many buyers got at least one match.

- **128 products:** [Text search](candidates.md) led on both measures.
- **2,877 products:** With 50 slots, ten links found **8,953** purchases
  versus **7,478** for text. Mean recall rose from **31.58% to 33.16%**.
  But text reached **1,158** buyers versus **1,147** out of 1,290. If
  reaching more people matters most, text still won.

More links can change which products enter the first ten. On the larger
catalog, raising the limit from 10 to 50 links **lowered** recall@10
from 13.60% to 12.49%.

What if each buyer has just **one vote** to divide among their other
products? [Compare the two graphs](peer-votes.md#does-it-work-for-shopping)
at 50 links. On the larger catalog the vote rule found more purchases
in the pool but placed them less well in the first ten.
Now [trim both graphs](graph-sweep.md): the best limit for the first
ten can differ from the one that finds the most purchases in 50 slots.

### Let RankNet pick ten

On the bundled catalog, pass each pool to the [same six-input
network](candidates.md#send-only-retrieved-rows-to-ranknet). **NDCG@10 ↑**
rewards putting purchases early. The network can reorder only the
products it receives.

| Pool · up to 50 | Rows scored ↓ | NDCG@10 before ↑ | After ↑ | Buyers hit after ↑ |
| --- | ---: | ---: | ---: | ---: |
| Text | 119,852 | 0.4560 | 0.5119 | 1,027 |
| 10 links | 103,015 | 0.2979 | 0.4568 | 943 |
| 50 links | 146,000 | 0.2626 | 0.4589 | 953 |

For these 1,161 buyers, start with text. The 50-link graph sent **more**
rows to the model and reached 74 fewer buyers. This comparison uses the
128-product model only. [Combine both signals](hybrid.md) to see which
gains survive when each shopper gets the same number of slots.

```sh
cargo notebooks candidates
cargo run --locked --release --no-default-features --example related -- \
  --neighbors 10 --model runs/lab.EXAMPLE/ranker/best.safetensors
```

Replace `EXAMPLE` with the suffix printed by the notebook. Repeat with
`--neighbors 50` to change the number of links while keeping 50 candidates.

## Time the graph and measure RAM

The dense method builds a full product × product table and keeps the
best links. The sparse method counts shared shoppers for one product at
a time. **Both returned identical IDs and scores** within each setting.

<div class="tr-response" data-graph hidden>
<template><!--
{{#include ../benchmarks/results/native-related.json}}
--></template>
</div>

| Ten links · 2,877 products | Graph ↓ | Wall ↓ | Peak RAM ↓ |
| --- | ---: | ---: | ---: |
| Dense | 34.29 ms | 70.59 ms | 49.77 MiB |
| Sparse · CSR | 25.61 ms | 58.16 ms | 18.19 MiB |

**Graph** times building the links. **Wall** includes startup, loading,
retrieval, evaluation and exit. **Peak RAM** covers the whole process.
These are medians of five fresh processes on one Apple M5 Pro thread.
Both archived workers prepared a text catalog. The current example
only fits text when `--model` needs it.
On **128 products**, dense built ten links per item faster: **0.21 vs
0.58 ms**, both at 7.20 MiB. [Compare all four settings](evaluation.md#build-a-product-graph).

```sh
cargo xtask related
cargo xtask retail --all-items
cargo xtask related data/shopping/retail-full
```

The first command is offline. The second prepares the [optional
catalog](candidates.md#run-the-larger-catalog) from UCI. Each benchmark
saves 20 trials under `runs/related.*/study.json`.

## When you only need history

For shopper IDs, counts and later labels, use
[`PurchaseHistory::window`](retail.md#export-a-purchase-window).
It skips product vectors, ages and popularity. [Compare the heap
allocations](retail.md#how-much-does-a-window-allocate) for identical rows.

`PurchaseLog::window` returns the history and future labels without
building a dense graph. On 2,877 products that change saved **31.62 MiB**
of process peak RAM. Shopper IDs, counts and labels matched exactly.

<div class="tr-figures">
<img src="assets/benchmark-window-time.svg" alt="Median history preparation time before vs deferred, in ms: 128 products 2.36 vs 1.96; 2,877 products 21.02 vs 5.28. Lower is better.">
<img src="assets/benchmark-window-ram.svg" alt="Median peak RAM before vs deferred, in MiB: 128 products 6.06 vs 6.05; 2,877 products 47.84 vs 16.22. Lower is better.">
</div>

The full `co_purchase` feature still needs the square table. The first
feature export or ranker using it builds the table once per snapshot.
Call `past.co_purchase_cosines()?` to prepare it ahead of scoring.

[Measure your own window](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/README.md#find-products-with-shared-buyers)
· [Protocol and raw trials](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#shared-buyers)
· D. Chen (2015), [Online Retail](https://doi.org/10.24432/C5BW33),
UCI, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
