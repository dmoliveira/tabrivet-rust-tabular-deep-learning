# Fill a recommendation list

Shopper 0 later bought a roll of spotted tape and a shopping bag.
Both searches found the tape. Only one left room for the bag.

<img class="tr-cover" src="assets/dense-filter.webp" width="1200" height="400" alt="A wren pushes a trolley with spotted tape toward a shop shelf. A blue bag with a rocket on it stands at the far end.">

The shop wants to recommend **recently sold products the shopper has
never bought**. On 1 October 2011, 1,551 of the 2,877 products had
sold in the previous seven days. Shopper 0 had already bought 97 of
those. That leaves **1,454** choices.

* **After** ranks the whole catalog by cosine similarity and keeps
  the best 50. Removing inactive and previously bought products
  leaves **19**.
* **Within** ranks only the 1,454 eligible products. It returns the
  same 19 in the same order, then **31 more**.

The shopper bought 29 distinct products in the next 61 days. The
tape at rank 13 gives After **1/29** recall. The bag at rank 38
raises Within to **2/29**. With just ten places, both score zero.

## Find the bag

<div class="tr-response" data-dense-ranks data-review-view role="group" aria-label="Reveal the October recommendations and count later purchases" hidden>
<template><!--
{{#include ../design/dense-filter-ranks.json}}
--></template>
</div>

The numbers are product IDs. **Last shared** shows where After ends.
**First extra hit** moves to the first purchase found only by Within.
The slider reveals part of the original top 50. It keeps the search
depth fixed. The last line shows how much of each buyer’s shopping list
we found on average at that depth, **After → Within**.

1. **Shopper 0:** stop at 38. Switch from Float32 to Int8. The bag
   (**1215**) moves to 39. Press the right arrow on the slider to find it.
2. **Shopper 340:** try **First 10**. The shoulder bag (**251**) at
   rank ten is the only hit. After stopped at nine.
3. **Shoppers 151 and 209:** try **All 50**. Rounding lets the cake
   tins (**1527**) into 151’s list, but costs 209 a hanging heart
   (**765**). Both changes happen in the last place.

We chose these four examples to illustrate the differences. Across
**all 1,706 returning buyers**, Int8 found more purchases than Float32
for 12 buyers, the same number for 1,679 and fewer for 15 with Within.
Across all 3,602 queries, the two Within lists shared **99.46%** of
their product IDs on average. Order can change even when IDs agree.

## Try the search in Rust

Run **`cargo notebooks trolley`** for [lesson 39](notebooks.md).
On the bundled 128 products, change `places` from 5 to 4 in step 4.
The Dolly Girl lunch bag makes the Int8 list but misses the Float32
list. Compare `index.svg`, `shortlists.csv` and `recall.svg`.

For a single shopper, start offline with
[128 products](embeddings.md#search-only-eligible-products).
The second command works after you
[prepare the full catalog](candidates.md#run-the-larger-catalog)
with `cargo xtask retail --all-items`. Each extract has its own IDs.

```sh
cargo run --locked --no-default-features --example active_products
cargo run --locked --release --no-default-features --example active_products -- \
  --data data/shopping/retail-full --shopper 0 --top-k 50
```

Add `--precision int8` to the full example. Look for `both` beside
the tape (**812**) and `refill` beside the bag. The command prints
the ranking without looking up future purchases.

To see **why the bag matched**, add `--sparse --explain 1215` to
the full example. In Float32, “bag” contributes 0.08321, “design”
0.04277, “jumbo” 0.02015 and “spaceboy” 0.07391 to a cosine of
**0.22003**. [See how to read the contributions](csr-cosine.md#which-words-put-the-bag-ahead).

The example [looks up shopper 0 directly](retail.md#look-up-one-shopper).
All **115** products they bought earlier contribute to the query, even
though none can appear in the result.

```rust,ignore
{{#include ../examples/active_products.rs:search}}
```

`eligible` holds **sorted, unique row IDs** in the existing index.
Reuse the vector for the next shopper. If all requests share one list,
use [streaming or batch search](embeddings.md#search-only-eligible-products)
to validate it once.

Why does `starts_with` hold? The score of a product depends on its
vector and the query. Removing another product cannot change that
score or the rule that smaller IDs win ties. Every eligible product
in the global top 50 therefore comes before every refill. Cut Within
back to the number of results After actually returned, and
[the two lists agree](contributing.md#what-lean-checks).
This can change when [two searches vote](hybrid-stock.md#try-three-products).

## How deep is the gain?

**Recall@50 ↑ rose from 4.04% to 6.62%** in the main comparison,
Float32 in October–November. The gain was **2.58 percentage points**
(paired 95% interval: **2.32 to 2.88**). Of 1,706 returning buyers,
634 gained at least one hit and 1,072 saw no change in their hit count.

How much space do you have? The first **five** places gained no
hits. The first **ten** gained just **four**. At 30 places the gain
reached **359**, and at 50 it reached **1,134**. For a ten-item page,
look at NDCG@10, which rewards earlier hits. For a larger pool that
feeds a [second ranker](candidates.md), the later hits matter too.

**How many suggestions were useful?** Returning buyers received
45,949 extra suggestions. For each buyer, divide hits by the number
of products shown, with zero for an empty list. This gives a different
answer: mean **precision@50 ↑ fell from 3.82% to 2.96%**. More of the
shopping list turned up, but a smaller share of the suggestions matched.
We checked precision after seeing the list lengths.

<div class="tr-figures">
<img src="assets/benchmark-dense-filter-recall.svg" loading="lazy" alt="Mean recall@50 ↑ rose for both windows and index types. October Float32: 0.04041 to 0.06625.">
<img src="assets/benchmark-dense-filter-ndcg.svg" loading="lazy" alt="Mean NDCG@10 ↑ barely changed. October Float32: 0.05198 to 0.05213.">
</div>

{{#include ../design/dense-filter-scores.md}}

Higher is better. Each buyer has equal weight. **Δ** means Within
minus After. For each interval we drew 10,000 samples of buyers
with replacement, keeping each buyer’s two results together.
The intervals estimate uncertainty in the mean difference under
buyer resampling within that window.

## What counts as a purchase?

We used D. Chen’s [UCI Online Retail](https://doi.org/10.24432/C5BW33)
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
The catalog and its descriptions were known before April 2011.
The extract has **302,614 distinct shopper–product–day events**.
A recent sale is a clue about the assortment. This dataset doesn’t
tell us what was in stock.

We turned each description into a [TF-IDF vector](features.md) with
1,808 coordinates. Each day a shopper bought a product contributes
one copy of its vector to the shopper’s profile. We normalize the sum
and compare it to each candidate by cosine. **All earlier purchases**
help build the profile, including products we can’t recommend again.

| Next 61 days | Earlier shoppers | Returning buyers | Active products | Eligible / all later purchases |
| --- | ---: | ---: | ---: | ---: |
| Aug–Sep | 3,138 | 1,290 | 1,363 | 15,140 / 33,459 |
| Oct–Nov | 3,602 | 1,706 | 1,551 | 25,731 / 47,453 |

The main scores count **every distinct later purchase per buyer**,
including repeats and inactive items. For shopper 0, only 17 of 29
could be recommended. Changing the denominator to 17 makes the
same two hits worth **2/17**.

Two checks on recall@50, **After → Within**. The last column shows
precision on the original lists.

* **Positive scores:** drop suggestions with zero similarity. Keep
  every later purchase in the denominator.
* **Eligible labels:** keep the original suggestions but count only
  reachable purchases. This leaves 1,168 buyers in August and 1,587
  in October.

{{#include ../design/dense-filter-checks.md}}

In October Float32, dropping zero scores changed neither recall value.
Restricting the denominator to reachable purchases raised both:
**8.32% → 13.71%**. The same two rankings answer different questions.

For list sizes we also count shoppers who never returned. **Short**
means fewer than 50 results. **Distinct products** counts each product
once across all lists. A **hit** is one shopper–product match.

{{#include ../design/dense-filter-lists.md}}

## Time and memory

In October, Within scored **5,447,715** shopper–product pairs instead
of **10,362,954**. It also built and checked the list of eligible IDs
on every call. The two policies return different numbers of results.

On one Apple M5 Pro CPU caller, Float32 warm time per shopper fell
from **3.63 to 1.75 ms**. With Int8 it fell from **76.75 to 50.69 µs**.
Within took less time in all six warm pairs and all six p99 pairs
at each precision. These are costs for two different recommendations.
For a comparison that holds the answers fixed, see [Dense vs CSR](csr-cosine.md#compare-two-serving-paths).

<div class="tr-response" data-dense-costs role="group" aria-label="Compare six pairs of October search times and peak memory readings" hidden>
<template><!--
{{#include ../design/dense-filter-costs.json}}
--></template>
</div>

<div class="tr-figures">
<img src="assets/benchmark-dense-filter-warm.svg" loading="lazy" alt="Warm milliseconds per shopper ↓ using one caller, including the availability checks and returning the list.">
<img src="assets/benchmark-dense-filter-p99.svg" loading="lazy" alt="Time for 99% of calls to finish ↓ measured in separate latency processes.">
</div>

**Peak RAM changed little.** The median paired difference was
**+0.34 MiB** for Float32 and **−0.09 MiB** for Int8. A smaller index
alone need not lower the peak during data preparation.

**Index storage** counts the product coordinates and one length per
row. The index stays the same size for After and Within. The active
IDs take **12,408 bytes**. Within reserves another **12,408 bytes**
for the current shopper. **Peak RAM** includes the entire process:
preparing the data, building the index, checking answers and serving.
Even the Int8 worker builds Float32 vectors before packing them.
Only **12,764** of the **5,201,616** product coordinates are nonzero.
[What if we keep the catalog sparse?](csr-cosine.md)

<div class="tr-figures">
<img src="assets/benchmark-dense-filter-index.svg" loading="lazy" alt="Logical index size ↓ is 20,829,480 bytes for Float32 and 5,224,632 bytes for Int8.">
<img src="assets/benchmark-dense-filter-ram.svg" loading="lazy" alt="Peak resident memory ↓ in MiB through process exit, including preparation.">
</div>

Use the median of six processes for each side. **Paired Δ** subtracts
After from Within inside each round first, then takes the median.
For example, the two Float32 p99 medians are 3.30 and 2.15 ms, but
the median of the six paired changes is **−1.64 ms**.
**↓** means lower is better; **↑** means higher is better.

{{#include ../design/dense-filter-costs.md}}

## Replay offline

```sh
cargo xtask dense-filter --archive --quality-only
cargo xtask dense-filter --archive
cargo xtask dense-filter --archive --json > dense-filter.json
```

The first command needs just the two ranking traces. It reconstructs
eligibility, checks the rankings and recomputes the buyer scores and
intervals. The next two also check and summarize the recorded clocks.
To rebuild the rankings from the CSVs without timing any searches,
replace `--archive` in the first command with
`--full data/shopping/retail-full`. See the
[protocol, inputs and fresh-run commands](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/tree/main/benchmarks#fill-a-recommendation-list).
