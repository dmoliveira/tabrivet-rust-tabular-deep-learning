# Skip empty product cells

<img class="tr-cover" src="assets/csr-cosine.webp" width="1200" height="400" alt="A wren carries a button from a mostly empty sorting tray to three small compartments holding the same teapot, rocket bag and buttons.">

The shop has **2,877 products** and **1,808 words** in their
descriptions. A dense catalog stores 5,201,616 numbers. Only **12,764**
are nonzero. Can we skip the empty cells and keep the shopping bag
[at rank 38](dense-filter.md#find-the-bag)?

Use **compressed sparse rows** (CSR). For each product, store just
the words that occur and their weights. An offset tells us where
each product starts. We still visit every eligible product, including
those that share no words with the shopper.

## Try three products

Suppose the shopper has a positive weight for the first column only.
Product 0 matches, product 1 shares no columns, and product 2 points
in the opposite direction. If product 0 is unavailable, a zero score
is now the **best** match.

```rust,ignore
use tabrivet::{matrix::CsrMatrix, ranking::SparseCosineIndex};

let items = CsrMatrix::from_sorted_rows(4, [
    vec![(0, 3.)], vec![(2, 1.)], vec![(0, -2.)],
])?;
let index = SparseCosineIndex::new(items)?;
let mut shopper = index.session(2, 1024)?;
let query = [(0, 1.)];
assert_eq!(shopper.search(&query)?, [(0, 1.), (1, 0.)]);
assert_eq!(shopper.search_within(&query, &[1, 2])?, [(1, 0.), (2, -1.)]);
```

Each pair in a **query** holds a column ID and a weight. Each pair
in a **result** holds an original product ID and its cosine. Higher
scores come first. Tied scores favor smaller product IDs.

Use a **product × feature** matrix. Each row and query needs at
least one nonzero value. Supply sorted, unique feature IDs and
finite nonzero weights. The eligible product IDs also need to be
sorted and unique. An empty list still requires a valid query.

For the [runnable example](embeddings.md#keep-sparse-product-vectors-sparse),
compare the same shopper with and without `--sparse`:

```sh
cargo run --locked --no-default-features --example active_products
cargo run --locked --no-default-features --example active_products -- --sparse
```

Both commands use the bundled 128 products. They return IDs **53,
22, 120, 27, 74**. Add `--precision int8` to both and the last two
products switch places. Rounding changes their order. Storage doesn’t.

## Which words put the bag ahead?

Ask for the words behind a recommendation. On the bundled catalog,
**74** is a Dolly Girl lunch bag. Run both commands, then try **27**
for the cake stand.

```sh
cargo run --locked --no-default-features --example active_products -- --sparse --explain 74
cargo run --locked --no-default-features --example active_products -- --sparse --explain 74 --precision int8
```

| Shared word | Float32 | Int8 |
| --- | ---: | ---: |
| bag | +0.098196 | +0.098309 |
| design | +0.046809 | +0.046326 |
| lunch | +0.102172 | +0.102406 |
| **Lunch bag cosine ↑** | **0.247177** | **0.247041** |
| **Cake stand cosine ↑** | **0.247544** | **0.246680** |

The lunch bag **loses** 0.000136 in similarity after rounding. It
moves ahead because the cake stand loses 0.000863. Try step 4 in
[lesson 39](notebooks.md) to see both sets of words.

For each shared column, multiply the shopper’s weight by the product’s
weight, then divide by the lengths of **both complete vectors**.
The cake stand shares “red” and “retrospot”. Its other words still
affect the length. Int8 uses the rounded codes throughout.

```rust,ignore
{{#include ../examples/active_products.rs:explain}}
```

`explain` visits shared nonzero columns in order. Opposite signs give
negative contributions. A disjoint pair emits none. The return value
matches the original score bit for bit: the search divides once
after adding the products. A sum of separately rounded contributions
can differ slightly. Removing a word and recomputing the lengths
would answer a different question.

## Follow the words

Instead of asking each product “which words do you have?”, ask each
word “which products use you?”. That list of products is a **posting
list**. Switch `--sparse` to `--inverted` and try shopper 9:

```sh
cargo run --locked --no-default-features --example active_products -- \
  --inverted --shopper 9 --top-k 50 --explain 0
```

The query has **26 words**. Their lists contain **101 entries**, but
some products occur on several lists. Only **42 distinct products**
appear. Of these, 36 are eligible. What fills the last 14 places?

Products with no shared words score zero. The smallest eligible ID
among them, **0**, wins place **37**. `--explain 0` prints the score
without any word contributions. On signed inputs, a zero can even
beat a product that shares a feature with the query.

[Walk the 26 lists one at a time](inverted-cosine.md#follow-one-word)
or [compare the measured costs](inverted-cosine.md#when-does-the-switch-pay-off).

```rust,ignore
let bytes = index.inverted_bytes()?;
let words = index.into_inverted(bytes)?;
let mut search = words.session(50, words.session_bytes(50)?)?;
let (features, visits) = words.posting_counts(query)?;
let hits = search.search_within(query, &eligible)?;
```

The conversion consumes the row index. Its budget covers the new
index, including the original vector lengths. Both layouts coexist
briefly during conversion. If you also build [profiles on demand](live-profiles.md),
keep the original product matrix for projection.

Each caller needs one sum per product: **8 bytes** for Float32 or
**4 bytes** for Int8, plus the same heap and results. Searches visit
the full lists for the query’s nonzero features. A product can receive
a partial sum even when excluded. Only eligible IDs enter the ranking.
For just a few eligible products, a row index can read less data.

## When does CSR save space?

Select **Last saving**, then **One more**. The two indexes now take
exactly the same space. Try **No zeros**. With a column ID for every
value, CSR costs more. **Retail** restores the original nonzero count.

<div class="tr-response" data-csr-budget role="group" aria-label="Estimate catalog storage and one caller’s sparse workspace" hidden>
<template><!--
{{#include ../design/csr-cosine-budget.json}}
--></template>
</div>

On a 64-bit target, each Float32 coordinate takes **4 bytes** in a
dense row or **8 bytes** with its column ID in CSR. Int8 uses **1**
or **4 bytes** respectively, including padding. CSR also stores an
8-byte offset per product and one at the end. Both indexes store an
8-byte length for each product.

| 2,877 products × 1,808 columns | Float32 | Int8 |
| --- | ---: | ---: |
| Stored cells in Retail | 12,764 | 12,764 |
| Most stored cells that still save space | 2,597,929 | 1,294,647 |
| Dense index bytes ↓ | 20,829,480 | 5,224,632 |
| CSR index bytes ↓ | 148,152 | 97,096 |
| One top-50 CSR session, bytes ↓ | 9,232 | 3,808 |

For Int8, count cells **after** rounding: tiny values can disappear.
Here every product term survived. These are logical sizes. They
exclude shopper profiles, eligibility lists, spare capacity and the
rest of the process. The slider changes the storage calculation only.

## Share one index

Create a session for each caller. The session expands **one** query
to the width of the catalog. For Float32 that takes 1,808 × 4 =
**7,232 bytes**. A slot costs 24 bytes in the selection heap and
16 bytes in the result list. With 50 slots that adds **2,000 bytes**.
Choose `k` from 1 to 65,536. The session reserves at most one slot
per product.

```rust,ignore
let required = index.session_bytes(50)?;
let mut search = index.session(50, 1 << 20)?; // 1 MiB per caller
let hits = search.search_within(profiles.row(i)?, &eligible)?;
```

Read `hits` before the next search. Borrowing the result lets the
session reuse the same buffers. If two shoppers need different
assortments, change the ID slice. The index stays shared.

We checked one additional pass per catalog and precision with an
allocation counter. Across **13,906 requests** the sparse search
made **zero allocations, reallocations or frees**. The caller had
already reserved the session and its eligible-ID list. Creating
those buffers and collecting owned lists are separate costs.

What if the request gives you just a shopper ID? [Build the query
as you go](live-profiles.md). The same Float32 product matrix can
serve both the projection and the cosine search.

## Stream a group of shoppers

When everyone can buy the same products, pass the whole CSR matrix
and a single ID list. The session checks the IDs once and uses the
same buffers for every row. Each call to your function gets a row
number and a borrowed list. An error stops delivery immediately.

```rust,ignore
search.search_each_within(&profiles, &eligible, |row, hits| {
    for &(item, score) in hits {
        csv.serialize((row, item, score))?;
    }
    Ok(())
})?;
```

Each row must be nonempty, and the profile width must match the
catalog. These checks run before the first result. With no eligible
products you still get one empty list per shopper. For owned lists,
`search_batch_within` takes the same arguments with an
[output budget](embeddings.md#find-neighbors-for-many-rows) in place of
the callback. Try step 7 of **`cargo notebooks trolley`**: compare
all 3,351 Int8 lists with the dense results, including every score bit.

## Why can we omit zeros?

Float32 multiplies in column order after widening to f64.
[Int8](embeddings.md#pack-a-smaller-index) rounds each vector
independently and sums integer products. Both divide by the product
of the two lengths. The [arithmetic checks](contributing.md#what-lean-checks)
cover skipped zero codes and the sign of zero for disjoint vectors.

For unnormalized f32 dot products, compare [a sparse posting list](features.md).
For many dense queries with a shared assortment, try
[tiled search](embeddings.md#search-only-eligible-products).

## Keep only positive matches

The default search can fill a place with a zero or negative score.
To leave it empty instead, use the same session and query as above:

```rust,ignore
shopper.set_positive_only(true);
assert_eq!(shopper.search(&query)?, [(0, 1.)]);
assert!(shopper.search_within(&query, &[1, 2])?.is_empty());
assert_eq!(shopper.explain(&query, 2, |_| Ok(()))?, -1.);
shopper.set_positive_only(false);
```

This keeps the exact prefix with **cosine > 0**. Both lengths are positive,
so the search can skip division and heap insertion when the completed
dot product is zero or negative. A negative weight can still help:
`(−2) × (−3)` adds six. Contributions can also cancel. Int8 applies
the rule to the dot of the rounded codes, so a tiny match may disappear.

The setting applies to subsequent single, batch and streaming searches.
An empty list is a valid answer. All input checks, the worst-case output
budget and the session buffers still apply. `explain` works for any
product, including one that dropped out.
[See how often that happens](live-profiles.md#how-often-does-a-list-get-shorter).

If the issue is memory, [cap the number of product sums](inverted-cosine.md#reuse-32-product-sums)
in an inverted session instead. Tiling keeps even the zero and negative
matches unless you also request a positive prefix.

## Compare two serving paths

Both paths take the same TF-IDF rows, [shopper histories and eligible
products](dense-filter.md#what-counts-as-a-purchase) on 1 October 2011.
**Dense** expands the catalog and all shopper profiles. **CSR** keeps
both sparse. Each path must reproduce every product ID and every bit
of the Float32 or Int8 search result. No later purchases enter this test.

| Products | Words | Shoppers | Eligible pairs per pass | Results per pass |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 233 | 3,351 | 385,429 | 167,415 |
| 2,877 | 1,808 | 3,602 | 5,447,715 | 180,100 |

Why fewer than 50 results per shopper on average in the smaller
catalog? Some have already bought nearly everything. One has only
**ten** eligible products. A product with zero similarity still
counts as a result.

**Use CSR for the large Float32 catalog.** All 180,100 IDs and
cosines matched, including the bag at rank 38. With the shopper
profiles ready, median warm time fell from **2,275.14 to 27.09 µs**
per shopper. Throughput rose from **440 to 36,912 shoppers/s**.
These are paired tests on a single CPU caller on an
[Ubuntu VM](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/retail-runner.md#check-the-two-hosted-comparisons).
Use this comparison for storage and serving cost. The
[earlier Mac experiment](dense-filter.md) asked which products should
be eligible and returned different lists.

### What stays in memory?

Each cell below shows **Dense → CSR**. The first two columns of
byte counts are shared across callers. Both methods keep the active
IDs and a second list for eligible products. CSR also keeps one
session per caller. Dense allocates its search buffers on demand.

{{#include ../design/csr-cosine-storage.md}}

<div class="tr-figures">
<img src="assets/benchmark-csr-cosine-storage.svg" loading="lazy" alt="Logical size of the catalog index and shopper profiles in MiB ↓. The exact byte counts appear in the table.">
<img src="assets/benchmark-csr-cosine-ram.svg" loading="lazy" alt="Process peak RAM in MiB ↓, including data preparation and verification, for Dense and CSR at each precision.">
</div>

Peak RAM includes the whole process through exit: loading events,
building histories and profiles, checking inputs, setting up the index
and serving. **Logical storage** counts the final vectors and lengths.
An Int8 index still starts from Float32 input. Shopper profiles use
Float32 in both cases; the index rounds one query on each request.

On 2,877 products, the Float32 process peaks fell from **54.22 to
16.67 MiB**. The median saving within a pair was **37.52 MiB**.
On 128 products the logical vectors shrank but both paired peaks
rose slightly: +0.24 MiB for Float32 and +0.02 MiB for Int8.

### How long does a search take?

Choose **Warm shopper** for the mean time per request over all timed
passes: 13,404 calls on the small catalog or 3,602 on the large one.
Choose **p99** for the time by which 99% of calls finished. The two clocks
run in separate processes. Pick a round to compare the two methods
side by side. Within one workload and measure, the scale stays fixed.

<div class="tr-response" data-csr-costs role="group" aria-label="Compare dense and sparse serving time, throughput and peak memory for two catalogs" hidden>
<template><!--
{{#include ../design/csr-cosine-costs.json}}
--></template>
</div>

<div class="tr-figures">
<img src="assets/benchmark-csr-cosine-warm-2877.svg" loading="lazy" alt="Warm microseconds per shopper ↓ on 2,877 products, using one pass of 3,602 queries.">
<img src="assets/benchmark-csr-cosine-p99-2877.svg" loading="lazy" alt="Shopper p99 in microseconds ↓ for both precisions on 2,877 products.">
<img src="assets/benchmark-csr-cosine-warm-128.svg" loading="lazy" alt="Warm microseconds per shopper ↓ on 128 products, using four passes of 3,351 queries.">
<img src="assets/benchmark-csr-cosine-p99-128.svg" loading="lazy" alt="Shopper p99 in microseconds ↓ for both precisions on 128 products.">
</div>

Read each chart on its own scale. The table gives nanoseconds for
warm calls and percentiles: **1,000 ns = 1 µs**. Setup includes
converting the matrices, building the index and reserving buffers.
The warm clock includes building and checking the eligible ID list,
scoring products and consuming the results.

CSR won every warm and p99 pair at both sizes and precisions. For
the large catalog, Float32 p99 fell from **2,345.05 to 35.14 µs**.
Switch to Int8: dense time falls substantially, but the two sparse
paths take almost the same time here. Keep Float32 when the original
ranking matters.

**↓ Lower is better · ↑ Higher is better.** Each side shows the median
of six fresh processes. **Paired Δ** is the median of the six
differences, CSR minus Dense, computed within each round.

{{#include ../design/csr-cosine-costs.md}}

## Replay offline

```sh
cargo xtask csr-cosine --archive
cargo xtask csr-cosine --archive --json > csr-cosine.json
```

Inspect `workloads` for the paired observations and `probes` for heap
activity in a separate pass. See the [frozen answers, decision rules
and fresh-run commands](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/tree/main/benchmarks#keep-cosine-rankings-in-csr).
