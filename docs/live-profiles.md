# Start with a shopper ID

Yesterday the shop had no suggestions for shopper 3976. Today it
recommends a zinc candle holder. A week later the list is empty
again. What changed?

<img class="tr-cover" src="assets/live-profiles.webp" width="1200" height="400" alt="A wren feeds a single ticket into a hand press. A strip of paper comes out with a spotted bag, a teapot and a clock.">

Run this from the repository root. The example reads the bundled
128 products and their purchase history. It needs no trained model.

```sh
{{#include ../design/start.txt:live}}
```

The three requests are **0, 3976, 0**. The first and last return the
same five products: **53, 22, 120, 27, 74**. Look between them:

```csv
row,shopper,status,rank,item,cosine,description
1,3976,no_profile,,,,
```

That line keeps the request in its original position. `row` starts at
zero. `rank` starts at one and is blank when there’s no suggestion.

## Move the date

Select **364**, then **365**. The cutoff excludes purchases on the
day itself. On day 364, shopper 3976 bought a red hanging heart
candle holder (22) and a white one (125). Starting on day 365, the
shop can use both names to find similar products. It excludes the
two the shopper already bought.

<div class="tr-response" data-live-list role="group" aria-label="Preview a recommendation request and its 64-bit buffer budget" hidden>
<template><!--
{{#include ../design/live-shoppers.json}}
--></template>
</div>

The shop considers a product **active** if anyone bought it in the
previous seven days. That’s a proxy for availability. The extract
ends on day 364. Moving from day 371 to **372** removes the last
recorded sales from that window.

| Before day | Earlier products | Active and unseen | First result for 3976 |
| --- | ---: | ---: | --- |
| 304 · 1 Oct | 0 | 126 | `no_profile` |
| 364 · 30 Nov | 0 | 119 | `no_profile` |
| 365 · 1 Dec | 2 | 115 | 116 · cosine 0.84013 |
| 371 · 7 Dec | 2 | 104 | 116 · cosine 0.84013 |
| 372 · 8 Dec | 2 | 0 | `no_candidates` |

* **`no_profile`**: there’s no usable query. A new shopper could
  see a list of [popular products](retail.md) instead.
* **`no_candidates`**: the shopper has a profile, but nothing qualifies.
  A different ranking model cannot fix an empty assortment.
* **`no_positive`**: with `--positive-only`, candidates exist but none
  has a cosine above zero. [Try shopper 598](#stop-at-the-last-positive-score).
* **`ok`**: each result has an ID, a cosine and the original description.
  A cosine of zero is a valid result. Higher similarity comes first.

Try **row 0**, day **304** and **Top 4**. Switch to Int8. The lunch
bag replaces the cake stand in fourth place. [See which words made
the difference](csr-cosine.md#which-words-put-the-bag-ahead). The
viewer takes prefixes of the Rust example’s top ten. Copy the flags
below it into the command after `--` to get the CSV at full precision.

## Stop at the last positive score

Should a shop suggest a doormat just because it has the smallest ID?
By default a top-50 request fills every available place, even when the
remaining products tie at zero. To keep only positive matches, run:

```sh
{{#include ../design/start.txt:positive}}
```

Look at the last three lines:

```csv
0,9,ok,36,94,0.050343673319773595,SET 3 PAPER VINTAGE CHICK PAPER EGG
1,598,no_positive,,,,
2,3976,no_profile,,,,
```

* **9** gets 36 products. Remove `--positive-only` and the doormat
  comes back at rank 37. [Compare ranks 36 and 37](inverted-cosine.md#follow-one-word).
* **598** has a profile and eligible products, but none of their names
  share a word with the profile. Try a [different source of suggestions](shoppers.md).
* **3976** hasn’t bought anything yet. Removing the flag won’t change that.

In Rust, call `search.set_positive_only(true)` on a
[`SparseCosineSession`](csr-cosine.md#keep-only-positive-matches).
The option works with both layouts, including Int8. The caller reserves
the same space because every candidate might have a positive score.

### How often does a list get shorter?

For **all earlier shoppers** on day 304, Full → Positive at 50 places.
“Shortened” counts lists that lost at least one result. “Now empty”
counts the subset that lost every result. CSV bytes include the header,
descriptions and empty requests.

{{#include ../design/positive-cosine.md}}

<div class="tr-figures">
<img src="assets/benchmark-positive-cosine-divisions.svg" loading="lazy" alt="Cosine divisions ↓ on 2,877 products: 5,447,715 to 3,140,031 in Float32 and 3,140,011 in Int8.">
<img src="assets/benchmark-positive-cosine-csv.svg" loading="lazy" alt="CSV bytes ↓ by 16.05% on 128 products and 0.32% on 2,877 products at both precisions.">
</div>

On the larger catalog, **42.36%** of eligible dots were zero. Skipping
their division cut the output by only **0.32%**: most shoppers already
had 50 positive results. On the small catalog, **1,574 of 3,351** lists
got shorter. Allow a fallback if the display needs a fixed number of items.

Each retained result matched the original rank, product ID and score
bits. Both modes made zero heap requests during the search passes.
This measures work and output size. For response time, the
[layout timings](inverted-cosine.md#when-does-the-switch-pay-off) use
full lists. For purchase outcomes, see the [separate recall check](dense-filter.md#what-counts-as-a-purchase).

[Reproduce the prefix and CSV checks](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/retail-runner.md#check-positive-cosine-lists)

## Build the query in Rust

The [complete example](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/live_shoppers.rs)
fits TF-IDF on catalog names. Each product is a sparse row of word
weights. Count distinct purchase days for each product, multiply by
those rows and normalize the sum to length one. A product bought on
three days contributes three times its word weights.

For example, imagine just two products and four words:

```rust,ignore
use tabrivet::matrix::CsrMatrix;

let items = CsrMatrix::from_sorted_rows(4, [[(2, 3.)], [(3, 8.)]])?;
let mut product = items.product_session(32)?; // four slots × eight bytes
let visits = [(0, 2.), (1, 1.)];
assert_eq!(product.row(&visits)?, [(2, 6.), (3, 8.)]);
assert_eq!(product.normalized_row(&visits)?, [(2, 0.6), (3, 0.8)]);
```

The input IDs select **products**. The output IDs select **words**.
The raw row has length √(6² + 8²) = 10. `normalized_row` computes
the product and division in one reusable buffer. Call it directly
when you only need the normalized answer.

| Rust SDK | What to pass or keep |
| --- | --- |
| `items.product_session_bytes()?` | Eight bytes per output column, including empty columns. |
| `items.product_session(max_bytes)?` | One `ProductSession` for each caller. A short budget fails before reservation. |
| `product.row(weights)?` | Sorted, unique product IDs in range and finite nonzero `f32` weights. Negative weights work too. |
| `product.normalized_row(weights)?` | A borrowed slice of sorted `(u32, f32)` pairs. An empty input, cancellation or underflow can leave it empty. |
| `product.buffer_bytes()` | Actual retained capacity, separate from the shared product matrix. |

Use the slice before the next mutable call. After a validation or
overflow error you can use the same session again. Each nonempty
input scans the output width. For a very wide vocabulary with only a
few matches, compare [an owned sparse product](features.md#choose-a-matrix).

## Reserve space once

Share the [event index](retail.md#work-from-events-alone), the active
products and the search index. Build the list of active products once
for the entire window:

```rust,ignore
{{#include ../examples/live_shoppers.rs:events}}
```

The [loader](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/retail/counts.rs)
uses [one-pass CSV import](purchase-csv.md#what-does-one-import-allocate).
Use `--max-events 79150` to cap input at the size of the bundled file.
The input limit and the caller’s byte budget apply at different steps.

All four combinations of layout and precision build the same Float32
profile. The [example](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/live_shoppers.rs)
keeps one original matrix for this step:

* For Float32 rows, `index.float_items()` borrows the product weights.
* When converting Float32 rows into [word lists](inverted-cosine.md#borrow-the-lists-in-rust),
  `index.into_inverted_with_items(limit)?` returns the word index and
  `Some(items)`. It moves the original rows back to you without copying.
* For Int8, both methods return `None` for the original weights. Keep
  the matrix passed to `SparseCosineIndex::quantized(&items)?`.

With either layout, check the total before reserving caller buffers:

```rust,ignore
{{#include ../examples/live_shoppers.rs:reserve}}
```

For day 304 on a 64-bit machine, 126 of the 128 products are active.
The profile has 233 possible words.

| Per caller, five suggestions | Float32 bytes | Int8 bytes |
| --- | ---: | ---: |
| Purchase counts and result slots · 128 × 12 | 1,536 | 1,536 |
| Profile · 233 × 8 | 1,864 | 1,864 |
| Eligible IDs · room for all 126 | 1,008 | 1,008 |
| Search heap and results · 5 × 40 | 200 | 200 |
| Product rows · 233 query coordinates | 932 | 233 |
| **Total with product rows** | **5,540** | **4,841** |
| Word lists · 128 sums instead of query coordinates | 1,024 | 512 |
| **Total with word lists** | **5,632** | **5,120** |

In the [preview](#move-the-date), change **Search by** from **Product
rows** to **Word lists**. The rankings stay the same, but the caller
needs more room. Try the exact Float32 budget:

```sh
cargo run --quiet --locked --no-default-features --example live_shoppers -- \
  --before 304 --shopper 0,3976,0 --top-k 5 --inverted --max-bytes 5632
```

Try `--max-bytes 5631` with this command. The example reports
the shortfall before writing any CSV. The limit covers these buffers,
excluding the shared data, request IDs, CSV writer, stack and allocator
overhead. A different day can change the active list. For a changing
assortment, reserve enough IDs for the largest one you will serve.

For less space, add `--tile-products 32` to the `--inverted` command
above. Change `--max-bytes` to **4864** for Float32 or **4736** for
Int8. The same five results now use 32 sums instead of 128. [Inspect
the extra list lookups](inverted-cosine.md#reuse-32-product-sums).

## Pass the slices along

```rust,ignore
{{#include ../examples/live_shoppers.rs:suggest}}
```

`histories.row` returns counts strictly before the cutoff. The
[eligibility helper](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/retail/active.rs)
subtracts those IDs from the sorted active list. All purchases still
contribute to the profile. Give `search_within` the remaining product
IDs in ascending order with no duplicates. Read the borrowed results
before the next search.

## Does reusing the buffers help?

**For avoiding heap activity, yes.** Over 13,906 requests, the
borrowed path made no allocations, reallocations or frees after
setup. **For latency, the change fell short.** With 2,877 products
and Float32, the median paired reduction in warm time was **3.11%**.
We set a **10%** minimum before measuring.

Both paths start with an ID and rank up to 50 active, unseen products.
**Owned** builds and drops two one-row matrices per request with
`history_for`, `mul_sparse` and `normalize_rows`. **Borrowed** uses
the sessions above. Both reuse the eligible IDs buffer and the search
session. Neither caches a shopper’s profile. All **695,030** ranked
IDs and scores matched bit for bit across the four comparisons.
These timings used product rows and a full `PurchaseLog`. The current
example also saves [a copy of the product matrix](retail.md#how-much-memory-does-the-index-keep)
when it loads the events. The separate [word list timings](inverted-cosine.md)
start with a ready-made profile.

### Where did the bytes go?

Read **Owned → Borrowed**. Each allocation probe counts one pass
over shoppers with a purchase before 1 October. Heap requests include
reallocations. Allocated bytes include positive growth. Caller bytes
are the buffers that stay reserved between requests.

{{#include ../design/live-profiles-heap.md}}

<div class="tr-figures">
<img src="assets/benchmark-live-profiles-heap.svg" loading="lazy" alt="Cumulative allocated MiB ↓ per pass. Owned allocated 7.17 MiB on 128 products and 73.03 MiB on 2,877. Borrowed allocated zero.">
<img src="assets/benchmark-live-profiles-caller.svg" loading="lazy" alt="Retained KiB per caller ↓. Both precisions require 3,400 additional bytes for 128 products or 48,988 for 2,877.">
</div>

How can a process allocate over 73 MiB and peak near **16 MiB**?
Owned releases each row after the request. The cumulative count
includes space the allocator can reuse. Borrowed keeps **48,988
extra bytes** per caller on the larger catalog, even between calls.
With 100 callers that would add about **4.67 MiB** of buffer capacity.

<img src="assets/benchmark-live-profiles-ram.svg" loading="lazy" alt="Peak RAM ↓ through process exit. All eight medians are between 16.34 and 16.50 MiB.">

### How long did one shopper wait?

Choose **Warm shopper** to see the average per call in a timed loop.
Choose **p99** for the time by which 99% of calls finished in a
separate latency process. **Caller setup** covers reserving the
buffers. **Load and prepare** includes building the log and index.
Wall time and peak RAM cover the whole process, including verification.

<div class="tr-response" data-live-costs role="group" aria-label="Compare owned matrices with borrowed sessions across six paired rounds" hidden>
<template><!--
{{#include ../design/live-profiles-costs.json}}
--></template>
</div>

<div class="tr-figures">
<img src="assets/benchmark-live-profiles-warm-2877.svg" loading="lazy" alt="Warm µs per shopper ↓ on 2,877 products. Float32: 30.31 to 29.38. Int8: 29.84 to 28.80.">
<img src="assets/benchmark-live-profiles-p99-2877.svg" loading="lazy" alt="Shopper p99 in µs ↓ on 2,877 products. Float32: 45.39 to 40.14. Int8: 45.61 to 40.18.">
<img src="assets/benchmark-live-profiles-warm-128.svg" loading="lazy" alt="Warm µs per shopper ↓ on 128 products. Float32: 5.68 to 5.22. Int8: 5.79 to 5.31.">
<img src="assets/benchmark-live-profiles-p99-128.svg" loading="lazy" alt="Shopper p99 in µs ↓ on 128 products. Float32: 9.03 to 6.93. Int8: 9.52 to 7.36.">
</div>

Each chart has its own linear scale. The two versions ran in pairs
on one CPU caller on an [Ubuntu VM](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/retail-runner.md#check-the-live-profile-comparison).
Borrowed won all six warm pairs and all six p99 pairs in each
workload. Its setup took longer in every pair. None reached the warm
time target. The [ready-made query study](csr-cosine.md#compare-two-serving-paths)
used another CPU, so subtracting the two studies’ times cannot tell
you how much the projection costs.

<details>
<summary>All medians, paired changes and win counts</summary>

**↓ Lower is better · ↑ Higher is better.** Each side is the median
of six fresh processes. Paired Δ is the median of the six differences,
Borrowed minus Owned. For the warm change percentage, divide that
difference by the Owned median. 1,000 ns = 1 µs.

{{#include ../design/live-profiles-costs.md}}

</details>

## Replay offline

```sh
cargo xtask live-profiles --archive
cargo xtask live-profiles --archive --json > live-profiles.json
```

Inspect `probes` for all five heap counters and `workloads` for every
paired reading. The [study record](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/tree/main/benchmarks#build-a-profile-on-request)
links the data license, extraction, reference answers, decision rules
and fresh-run commands.
