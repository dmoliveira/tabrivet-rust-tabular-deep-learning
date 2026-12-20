# Follow a word to its products

Shopper 9 has bought six products. Their descriptions contain 26
different words. None appears in **DOORMAT RED RETROSPOT**. Why does
the doormat still make the top 50?

<img class="tr-cover" src="assets/inverted-cosine.webp" width="1200" height="400" alt="A wren pulls a teal thread linking a spotted bag, a yellow teapot and a red doormat.">

Run the example from the repository root with the bundled 128 products:

```sh
{{#include ../design/start.txt:postings}}
```

Look at rank **37**. Product 0, the doormat, has a cosine of **0**.
The explanation has no word contributions. Let’s retrace the search.

## Follow one word

A [sparse product row](csr-cosine.md) tells you which words describe
one product. An **inverted index** answers the reverse question: which
products contain this word? Each word has a **posting list** of product
IDs and weights.

Choose **Bottle**. The search has read two lists so far: “3” and
“bottle”. Next, choose **Cakestand**. Visits go up by two, but the
number of distinct products stays at 14. Both 56 and 88 were already
on the list for “3”. Product 88 is also a past purchase.

<div class="tr-response" data-posting-lists role="group" aria-label="Follow shopper 9’s query word by word and inspect any of the 50 final recommendations" hidden>
<template><!--
{{#include ../design/posting-lists.json}}
--></template>
</div>

**New** and **Again** mean the first or a later visit to an eligible
product. **Excluded** products never enter the ranking. An outline
marks the product at the selected **final** rank if it is on this list.
The slider moves through the original query in column order. The rank
and score always use all 26 words.

| Through word | Visits | Distinct products | Eligible products reached |
| --- | ---: | ---: | ---: |
| 2 · bottle | 14 | 14 | 12 |
| 3 · cakestand | 16 | 14 | 12 |
| 9 · heart | 41 | 29 | 23 |
| 26 · with | 101 | 42 | 36 |

Select **All words**. The shop sold 126 products during the previous
week. After excluding the six earlier purchases, 120 are eligible.
Only 36 of them have a positive score. The other **84** tie at zero.
The smallest 14 IDs fill the remaining places, starting with **0**.
Recent sales stand in for availability in this example.

Compare ranks **36** and **37**. The **Positive only** line shows
which product stays if the shop leaves empty places instead of filling
them with zeros. [Run the shorter list](live-profiles.md#stop-at-the-last-positive-score)
and see what happens when no product shares a word.

Now select rank **15**. Switch from Float32 to Int8. The cookie
cutters (111) and the chocolate sign (127) exchange places. The same
products appear on the lists, but rounding changes the weights:

| Product | Float32 cosine ↑ | Int8 cosine ↑ |
| --- | ---: | ---: |
| 111 · cookie cutters | **0.162015** | 0.161219 |
| 127 · chocolate sign | 0.161306 | **0.161241** |

## Count zero scores across the shop

Run [lesson 40](notebooks.md) with the same 128 products:

```sh
cargo notebooks spool
```

Step 4 writes `visits.csv`, one row per posting visit. Step 5 writes
`scores.csv`, one row per recommendation and precision. In step 6, the
two Float32 searches check each other for **all 3,351 shoppers**. Open
`zeros.svg`. How many slots went to a product that shared no words
with the shopper’s profile?

{{#include ../design/posting-slots.md}}

Each row includes all earlier places. The denominator counts returned
products, so a short list contributes only the places it filled.
At 50, **1,574 shoppers** get at least one zero. About one in five
places on this small catalog depends on the ID tie-break among zeros.
On the larger catalog, it’s **838 of 180,100** (0.47%).
These counts measure overlap with past purchases. To check what people
[bought later](dense-filter.md#how-deep-is-the-gain), we need labels.

## Borrow the lists in Rust

Convert the [row index](embeddings.md#keep-sparse-product-vectors-sparse)
once. The conversion consumes it and keeps the original product IDs,
vector lengths and weights or codes. Check the new index size before
conversion. Allow room for both layouts while it runs.

```rust,ignore
let index_bytes = rows.inverted_bytes()?;
let words = rows.into_inverted(index_bytes)?;
let mut session = words.session(50, words.session_bytes(50)?)?;
let (features, visits) = words.posting_counts(query)?;
let hits = session.search_within(query, &eligible)?;
```

For normal serving, read `hits` before reusing the session. To see
which IDs each word touched, use `posting_lists` without a session.
This is how the [example](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/active_products.rs)
collects the list headers for display and then ranks the products:

```rust,ignore
{{#include ../examples/active_products.rs:trace}}
```

`posting_lists(query)?` validates the whole sparse row before yielding
`(column, ids)` pairs. The ID slices borrow the index. You can stop
early or keep a slice after the iterator is gone. A column can have an
empty list. Int8 skips coordinates that round to zero on either side.
To save the actual lists and the final scores together:

```sh
cargo run --quiet --locked --no-default-features --example active_products -- \
  --inverted --shopper 9 --top-k 50 --trace-json > shopper-9.json
```

`lists` contains `[column, word, product IDs]` triples. `eligible`
contains the sorted candidates. Each entry in `hits` is a product ID
and cosine, in rank order. Use `names[id]` to look up the description.

**Keep the complete eligible list.** On these nonnegative TF-IDF
vectors, sharing a word gives a positive score. For signed vectors,
contributions can cancel or pull a score below zero. A product on no
list can beat one on several. Try the [three-product example](csr-cosine.md#try-three-products).

## How much work does a query do?

**Rows** expands one shopper profile and reads only eligible product
rows. By default **Postings** clears one sum per product, then visits all the
lists for the query’s nonzero words. Each visit adds a weight product
to one sum, even for excluded IDs. Both methods select the best
eligible scores, with smaller IDs first on ties.

The table counts one pass over **3,351 shoppers** on the small catalog
or **3,602** on the large one. A query word counts once per shopper.
A visit counts once per word and product. An overlap counts at most
once per shopper and eligible product.

{{#include ../design/inverted-cosine-work.md}}

Int8 drops **191** query coordinates in the larger catalog. That saves
955 visits, but only **20** eligible pairs lose their last shared
word. A dropped word may have matched an excluded product, or a
product may still match on another word.

## Skip products that cannot score above zero

If you prefer a short list to a zero score, call
`session.set_positive_only(true)` before `session.search(query)?`.
Each product missing from all the query’s lists scores zero. The
Float32 index can skip those products entirely. It clears just the
shared products, adds their contributions in feature order, then
considers each positive sum once. Smaller IDs still win ties.

This shortcut applies to the full catalog with room for all sums, at
least 256 products, and at most one query feature and one posting visit
per 16 products on average. Other searches use the regular scan.

On RetailRocket, the median request with a known item fell from **297
to 21.8 µs**. Median worker peak RAM rose from **157.3 to 162.2 MiB**.
All 246,746 lists matched the original search, including popularity
fallbacks. [See the three pairs and Amazon replay](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/tree/main/benchmarks/atlas_events).

**How often did the index run?** In pass 004, only 1,250 of 14,212
Amazon All Beauty requests had a known last product. Those searches
used **91.82%** of measured request time. Their p95 was **6.875 µs**
versus **0.583 µs** for all requests, including popularity fallback.
Use [search latency](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/bench_atlas/cycles/recommendations.md#latency-by-pass)
to compare index implementations. To fill a list from browsing history,
[try likely next products](repeats.md#try-likely-next-products).

## When does the switch pay off?

For **2,877 products and Float32**, choose Postings if you can spare
**15,784 extra bytes per caller** and **2,956 extra bytes** for the
shared index. On one CPU caller, warm time fell from **20.18 to
15.20 µs** per shopper. Postings won all six warm pairs and all six
p99 pairs. Every returned ID and score matched Rows at the same
precision, including zeros.

<div class="tr-response" data-inverted-costs role="group" aria-label="Compare Rows and Postings across six paired rounds" hidden>
<template><!--
{{#include ../design/inverted-cosine-costs.json}}
--></template>
</div>

**Warm shopper** averages the calls in a timed loop. **p99** is the
time by which 99% of calls finished in a separate latency process.
**Load and prepare** includes building the shopper profiles. **Index
and caller setup** includes the conversion for Postings. On the large
Float32 catalog that setup took **46.52 µs longer** in pairs. Reuse
the converted index across requests.

<div class="tr-figures">
<img src="assets/benchmark-inverted-cosine-warm-2877.svg" loading="lazy" alt="Warm µs per shopper ↓ for 2,877 products. Float32: 20.18 to 15.20. Int8: 20.93 to 15.62.">
<img src="assets/benchmark-inverted-cosine-p99-2877.svg" loading="lazy" alt="Shopper p99 in µs ↓ for 2,877 products. Float32: 27.69 to 22.35. Int8: 26.44 to 23.00.">
<img src="assets/benchmark-inverted-cosine-warm-128.svg" loading="lazy" alt="Warm µs per shopper ↓ for 128 products. Float32: 3.72 to 3.33. Int8: 3.73 to 3.43.">
<img src="assets/benchmark-inverted-cosine-p99-128.svg" loading="lazy" alt="Shopper p99 in µs ↓ for 128 products. Float32: 4.59 to 4.38. Int8: 5.00 to 4.91.">
</div>

Each chart has its own linear scale. Subtract Rows from Postings in
each pair, then take the median. On the primary workload that gives
**−5.03 µs** per warm call, or **−24.93%** of the Rows median.
Subtracting the two separate medians would give a different answer.
The small Int8 case improved by **8.02%**, below the **10%** target.

## Budget the shared index and each caller

For a 64-bit host, read **Rows → Postings**. The profile matrix is
shared. Each caller keeps one vector of eligible IDs and space for 50
heap entries and hits. Rows also reserves one coordinate per word.
Postings instead needs a sum per product: 8 bytes for Float32 or 4
for Int8.

{{#include ../design/inverted-cosine-storage.md}}

<div class="tr-figures">
<img src="assets/benchmark-inverted-cosine-index.svg" loading="lazy" alt="Index KiB ↓. Postings adds about 2% on the large Float32 catalog but over 20% on both small workloads.">
<img src="assets/benchmark-inverted-cosine-caller.svg" loading="lazy" alt="Caller KiB ↓. On the large Float32 catalog the private buffers grow from 21.13 to 36.55 KiB.">
</div>

Neither layout made a heap allocation during the measured request
pass. Peak RAM includes loading, conversion, verification and process
overhead. On the large Float32 catalog the paired increase was
**153,600 bytes**, about **0.146 MiB**.

<img src="assets/benchmark-inverted-cosine-ram.svg" loading="lazy" alt="Peak process RAM ↓ in MiB. For 2,877 products, Float32 rose from 16.377 to 16.488 and Int8 from 16.555 to 16.670.">

Both large workloads met the speed and memory limits. Both small
indexes grew by more than the planned 10%. Rows stays the default.
It is also a good starting point for a very short candidate list:
the default Postings session still walks whole lists. If you [build profiles on demand](live-profiles.md#reserve-space-once),
use `rows.into_inverted_with_items(index_bytes)?` to get the Float32
matrix back alongside the word index. With Int8, keep the separate
matrix you used to build the codes. Try `live_shoppers --inverted`
to start with an ID instead of a finished query.

<details>
<summary>All medians, paired changes and win counts</summary>

**↓ Lower is better · ↑ Higher is better.** Each side is the median
of six processes. Paired Δ is the median of the six differences.
1,000 ns = 1 µs.

{{#include ../design/inverted-cosine-costs.md}}

</details>

## Reuse 32 product sums

Shopper 9 needs **50 results**. Can the search get by with **32 sums**?
Yes. A *tile* finishes a small range of products at a time. One
shortlist keeps the best scores from **all** tiles.

```sh
{{#include ../design/start.txt:tiled}}
```

On a 64-bit machine this [live request](live-profiles.md#reserve-space-once)
uses **6,664 caller bytes**: 6,408 for history, profile, eligible IDs
and the top 50, plus 32 × 8 for Float32 sums. Try `--max-bytes 6663`.
The check fails before the CSV header. Restore 6,664 and look at rank 37:
the doormat still wins the first tie at zero.

<div class="tr-response" data-posting-tiles role="group" aria-label="Change the workspace width and inspect shopper 9’s product tiles" hidden>
<template><!--
{{#include ../design/posting-lists.json}}
--></template>
</div>

The map highlights one tile. Crossed-out IDs can’t win. At width **32**,
select tile **2**. It covers IDs 32–63, including 40, 50 and 57. Those
three can receive contributions, but only **29** products compete.

| Tile | Product IDs | Eligible | List lookups | Additions |
| ---: | --- | ---: | ---: | ---: |
| 1 | 0–31 | 31 | 26 | 23 |
| 2 | 32–63 | 29 | 26 | 26 |
| 3 | 64–95 | 30 | 26 | 13 |
| 4 | 96–127 | 30 | 26 | 39 |

Try **20**. Each tile starts at the next eligible ID. The second ends
at 39 and the third starts at **41**, so the search skips product 40.
At width **1**, every tile holds an eligible product. The search now
makes just 74 additions, but it looks up 26 lists for each of 120
products. That’s **3,120 lookups** instead of 26.

<details>
<summary>Why does product 0 keep rank 37 at every width?</summary>

The search finishes each product’s score in the same word order.
The 36 positive results take the first 36 places. All 84 other
eligible products tie at zero, so the lowest ID wins the next place.
Changing the width never resets the shortlist or renumbers a product.

</details>

### Use a smaller workspace in Rust

Use the same `words`, `query` and sorted `eligible` IDs as
[above](#borrow-the-lists-in-rust). The session budget here covers
**only search**. Each `span` is a half-open range of original IDs.

```rust,ignore
let bytes = words.tiled_session_bytes(50, 32)?;
let mut search = words.tiled_session(50, 32, bytes)?;
for tile in words.posting_tiles_within(query, &eligible, 32)? {
    println!("{:?}: {} eligible, {} additions", tile.span, tile.eligible, tile.visits);
}
let hits = search.search_within(query, &eligible)?;
```

`posting_tiles_within` borrows the input and inspects the work without
scoring. Skip it on the serving path. `tile_products` must be positive.
A width at least as large as the catalog uses the ordinary session.
The same methods for batches, explanations and [positive matches](csr-cosine.md#keep-only-positive-matches)
work with either workspace.

### What does a smaller tile cost?

**Whole → Tiled**, with ready-made day-304 profiles, K = 50 and one
pass per catalog and precision. Caller bytes include the eligible-ID
buffer and search session. The work counts cover all shoppers.
“At eligible IDs” counts additions that went to products allowed to win.

{{#include ../design/tiled-cosine.md}}

<div class="tr-figures">
<img src="assets/benchmark-tiled-cosine-caller.svg" loading="lazy" alt="Caller bytes ↓ on 2,877 products: 37,424 to 18,504 with Float32, 25,916 to 16,456 with Int8.">
<img src="assets/benchmark-tiled-cosine-lookups.svg" loading="lazy" alt="List lookups ↓: tiling costs about four times as many on 128 products and six times as many on 2,877.">
</div>

For **2,877 products**, 512 sums cut Float32 caller space by **50.56%**.
Every shopper needed six tiles. They skipped only **0.51%** of additions.
Choose tiles when the full set of sums won’t fit. The [speed comparison](#when-does-the-switch-pay-off)
used whole lists. This test measured workspace and work counts, not latency
or process peak RAM.

Both modes reproduced every ID and score bit and made zero heap requests
during search. [Reproduce the allocation and work checks](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/retail-runner.md#check-tiled-cosine-workspaces).

## Replay offline

```sh
cargo xtask inverted-cosine --archive
cargo xtask inverted-cosine --archive --json > inverted-cosine.json
```

These measurements use ready-made profiles on a fresh
[Ubuntu runner](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/retail-runner.md#check-the-inverted-cosine-comparison).
Compare Rows and Postings within this run. The
[study record](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/tree/main/benchmarks#search-by-product-or-by-word)
links the data, license, extraction, frozen answers, speed and memory
limits and all recorded attempts.
