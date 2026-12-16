# Budget a search index

Can you build a 3 MiB index from 32,768 titles? On one catalog, **BM25
fits and TF-IDF needs 4 MiB**. Both saved files are smaller than 3 MiB.
The process that builds either one can use much more RAM.

<img class="tr-cover" src="assets/story-build.webp" width="1200" height="400" alt="A red bird slips one card into a book pocket. A drawer beside it holds a longer list of cards.">

## Choose a limit

Start with **Unique · BM25 · 3 MiB**. Switch to **TF-IDF**, then raise
the limit to **4 MiB**. Watch the index size and the bytes left over.
The calculator uses measurements from a 64-bit build. One MiB is
1,048,576 bytes.

<div class="tr-response" data-index-budget role="group" aria-label="Check whether a catalog fits a logical index limit" hidden>
<template><!--
{{#include ../design/story-build-budget.json}}
--></template>
</div>

`--max-index-mib` checks **two sizes separately**. The logical index
must fit. During construction the temporary array of document lengths
must also fit, at eight bytes per title. Use the larger number to choose
the limit. `text query` skips the construction step.

Unique has **49,409** different terms. BM25 stores the whole weight in
each posting, a pair of document ID and score. TF-IDF also stores one
eight-byte weight per term to encode future queries. That adds
**49,409 × 8 = 395,272 bytes**. With a 3 MiB limit BM25 has **94,221
bytes to spare** and TF-IDF is **301,051 bytes short**.

{{#include ../design/story-build-sizes.md}}

* **June and July–August** are [news archives](story-search.md#find-the-same-story).
  We set aside every fifth cleaned headline as a query.
* **Shared and Unique** are synthetic. Shared repeats a small vocabulary.
  Each Unique title repeats its own code and shares a pier name with
  one other title. Unique has fewer postings than Shared but needs more
  bytes for its much larger vocabulary.

We tried each minimum with both versions of the builder. All 16 builds
succeeded. Reducing the limit by 1 MiB in each case produced a budget
error before the CLI published a file.

## Check your own catalog

Use a new output path. If you already have a saved index, run just
the second command. [Try the six Harbor titles](story-search.md#try-three-queries)
first, then use your own CSV and column name.

```sh
cargo tabrivet text index examples/harbor/catalog.csv --text title --max-index-mib 1 -o runs/harbor-budget.safetensors
cargo tabrivet text inspect-index runs/harbor-budget.safetensors
```

Look for these four numbers:

* **`index_bytes` = 800** for Harbor with BM25. In Rust, read
  `index.storage_bytes()`. A repeated word in one title still needs
  only one posting.
* **`artifact_bytes` = 1,036** for the saved file. It has a header
  and checksum. A larger index can take *less* space on disk than
  its logical size because the file packs words and uses 32-bit offsets.
* **`peak_rss_bytes`** measures the process on systems that expose the
  counter. It includes temporary counts, spare space, file buffers and
  other resident memory. Inspecting an index loads it; building it does
  different work. Measure the job you plan to run.
* **`elapsed_seconds`** reports the time for that command’s operation.
  For repeated searches, [compare saving once with rebuilding](story-search.md#when-does-saving-pay-off).

<details>
<summary>Where do those 800 bytes come from?</summary>

On this 64-bit build each term needs a 24-byte string header, the UTF-8
bytes of the lowercased word and one eight-byte offset. There is one
extra offset at the end. Each posting uses four bytes for the ID and
four for the score.

| Harbor · BM25 | Calculation | Bytes |
| --- | ---: | ---: |
| 16 string headers | 16 × 24 | 384 |
| Letter bytes | Sum of term lengths | 104 |
| 17 offsets | 17 × 8 | 136 |
| 22 postings | 22 × 8 | 176 |
| **Logical index** | | **800** |

The separate length array takes 6 × 8 = 48 bytes. For TF-IDF the logical
index grows to 928 bytes. See the [Rust example](story-search.md#reuse-the-index-in-rust)
to inspect the terms and weighted postings.

</details>

## When does a word need a list?

Suppose the first title is `Ferry ferry`. The builder records **title
0, count 2**. It needs a second entry only if *another* title uses
`ferry`. We tested two ways to keep these temporary counts:

* **Before** allocated a list for every new word, then grew it when
  a second title arrived.
* **Inline** keeps the first entry in the dictionary itself. When a
  second title arrives it allocates a list for both entries together.

On the July–August catalog, **8,553** words appeared in just one title.
They each saved one allocation. The other **14,858** saved one resize
each. Together that is **23,411 fewer heap requests**. The final index
has the same terms, document IDs, weights and logical size.

{{#include ../design/story-build-requests.md}}

<div class="tr-figures">
<img src="assets/benchmark-build-requests.svg" loading="lazy" alt="BM25 heap requests ↓ fell in all four catalogs, by 76 on Shared and by 49,409 on Unique.">
<img src="assets/benchmark-build-ram.svg" loading="lazy" alt="BM25 peak RAM ↓ fell on both news catalogs and Unique. It rose on Shared from 8.445 to 8.547 MiB.">
</div>

<details>
<summary>All allocator counts and bytes for one build</summary>

We counted allocations and reallocations during `SearchIndex::from_csv`
in separate processes, stopping before saving or dropping the index.
**Heap requests** add those two counts. Bytes include growth and shrinkage.
Freed bytes count memory released during construction. These totals
measure traffic over time. They cannot tell you the peak.

{{#include ../design/story-build-events.md}}

</details>

## Compare time and peak RAM

Choose **July–August · BM25**. In all six rounds Inline finished the
operation sooner. The median paired reduction was **3.93%**, below the
5% we required to call it faster. Switch to **Unique · BM25**. Heap
requests fell **31.43%**, but paired operation time rose **1.60%**.

<div class="tr-response" data-build-costs role="group" aria-label="Compare the two index builders by catalog, measure and round" hidden>
<template><!--
{{#include ../design/story-build-costs.json}}
--></template>
</div>

**Operation** includes reading the CSV, building the index and saving
it. **Wall time** also includes starting and exiting the process.
**Peak RAM** is the highest resident memory through exit. Lower is
better for each measure ↓. Each version ran in a fresh process with
the same 64 MiB index limit on an Apple M5 Pro.

<div class="tr-figures">
<img src="assets/benchmark-build-news.svg" loading="lazy" alt="Operation time ↓ had a lower median for Inline on all four news jobs. July–August BM25 took 139.00 ms before and 132.44 ms inline.">
<img src="assets/benchmark-build-controls.svg" loading="lazy" alt="Operation time ↓ on the synthetic catalogs. Unique BM25 had nearly identical medians of 44.83 and 44.86 ms.">
</div>

**We adopted Inline for fewer heap requests.** All eight cases passed
the [predeclared checks](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/afcf5d6/benchmarks/story-build-protocol.md#decision).
None met both speed requirements. Peak RAM rose in three comparisons:
June TF-IDF and both Shared jobs. The largest paired increase was
**401,408 bytes** for June TF-IDF.

<details>
<summary>All times, peak bytes and paired differences</summary>

We discarded one warm-up pair and then alternated which build went
first. **Paired Δ** subtracts Before from Inline within each round,
then takes the median. **Paired %** divides each time difference by
that round’s Before time before taking the median. The other columns
show each version’s own median and how often Inline used less.

{{#include ../design/story-build-costs.md}}

</details>

## Replay the builds

These commands verify the saved measurements offline with the Rust
dependencies installed. Add `--json` to see every round and digest.

```sh
cargo xtask story-build --archive
cargo xtask story-build --archive --json
```

We checked the news indexes with all **29,552** queries and both
methods. Each version reproduced **590,978 ranked matches** in the
original order, down to the score bits. The [benchmark notes](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#building-a-lexical-index)
explain how to run both versions yourself. For a different question,
[compare three Rust BM25 engines](story-engines.md) or
[time searches restricted to available titles](story-filter.md).
