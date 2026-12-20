# Find matching headlines

A reader searches for **Harbor lighthouse**. Should you show a long
headline with both words, or a short one with just *lighthouse*?
Two common ways to rank text give different answers.

<img class="tr-cover" src="assets/story-search.webp" width="1200" height="400" alt="An orange bird follows a thread from a lighthouse sketch to a second picture of the same lighthouse in a news archive.">

**Try BM25 first for short news titles.** On two [UCI news archives](#find-the-same-story),
it placed more titles about the same story near the top on average.
It also lost to TF-IDF on **4,456 of 16,100** eligible test queries.
[Look at one of those lists](#follow-one-query) before choosing a score.

## Try three queries

Start with six invented titles. The only column you need is `title`.
The first data row has index **0**.
Run `cargo notebooks harbor` or open [lesson 37](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/harbor.ipynb)
to change a query, compare both rankings and save the two indexes.

```csv
{{#include ../examples/harbor/catalog.csv}}
```

Run these commands from the repository root. Use a new path for each
output. If you followed the [quickstart](quickstart.md#which-headline-comes-first),
you already have `runs/harbor.csv`.

```sh
{{#include ../design/start.txt:story}}
cargo tabrivet text search examples/harbor/catalog.csv --query examples/harbor/queries.csv --text title --top-k 2 --method tfidf -o runs/cosine.csv
```

| Query | BM25, the default | TF-IDF cosine |
| --- | --- | --- |
| Harbor lighthouse | **0** (1.366916), 1 (1.264812) | **1** (0.540298), 0 (0.488611) |
| Ferry | **2** (1.112357), 4 (1.112357) | **2** (0.559022), 4 (0.535506) |
| Orchard | No match | No match |

**Read across the first row.** BM25 rewards the two matching words in
the repair story. Cosine gives *Lighthouse tours* the edge: much more
of that short title is about the query. Compare positions across methods,
not the size of the scores. Neither score is a probability.

The CSV columns are `query_index,rank,index,score`. Both indices start
at zero and rank starts at one. The two ferry stories tie under BM25,
so the earlier row comes first. No title mentions *Orchard*. There is
no placeholder in the CSV: the JSON report counts it in `empty_lists`.
Keep the original query order when joining results back to your data.
Indices count CSV records. Blank lines are skipped. In a single-column
file, write `""` to keep an empty title in its original position.

**Looking for related articles?** Omit `--query`. Each catalog row
becomes a query, and its own ID is excluded **before** selection.
Identical titles on other rows are still eligible. Passing the same
file explicitly as `--query` allows self-matches.

```sh
cargo tabrivet text search examples/harbor/catalog.csv --text title --top-k 2 -o runs/related-titles.csv
```

## Save the index for later

If several batches of queries use the same catalog, build the index
once. You can close the terminal between these commands. `inspect-index`
needs only the saved file. `query` also needs the new queries.

```sh
{{#include ../design/start.txt:savedstory}}
```

`runs/reopened.csv` should match `runs/harbor.csv` byte for byte:
four results, the same ferry tie and no row for *Orchard*. Check that
all three reports give the same `content_sha256`. It covers the settings,
catalog identity and tensor data. The order of the outer metadata keys
can change the file hash without changing the contents.

* **At build time**, choose `--method tfidf` or keep BM25. The index
  remembers the method and BM25 settings. To change them or update
  the catalog, write a new file.
* **At query time**, choose `--top-k` and, if needed, a different query
  column with `--text`. The default is the saved column name. As with
  an explicit `--query`, matching a title to itself is allowed.
* **When displaying results**, use the original catalog order. The file
  stores words, document IDs and weights, not the original titles.
  Check `catalog.sha256` against the entire CSV, including its header
  and unused columns, before joining IDs to titles.

`inspect-index` loads and verifies the whole file. Both it and `query`
check the tensor layout, sorted terms, posting lists and SHA-256.
`index_bytes` counts the logical index in memory. `artifact_bytes`
counts the complete SafeTensors file on disk. The default logical
budget is 64 MiB; saved indexes support up to 256 MiB.
For two much larger catalogs, [see when saving paid off](#when-does-saving-pay-off).

## Search only available titles

Suppose a reader can open only rows **1, 3 and 4**. The original top
two for *Harbor lighthouse* were 0 and 1. Removing row 0 from that
pair leaves one result. If you rank the available titles first, **Harbor
market moves indoors** fills the second spot because it mentions *Harbor*.

Put the original row IDs in one column named `index`. The example file
is `examples/harbor/available.csv`:

```csv
{{#include ../examples/harbor/available.csv}}
```

Use the [saved index](#save-the-index-for-later) from the previous step:

```sh
{{#include ../design/start.txt:within}}
```

Open `runs/available.csv`. You should see **three results**:

| Query | First match | Second match |
| --- | --- | --- |
| Harbor lighthouse | 1 · Lighthouse tours | 3 · Harbor market moves indoors |
| Ferry | 4 · Winter ferry timetable | — |
| Orchard | — | — |

Keep IDs in strictly increasing order, without duplicates. The file can
hold up to 1,048,576 IDs. A header alone means nothing is available.
Omitting `--within` searches the whole catalog. The JSON field `within`
gives the row count and SHA-256 of the list when supplied.

You can also add `--within` to `text search`. The restriction applies to
matches, never to the input queries. Without `--query`, all six rows
still run as queries and each skips its own ID. Both commands keep the
original scores, including word frequencies from the full catalog.
On a larger catalog, [follow a hit that would have been lost](story-filter.md#fill-the-empty-places)
and compare the time and RAM for handing the search a short list of
available IDs or a long list of unavailable ones.

## Reuse the index in Rust

`cargo run --locked --no-default-features --example story_search`
runs [the full example](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/story_search.rs)
offline. It tries default BM25 first, then reads the second method and
the shared limits from `examples/harbor/search.yaml`:

```yaml
{{#include ../examples/harbor/search.yaml}}
```

Build once per catalog and method. Share the index across threads
and give each caller its own session.

```rust,ignore
{{#include ../examples/story_search.rs:search}}
```

`session.search(text, k)?` returns borrowed `(u32, f32)` pairs, ordered
by decreasing score. Use `.to_vec()` to keep them across calls.
To hide articles the reader already opened, pass sorted, distinct IDs:

```rust,ignore
let next = session.search_excluding("Harbor lighthouse", &[0], 2)?;
// BM25 fills both places: Lighthouse tours, then Harbor ferry returns.
assert_eq!((next[0].0, next[1].0), (1, 2));
```

If you have the IDs the reader **can** open, pass those instead. The
list can change on each call, even when callers share a saved index.

```rust,ignore
{{#include ../examples/story_search.rs:within}}
```

Use `SearchIndex::try_new` for a fallible iterator. For files,
`settings.search_csv(catalog, queries, text, output)` returns
counts, input SHA-256 fingerprints, settings and logical index size.
`queries` is `Some(path)` for a separate file or `None` to exclude
self-matches. The CLI and SDK publish a new CSV only after a complete scan.

### Index longer documents

For abstracts or longer descriptions, set a catalog limit in bytes. The
iterator still supplies **one document per result ID**. An oversize document
stops the build with its row number. No text is silently cut off.

```rust,ignore
use tabrivet::text::{SearchIndex, SearchMethod};

let papers = ["Harbor lights and fog", "Ferry timetables"];
let index = SearchIndex::try_new_with_document_limit(
    papers.map(Ok), SearchMethod::default(),
    128 << 20, // 128 MiB for the index
    16 << 10,  // up to 16 KiB per input document
)?;
let mut search = index.session();
assert_eq!(search.search("timetables", 1)?[0].0, 1);
```

Choose 1 byte to 1 MiB. The limit applies only while building from the
iterator. Search queries and CSV texts still accept 4 KiB, and each
lowercase word must fit in 256 bytes.

On **BEIR SciFact**, 18 of 5,183 title–abstract pairs were longer than
4 KiB. The largest was 10,127 bytes. With the 16 KiB limit, BM25 read all
of them directly. For all **300 test queries**, the first 100 IDs and
scores agreed exactly with an independent scan. NDCG@10 ↑ was **0.6617**
and Recall@100 ↑ was **0.8859**. The median query took 43.6 µs; the
worker peaked at 32.9 MiB including inputs. These are local measurements.
[Run the same check](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/scifact/direct.md).

### Save the index

The Harbor example checks both methods across a save and reload. It uses
a temporary directory so you can run it again.

```rust,ignore
{{#include ../examples/story_search.rs:save}}
```

Use `SearchIndex::from_csv(path, "title", method, limit)` to keep a CSV
fingerprint. `index.source()` returns `None` for an iterator of titles.
`SearchIndex::load(path, limit)` verifies the file and returns just the
index. To export a new batch, call
`index.search_csv(queries, "title", k, output)` on either kind of index.
For a fixed candidate file, use
`index.search_csv_filtered(queries, "title", Some(ids_path), k, output)`
or `settings.search_csv_filtered(catalog, queries, "title", Some(ids_path), output)`.

## How the scores work

Split each title into Unicode letters and numbers, then lowercase
each run. Keep common words and accents. There is no stemming:
`tour` does not match `tours`. Only catalog words get columns.
Each column points to a list of the titles containing that word.

* **BM25** adds one contribution per distinct known query word.
  Rare words count more. Repetition in a title helps less and less.
  `--k1 1.2` controls that saturation; zero ignores repeats and length.
  `--b 0.75` adjusts for title length; zero disables the adjustment,
  one uses the full ratio to the mean. `k1` must be finite and
  nonnegative, `b` between zero and one.
* **TF-IDF** multiplies the number of occurrences by a rarity weight,
  then scales each nonempty vector to length one. It does this for
  both titles and queries, so repeating one of several query words
  can change their order. The dot product gives the cosine.

For a term found in `df` of `N` titles, `tf` times in a title of
length `dl`, the [exact formulas](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/6a337c0/benchmarks/story-search-protocol.md#two-scores)
use natural logarithms. Empty rows count toward `N` and the mean
length. The builder computes weights in `f64` and stores them as `f32`.
The search adds products in alphabetical column order in `f32`.
Only positive scores qualify. Ties prefer smaller catalog IDs.
Other engines can round the same calculation differently.
[Follow a headline that moves from tenth to ninth](story-engines.md#follow-one-title)
and compare TabRivet with Tantivy and the `bm25` crate.

## Bring your own weights

`index.terms()` and `index.postings()` expose the vocabulary and a
[sparse matrix](features.md#choose-a-matrix) with one row per term
and one column per title. A search reads only the posting lists of
the query words. It never builds a query × catalog score matrix.

```rust,ignore
let mut scores = index.postings().search_session();
let row = session.encode("Harbor lighthouse")?;
let hits = scores.search_within(row, &[1, 3, 4], 2)?;
```

Use `CsrMatrix::search_session()` on any feature × item matrix.
`matrix::SparseSearch` accepts a slice of `(u32, f32)` pairs with
increasing feature IDs and finite, nonzero weights. If you already
have item × feature rows, transpose once before serving queries.
`search_within` computes only the requested scores. `search_excluding`
checks even excluded scores for overflow. Ordinary search uses the
[block selection](shelves.md#why-can-we-skip-a-shelf) that
also powers [hybrid recommendations](indexing.md).

## Set a budget

| Limit | What it covers |
| --- | --- |
| `--top-k 10` | 1 to 65,536 matches per query. A short list stays short. |
| `--max-index-mib 64` | Logical vocabulary, offsets, posting pairs and any query IDF weights. |
| 100,000 words | Distinct catalog terms. At least one word is required. |
| 4,096 / 256 bytes | Raw UTF-8 bytes per text / bytes per lowercased word, even for unknown words. |

The 64-bit example uses **800 bytes** for BM25 and **928 bytes**
for TF-IDF. The extra 128 bytes are 16 query weights of eight bytes each.
`index.storage_bytes()` measures this logical size. **Peak process RAM**
also includes temporary counts, the dictionary under construction,
unused vector capacity and the session. A separate eight-byte-per-title
length array must fit the same budget on its own.
Try [a 3 MiB budget on two indexes of the same titles](story-build.md#choose-a-limit)
and see how the file size and peak RAM compare.

`session.buffer_bytes()` reports the retained capacity for that caller.
`search` and `search_excluding` allocate up to 4 MiB of lookup slots
on first use, switching to a sparse map above 1,048,576 titles, plus
buffers that grow with the matches. A session using only `search_within`
needs a temporary pair per candidate and at most 256 KiB for an optional
lookup table. Very small or widely spaced lists use binary searches.
Reusing a session retains earlier allocations. Drop it to release them.

## Find the same story

Two articles can both be about technology yet cover different events.
Here a hit means the two headlines belong to **the same story** in
Fabio Gasparetti’s [News Aggregator](https://doi.org/10.24432/C5F61C)
([UCI, CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
The search sees only the title. Story IDs are used to check the answers.

We used [the same cleaned headlines](news.md) as the topic classifier.
From 422,937 original titles, the preparation removed duplicates and
filtered earlier stories and near copies across time windows. This
experiment uses **67,257 June** and **80,508 July–August** titles
from 2014. In each window, rows 5, 10, 15, … became queries. All other
rows formed that window’s catalog, in file order.

The catalogs are static. A match may have been published **after**
the query. This measures retrieval in an archive. It cannot tell us
whether someone would click the result.

The byte counts below measure the **index**. The matches count
all exported results, including unrelated articles.

{{#include ../design/story-search-sizes.md}}

**NDCG@10 ↑** rewards matching articles near the top. A hit at rank
one earns 1; rank two earns about 0.63. Divide the sum by what the
best ten results could have earned, counting every available match in
the catalog. Average over queries. One query in each window had no
possible hit, so we skipped it in the averages. A query that could
have matched but returned nothing scores zero.

* **Validation, June:** BM25 scored **0.598272**, ahead of TF-IDF
  at **0.588419**. The [selection rule](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/6a337c0/benchmarks/story-search-protocol.md)
  picked BM25 before we evaluated July–August.
* **Test, July–August:** BM25 scored **0.595836** versus **0.587069**.
  Counting only the first result, BM25 found the same story **66.83%**
  of the time, compared with **65.88%** for TF-IDF.

<div class="tr-figures">
<img src="assets/benchmark-story-ndcg.svg" loading="lazy" alt="NDCG@10 ↑ improved with BM25 from 0.5884 to 0.5983 in June and from 0.5871 to 0.5958 in July–August.">
<img src="assets/benchmark-story-hits.svg" loading="lazy" alt="Hit rate@10 ↑ was above 91% for both methods in each archive. BM25 reached 91.95% in July–August.">
</div>

## Follow one query

Choose **Better**, **Tied** or **Worse** to see the first eligible
query with that outcome for BM25 at ten. Shorten the list to **1**
or **3**. Can two methods tie at the first result but disagree by ten?
The numbers below the lists are averages over the **whole archive**.

<div class="tr-response" data-story-search role="group" aria-label="Compare two ranked lists for one query and the mean score across queries" hidden>
<template><!--
{{#include ../design/story-search.json}}
--></template>
</div>

**June · Better · Query 0.** Both methods put a related title first
and another second. Neither finds a third hit by rank five. BM25 then
finds two more, at ranks **8 and 9**. That moves NDCG@10 from **0.4125
to 0.5685**. Switch to **Worse**: in query 3, TF-IDF finds eight hits
and BM25 finds seven.

Many headlines can describe a single event. To reduce the influence
of heavily covered stories, we also averaged within each story, then
gave each story one vote. The order held in both archives.
Arrows below read **TF-IDF → BM25**. Each query comparison uses
the unrounded score. The queries within a story are related.

{{#include ../design/story-search-decisions.md}}

## What if one hit is enough?

On test, BM25 found **at least one** related title in the first ten
for **91.95%** of eligible queries. Yet mean **recall** was only **10.63%**.
Many stories have far more than ten related titles. The two measurements
answer different questions.

<details>
<summary>Compare seven scores at 1, 3, 5 and 10 results ↑</summary>

**Hit rate** counts queries with a match. **Precision** divides hits
by the number actually returned. **Recall** uses all related titles.
**MRR** rewards the first hit. [**MAP**](rank-map.md) adds precision
at each hit and divides by the smaller of *k* and all catalog positives.
**MAP all** instead divides by all catalog positives even when there are
more than *k*. Both include unretrieved positives in the denominator.
Each column averages the resulting query scores. **Higher is better.**

{{#include ../design/story-search-quality.md}}

</details>

## Compare time and RAM

**July–August:** BM25 finished faster in all six pairs. Median wall
time fell from **801.92 to 766.85 ms ↓** and peak RAM from **22.133
to 21.953 MiB ↓**. Select **Peak RAM**, then **Round 3**. That was the
one pair in which BM25 used more memory.

**June:** each method finished first three times. Although the BM25
index held fewer bytes, the full process used **0.398 MiB more** at
the median. The index size alone cannot predict peak RAM.

Each measurement runs `text search` from start to finish. It reads
the catalog, builds the index, searches the query CSV and writes all
matches. **Operation** times that work inside the CLI. **Wall time**
also includes starting the process and exiting. **Peak RAM** is the
highest resident memory of the whole process through exit. These
measurements do not predict the latency of a single warm search.

<div class="tr-response" data-story-costs role="group" aria-label="Compare wall time, operation time and peak memory for six pairs of processes" hidden>
<template><!--
{{#include ../design/story-search-costs.json}}
--></template>
</div>

<div class="tr-figures">
<img src="assets/benchmark-story-time.svg" loading="lazy" alt="Wall time ↓ in milliseconds for each full archive. The table gives medians and paired changes.">
<img src="assets/benchmark-story-ram.svg" loading="lazy" alt="Peak RAM ↓ in MiB for the full CLI, including building the index. Exact bytes follow.">
</div>

We ran on one Apple M5 Pro CPU thread, with a 64 MiB logical limit for each
index. We discarded one warm-up per method, then ran six pairs,
alternating which method went first. **Paired Δ** is the median
of the six differences, BM25 minus TF-IDF. It can differ from
subtracting the two medians. For all four measures, **↓ lower is better**.

{{#include ../design/story-search-costs.md}}

## When does saving pay off?

**By the second batch of 64 queries** in all four comparisons on this
machine. For one batch, `text search` was cheaper than saving a new
index and immediately reopening it. If the index already exists, use
`text query`.

The [preselected comparison](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/dd82614/benchmarks/story-index-protocol.md)
was BM25 on **64,407 July–August titles**. With the same 64 queries and
640 results, median wall time fell from **83.16 to 18.58 ms ↓** and peak
RAM from **21.891 to 10.789 MiB ↓**. Reopening included reading and
verifying the index. Saving it in the first place took **85.16 ms**.

Try **one batch**, then **two**. The first bar is the cost of building
and saving once. The second shows how much time you recover by reopening
instead of rebuilding, before subtracting the cost of that first save.

<div class="tr-response" data-saved-search role="group" aria-label="Estimate when saving a search index recovers its initial cost" hidden>
<template><!--
{{#include ../design/story-index.json}}
--></template>
</div>

For July–August BM25, the median of the six paired savings was
**64.435 ms per batch**. Two batches recover about **128.87 ms**.
After paying for one save, that leaves an estimated **43.71 ms**.
This calculation uses unrounded measurements. We repeated the first
64 queries in each file; a different query mix or a changing catalog
could move the break-even point.

{{#include ../design/story-index-sizes.md}}

<div class="tr-figures">
<img src="assets/benchmark-saved-search-wall.svg" loading="lazy" alt="Median wall time ↓. Reopening took 16 to 20 ms per batch versus 66 to 83 ms for rebuilding. One save took 70 to 88 ms.">
<img src="assets/benchmark-saved-search-peak.svg" loading="lazy" alt="Median peak RAM ↓. Reopening used about 10 to 11 MiB, compared with 20 to 22 MiB when saving or rebuilding.">
</div>

<details>
<summary>All three jobs: wall and operation time, peak RAM and paired changes ↓</summary>

Each job ran in a fresh release process on one Apple M5 Pro CPU thread.
**Save** built and wrote the index without running queries. **Rebuild**
read the catalog and **Reopen** read the index. Both searched the same
batch and wrote a new CSV. We used all six job orders after one warm-up
per job, without clearing the file cache. **Paired Δ** is the median of
*reopen minus rebuild* within rounds. Each value is for one process;
the peaks of separate processes do not add up.

{{#include ../design/story-index-costs.md}}

</details>

We also ran all **13,451 June** and **16,101 July–August** queries with
both saved indexes, separately from timing. All four CSVs matched the
original exports byte for byte, including every score and tie.

## Replay the comparison

With the Rust dependencies installed, these commands work offline.
They check the ordered IDs,
scores, story labels, file hashes and measurements. `--json` includes
each timing pair and all six example queries.

```sh
cargo xtask story-search --archive
cargo xtask story-search --archive --json
cargo xtask story-index --archive
cargo xtask story-index --archive --json
```

To run your own comparison, start with a new folder. The preparation
command downloads the UCI archive, or reads a local ZIP if you set
`NEWS_ARCHIVE`. It writes the same input files as the topic study.

```sh
cargo xtask news data/headlines --include-test
cargo xtask story-search --news data/headlines/news
cargo xtask story-index --news data/headlines/news
```

The driver checks TF-IDF against the original sparse matrix product
and compares both methods to independently computed top-ten results.
See the [protocol, full record and audit notes](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#same-story-search).
The [saved-index comparison](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#reopen-or-rebuild-a-search-index)
uses those same answers to verify the short batches and complete exports.
