# Embeddings and importance

An embedding is a list of numbers that describes a row. TabRivet exports
the last hidden layer of a trained model, just before it makes a prediction.
Export requires a single network (`model.shared_members = 1`, the default).
`embed_batch` returns a dense matrix. You can [combine those rows with
sparse interactions](features.md#choose-a-matrix) to build profiles.
Already encoded the inputs? Pass the matrix to `embed_transformed` for
dense inputs or `embed_sparse` for CSR on CPU. [Lesson 10](sparse-inputs.md)
turns nine nonzeros per visitor into 32 dense features.
Already have the vectors? [Reuse them to predict and find similar rows](embedding-reuse.md).

## Export row vectors

```sh
tabrivet train examples/wine/classifier.yaml --run runs/wine
tabrivet embed runs/wine/best.safetensors examples/wine/validation.csv \
  -o runs/wine/vectors.csv
```

Expect **35 rows × 16 columns**. `model.width` sets the number of columns.
`embedding_0` through `embedding_15` stay in input row order. Keep the
input IDs alongside the vectors. Labels are optional for `embed`.

In Rust, `model.embed_csv_each(path, 512, |base, vectors| { … })`
delivers one matrix at a time. `base` is the zero-based row number of
the first vector in the batch. [Inspect the closest labels](compact-index.md#inspect-the-votes-in-rust)
directly without a temporary file.

Only compare vectors produced by the same fitted model. Rebuild a saved
index when you change the model. A model trained to classify wine can put
similar cultivars close together; that does not make it a general measure
of taste.

## Find similar rows

After [training the book model](ranking.md#recommend-books), look up the
two closest matches to Ada’s query. Only the catalog needs a title column.

```sh
tabrivet neighbors runs/books/best.safetensors examples/shelf/catalog.csv \
  --query examples/shelf/query.csv --item title --top-k 2
```

The query CSV must have one row. The command embeds it, scans the catalog
in batches and returns JSON. Expect *Tides* and *Flight*: both have the
same reader, topic and format as the query. They tie, so the earlier row
comes first. `index` counts from zero, excluding the header. Cosine measures
similarity to the query, while `recommend` orders by predicted preference.

## Search a CSV of queries

Use the [fitted Bookshelf model](ranking.md#recommend-books) again.
The six catalog rows describe books for Ada. Ask for the two closest
rows to each of nine reader–book combinations. Then find one alternative
for each catalog entry.

```sh
cargo tabrivet neighbors-batch runs/books/best.safetensors examples/shelf/catalog.csv \
  --query examples/shelf/candidates.csv --query-id title --item title \
  --top-k 2 --threads 4 -o runs/books/matches.csv
cargo tabrivet related runs/books/best.safetensors examples/shelf/catalog.csv \
  --item title --top-k 1 -o runs/books/related.csv
```

| Command | Queries | Output | Does a row match itself? |
| --- | ---: | ---: | --- |
| `neighbors-batch` | 9 | 18 matches | Allowed, even if both files are the same |
| `related` | 6 | 6 matches | Excluded by row index before ranking |

Read `query_index,query_id,rank,index,item,cosine` from either CSV.
Indices start at **0**, ranks at **1**. The first query, *Wild Flowers*
for Ada, finds *Tides* and *Flight*. Look up *Tides* in `related.csv`:
it finds *Flight*. Two rows with identical features can still match.
One item alone produces just a header.

```csv
query_index,query_id,rank,index,item,cosine
0,Wild Flowers,1,3,Tides,1.0
0,Wild Flowers,2,4,Flight,1.0
1,City Sketches,1,5,The Gallery,1.0
1,City Sketches,2,1,Pastel,0.9707272902518419
```

`--query-id` and `--item` are optional. Omit either to leave that
field blank. For `related`, `--item` supplies both names. IDs may repeat:
use the indices to join back to the original rows. Both files need the
model’s feature columns. Labels and sorted groups are unnecessary.

### Set a catalog budget

Both commands embed the catalog once, keep it in memory and write
matches in query order. Every row is scored, so doubling the catalog
doubles the number of comparisons per query. `related` checks every
row against every other row without storing a square matrix.

- **`--max-index-mib 256`** is the default logical storage limit. Each
  row needs `4 × model width + 8` bytes for its vector and length at
  the default `--index-precision f32`.
  With `--item`, add the trimmed UTF-8 bytes of each ID and one offset
  per row (8 bytes on a 64-bit machine). Keep IDs within 1–256 bytes.
- **`--batch-size 512`** bounds the number of rows encoded together.
  Reducing it can save working memory. It won’t shrink the index.
- **`index_bytes`** in the JSON summary counts catalog storage.
  **`peak_rss_mib`** covers the whole process, including the network,
  spare capacity, batches and search workers. Lower is better at equal
  quality. **`elapsed_seconds`** includes model loading and CSV writes.

Use a new output path. If the catalog exceeds its budget or a row
fails, the command discards the temporary CSV. For one query and an
oversized catalog, use the [streaming `neighbors` command](#find-similar-rows).
The six books need **522 bytes** on a 64-bit system with titles, or
**432 bytes** without. Try [12,136 letters in 5 MiB](letter-neighbors.md#save-every-match-from-the-command-line).

In Rust, call `model.neighbors_batch_csv(queries, catalog, output,
Some("title"), options)` or `model.related_csv(catalog, output, options)`.
Use `tabrivet::RetrievalOptions { item: Some("title"), k: 2,
..Default::default() }`. The native predictor shares its CPU workers
with search. Set `search_threads` to override the search pool.

### Pack a smaller index

Use **`--index-precision int8`** when memory is tight. Try it with the
[same six books](#search-a-csv-of-queries):

```sh
cargo tabrivet related runs/books/best.safetensors examples/shelf/catalog.csv \
  --item title --top-k 1 --index-precision int8 -o runs/books/small.csv
```

Compare `index_bytes` and the item names with `related.csv`. With titles
on a 64-bit machine, the catalog shrinks from **522 to 234 bytes**.
The same flag works with `neighbors-batch` and
[`classify-neighbors`](classification.md#save-predictions-or-reuse-the-index).
Each batch is packed as it arrives. The program keeps **one byte per
coordinate** plus **eight bytes per row** for the length. Add IDs or class
labels separately. This is a storage limit, not a limit on process RAM.

**What changes?** We still score every candidate. For each vector, divide
each coordinate by the largest absolute value in that row, scale to
−127…127 and round to the nearest integer. Halfway cases round away from
zero. Apply this to the query too. The cosine now compares the two rounded
vectors. Nearby scores may switch order or tie:

```rust,ignore
use tabrivet::ranking::CosineIndex;

let books = [[1., 0.001], [1., 0.]];
let query = [1., 0.];
let exact = CosineIndex::new(books)?;
let packed = CosineIndex::quantized(books)?;
assert_eq!(exact.search(&query, 1)?[0].0, 1);
assert_eq!(packed.search(&query, 1)?[0].0, 0);
```

Both packed rows are `[127, 0]`, so the earlier row wins. Try
`CosineIndex::quantized(train_z.rows())?` with your own embeddings.
Rows must be finite and nonzero with at most 65,536 coordinates.
For CSV jobs, pass `tabrivet::IndexPrecision::Int8` as the last argument
of `neighbors_batch_csv_with_precision` or `related_csv_with_precision`.
Check the overlap of the two shortlists **and** the outcome you care about,
such as purchases found, on the same validation rows.
See [how often rounding changed a vote](compact-index.md).

## Reuse a catalog in Rust

```sh
cargo run --locked --release --example neighbors
```

The [source](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/neighbors.rs)
fits the shelf model and compares two queries with three new books. It uses the
same vectors for two questions: **which books are similar**, and **how
strongly does the ranker prefer each one**? `predict_embeddings` borrows
the vectors and runs [just the output layer](predict.md#score-learned-vectors).
For numeric data use `model.embed(&row)`. For mixed rows use
`model.embed_mixed(&numeric, &categories)`. `ranking::neighbors` accepts
an iterator of finite nonzero vectors and returns `(index, cosine)` pairs.
The index is zero-based. It scans the catalog once and keeps at most k
results. A full scan is exact and costs time proportional to the catalog.

For many lookups on one catalog, keep the vectors and their lengths in
memory. `CosineIndex` takes ownership of an `embed_batch` result and can
reuse a private CPU pool:

```rust,ignore
use tabrivet::{Predictor, Row, ranking::CosineIndex};

fn closest(model: &Predictor, catalog: &[Row<'_>]) -> anyhow::Result<Vec<(usize, f64)>> {
    let index = CosineIndex::from_embeddings(model.embed_batch(catalog)?)?
        .with_threads(4)?;
    let query = model.embed_mixed(&[], &[Some("Ada"), Some("science"), Some("print")])?;
    index.search(&query, 2)
}
```

For multiple catalog batches, `CosineIndex::new` accepts an iterator of
vectors. A single `search` scans contiguous ranges in parallel on catalogs
with at least 256 items. Equal scores keep the earlier row first.

## Search only eligible products

If the best five products have all been bought before, filtering a top
five leaves an empty list. Instead, tell the index **which rows may
compete**. It reads their vectors directly and keeps the original IDs.

```sh
cargo run --locked --no-default-features --example active_products
cargo run --locked --no-default-features --example active_products -- --precision int8
```

The [example](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/active_products.rs)
uses 128 [Online Retail products](candidates.md). Of the 126 sold in the
last week of September, shopper 0 has never bought **102**. The shopper
profile still includes *all* past purchases. Both searches use that
same profile and the same product descriptions.

```rust,ignore
{{#include ../examples/active_products.rs:search}}
```

**After** keeps none of the global top five. **Within** finds five,
starting with the pink polka-dot lunch bag (ID 53). Switch to Int8:
the cake stand (27) and Dolly Girl lunch bag (74) trade fourth and
fifth place. The index takes **120,320 → 30,848 bytes**, excluding
the shopper profile, ID lists and temporary storage.

Pass a sorted slice of unique `usize` catalog row IDs. Empty means
nothing is available. Even then the query must be finite, nonzero and
the right width. Choose `k` from 1 to 65,536. Each result includes
`min(k, eligible.len())` pairs; unlike a positive-only sparse search,
cosine can return zero or negative scores. For a positive-only list,
keep the prefix with `score > 0`.

| Which rows change? | Rust method |
| --- | --- |
| Each shopper has different eligible products | `index.search_within(query, &eligible, k)` |
| All shoppers share one assortment | `index.search_each_within(&queries, &eligible, k, emit)` |
| Same assortment, keep all lists in memory | `index.search_batch_within(&queries, &eligible, k, max_bytes)` |
| Only some **queries** need results, from the entire catalog | `index.search_selected_each(&queries, &query_ids, k, emit)` |

The batch methods check the ID list once, then visit queries in order.
For a memory budget, use the [calculation below](#find-neighbors-for-many-rows)
with the eligible list length as the upper bound on hits per query.
On 2,877 products, [reveal each extra hit](dense-filter.md#find-the-bag)
and compare recall, time and peak RAM across both precisions.
For two voting sources, [restrict each source before fusion](hybrid-stock.md).

## Keep sparse product vectors sparse

Suppose the catalog has one column for every word but a product name
uses only four. You can keep the **product × word** matrix in CSR
format and still get the same cosine scores as dense search. Pass a
shopper’s **nonempty** CSR row straight to a `SparseCosineIndex` session.

```sh
cargo run --locked --no-default-features --example active_products -- --sparse
cargo run --locked --no-default-features --example active_products -- --sparse --precision int8
cargo run --locked --no-default-features --example active_products -- --inverted --explain 74
```

Compare the same precision with and without `--sparse`. For the 128
products, Float32 stores **581** coordinates instead of **29,824**.
The cake stand still comes fourth in Float32. The move to fifth
comes from rounding to Int8.

```rust,ignore
use tabrivet::{IndexPrecision, ranking::SparseCosineIndex};

let query = profile.row(0)?;
{{#include ../examples/active_products.rs:sparse}}
{{#include ../examples/active_products.rs:search_sparse}}
```

`text` is the catalog and `profile` holds one shopper. Construct a
session **once per caller**, outside the request loop. Its fixed `k`
is the maximum number of hits. `search_within` takes a new slice of
eligible product IDs on each call. Both methods borrow the result
from the session. Read it before the next request.

| Question | Rust |
| --- | --- |
| How large are the stored item rows and their lengths? | `index.storage_bytes()` |
| Can I reuse the product rows to [build the next query](live-profiles.md#build-the-query-in-rust)? | `index.float_items()` borrows the original CSR matrix for Float32. For Int8, keep the original matrix separately. |
| Can I [look up products by word](csr-cosine.md#follow-the-words) at the same precision? | Check `index.inverted_bytes()?` first. `let words = index.into_inverted(max_bytes)?;` consumes the row index and keeps the original product IDs. |
| Can I also [keep the rows for projection](live-profiles.md#reserve-space-once)? | `let (words, rows) = index.into_inverted_with_items(max_bytes)?;` returns `Some(original_matrix)` for Float32 and `None` for Int8. |
| How much of the inverted index will I visit? | `words.posting_counts(query)?` returns the number of encoded query features and the total length of their product lists. |
| [Which products does each feature touch?](inverted-cosine.md#follow-one-word) | `words.posting_lists(query)?` yields `(column, ids)` in column order. Each `ids` is a borrowed `&[u32]`, including products that cannot be recommended. |
| What budget will a top-50 session need? | `index.session_bytes(50)?` |
| Can I cap this caller’s workspace at 1 MiB? | `let mut search = index.session(50, 1 << 20)?;` |
| What buffer capacity did it reserve? | `search.buffer_bytes()` |
| [Which words contributed to one score?](csr-cosine.md#which-words-put-the-bag-ahead) | `search.explain(query, id, emit)?` |
| How do I stream a matrix of shopper profiles? | `search.search_each(&profiles, emit)?;` |
| What if every shopper sees the same eligible products? | `search.search_each_within(&profiles, &eligible, emit)?;` |
| Can I keep the results under a separate budget? | `search.search_batch(&profiles, max_bytes)?` or `search.search_batch_within(&profiles, &eligible, max_bytes)?` |

Both layouts use `SparseCosineSession` with a bounded heap and a result
list. The row index expands the query. A million Float32 columns need about 3.8 MiB for **one**
query. [Try the storage calculator](csr-cosine.md#when-does-csr-save-space)
to see where the cost of column IDs outweighs the saving. The inverted
index instead keeps a running sum per product in each session. Both
layouts keep zero and negative scores. For positive-only f32 products,
use [sparse search](features.md).

## Find neighbors for many rows

Try `cargo notebooks similar` to [compare standardized inputs with
learned features](letter-neighbors.md) on 1,891 validation letters.
Both searches use the same 12,136 training examples.

For two readers and three books, `matches[0]` contains reader zero’s
closest books. Each pair gives a **catalog row** and its **cosine ↑**.
Pass nonzero vectors from the same fitted model.

```rust,ignore
let books = CosineIndex::from_embeddings(catalog)?.with_threads(4)?;
let matches = books.search_batch(&readers, 2, 1024)?; // 1 KiB for the lists
for &(book, cosine) in &matches[0] {
    println!("{} · {cosine:.3}", titles[book]);
}
```

`search_batch` checks the output budget before searching. On a 64-bit
machine, two lists with two results each take `2 × (24 + 2 × 16) = 112`
logical bytes: one vector header per reader and one ID and score per hit.
That excludes the index, temporary storage and allocator overhead.

For a large batch, **process one list at a time**. `search_each` calls
your function in query order, on the calling thread. Write to a CSV or
count hits there. Return an error to stop.

```rust,ignore
books.search_each(&readers, 2, |reader, hits| {
    for &(book, cosine) in hits {
        csv.serialize((reader, book, cosine))?;
    }
    Ok(())
})?;
```

Need just a few lists? `books.search_selected_each(&readers, &[1, 0], 2,
|reader, hits| { ... })` visits reader 1, then reader 0. It reads the
original vectors in place and keeps repeated IDs. Only selected rows
need nonzero lengths. This is how the [selective classifier](classification.md#search-only-when-confidence-is-low)
looks up uncertain examples without copying their vectors.

For **similar books on every product page**, call `books.related_each(2,
|book, hits| { ... })`. This skips the book itself by row ID *before*
choosing the top two. An identical vector from another row is still a
valid match. A one-book catalog yields an empty list.

With the default float32 index, workers can compare eight queries with each book in one pass, keeping
the same addition order and ties as individual searches. Large widths
or long lists use single-query scans. Each worker packs at most 64 KiB
of coordinates and holds at most `max(k, 8192)` heap entries. All
four methods use the [chosen precision](#pack-a-smaller-index).
Searching every book against every other book
takes quadratic time but needs no square table of similarities.

## Which inputs matter?

```sh
tabrivet importance runs/wine/best.safetensors examples/wine/validation.csv
```

Start with `baseline`. Each entry in `features` shows what happened when
one input was hidden across all rows. TabRivet zeros all its channels,
including the missing flag. That represents the training mean for a scalar,
the training minimum for [ramps](config.md#give-a-number-several-slopes)
or an unseen category. The model stays fixed.

**Positive `loss_increase` means the model did worse without that feature.**
The score is RMSE, mean Poisson deviance, log loss, pinball loss or `1 − NDCG@10`. A negative
change means the masked model did better on this split. Correlated features
can substitute for one another. This measures sensitivity, not causality
or a per-row attribution.

The command reads the CSV once. It performs one baseline forward pass and
one more per feature for every batch. Start with a representative validation
sample. For ranking, sample complete queries.

## Shuffle one feature at a time

Masking asks what happens if the input disappears. **Permutation importance**
asks what happens if each row receives another row’s value instead. The
model stays fixed. A shuffle moves all of a number’s channels with its missing flag,
or a whole category with all its encoded columns.

```sh
tabrivet train examples/mpg/regression.yaml --run runs/fuel
tabrivet importance runs/fuel/best.safetensors examples/mpg/validation.csv \
  --permutations 10 --seed 42
```

In one Rust CPU run, the original RMSE was 4.17 mpg on 58 validation
cars. Here are the three largest increases:

| Shuffled input | Mean RMSE increase (mpg) | Standard deviation (mpg) |
| --- | ---: | ---: |
| Weight | 3.22 | 0.48 |
| Horsepower | 1.40 | 0.24 |
| Displacement | 0.37 | 0.11 |

`loss_increase` averages over 1–100 shuffles. `stddev` measures variation
between shuffles of the **same sample**. It is not a confidence interval.
Correlated inputs can hide each other’s importance, and shuffling can
create unlikely combinations. In the [training heatmap](analysis.md#read-the-heatmap),
weight and horsepower had a correlation of +0.86.

## Shuffle related inputs together

What if the model uses both measurements? Move weight **and**
horsepower from the same donor car. That keeps real pairs together,
including missing values. Fuel economy, year and every other column
stay with the original car.

<img class="tr-cover" src="assets/shuffles.webp" width="1200" height="400" alt="A hatchback and a station wagon exchange a single card holding weight and engine power.">

After training `runs/fuel` above, compare three experiments in one call:

```sh
cargo tabrivet importance runs/fuel/best.safetensors examples/mpg/validation.csv --permutations 10 --seed 42 --shuffle-group weight --shuffle-group horsepower --shuffle-group weight,horsepower
```

**RMSE ↓** rose from **4.17 to 9.47 mpg** when we shuffled the pair.
The mean increase was **5.30 mpg**, more than either measurement alone.
You can’t get the joint result by adding the individual changes.

<div class="tr-figures">
<img src="assets/benchmark-shuffle-mpg.svg" alt="Validation RMSE in mpg, lower is better. Original 4.17, weight shuffled 7.39, horsepower shuffled 5.58, both shuffled 9.47.">
</div>

### Try a different shuffle

Compare rounds **5** and **9**. Both used the same 58 cars, but the
pair raised RMSE by **4.41** and **6.20 mpg** respectively. Within
one round all three experiments use the same donors. Switch datasets
to see how shuffling works for [car searches](ranking.md#check-the-first-ten-results),
[product recommendations](retail.md#what-does-the-fitted-ranker-use)
and [hidden web visits](msweb.md#when-a-shuffle-helps).

<div class="tr-response" data-shuffles hidden>
<template><!--
{{#include ../design/shuffle-examples.json}}
--></template>
</div>

Read the `groups` array in descending order of `loss_increase`:

- `features` names the columns moved together. Repeat `--shuffle-group`
  to test another set. A one-column group gives the same effect as
  the corresponding individual shuffle.
- `per_shuffle` lists the loss change in each round. Compare matching
  positions across groups. `loss_increase` is the mean and `stddev`
  the population standard deviation of these changes.
- A positive change means worse predictions. For a ranker, it’s the
  **drop** in NDCG@10. A negative change means the shuffle helped on
  this particular split. Try **Microsoft Web**: shuffling text alone
  helped in round 7 and hurt in round 8.

Only the requested groups are scored. Overlap is allowed. Each group must
be a distinct, nonempty set of model inputs. The limits are 1,024 groups
and 4,096 names in total. Use the Rust method for names containing commas.

```rust,ignore
let options = tabrivet::PermutationOptions { repeats: 10, ..Default::default() };
let result = model.grouped_permutation_importance(
    "examples/mpg/validation.csv".as_ref(), 128, options,
    &[&["weight"], &["horsepower"], &["weight", "horsepower"]],
)?;
for group in result.groups {
    println!("{}: {:+.2} mpg", group.features.join(" + "), group.loss_increase);
}
```

Run `cargo notebooks regression` for the [complete example](notebooks.md).
Step 8 lets you change the round without refitting. Shuffling preserves
the relationship **inside** a group, but the pair may still be unusual
for that car’s other measurements. To ask whether the model could do
without these inputs, [refit without them](tuning.md#compare-feature-sets).

### Large tables and ranking

- For ordinary rows, `--sample-rows 2000` keeps up to 2,000 rows sampled
  uniformly across the entire file in one pass. The default cap is 65,536
  rows or 64 MiB of encoded values and labels, whichever is smaller.
  Compare `rows_seen` with `baseline.rows`. All shuffles use those same
  baseline rows, even if you change the scoring batch size.
- Ranking always uses complete queries. TabRivet shuffles **within each
  query** and applies the cap to one query at a time. Omit `--sample-rows`.
  A feature shared by all candidates in a query cannot change in this test.
  In [Car Evaluation](ranking.md), price, doors and boot size define the
  query. All three scored zero, while shuffling safety reduced mean
  NDCG@10 by 0.404 across ten shuffles with seed 42. [Try a constant input](#when-a-whole-query-can-be-reused).

For every input separately, omit `--shuffle-group` or call
`model.permutation_importance(path, 128, options)` in Rust. The original
`features` report includes the mean and standard deviation per input.

### Time and peak RAM

**Choosing fewer groups** reduces the work. In an earlier release,
asking for three groups on Online Retail took **1.37 s** and **8.05
MiB** peak RAM in one session. All six inputs individually took
**2.68 s** and **8.03 MiB**. Those requests answer different questions.

<details>
<summary>Two sessions · validation data, process time and RAM</summary>

{{#include ../design/shuffle-times.md}}

Each entry is a median of six fresh release processes on an Apple M5 Pro,
including startup, model loading, CSV parsing, ten shuffles and JSON output.
The previous CLI ran the same individual-input workload. Its scores matched
exactly. [Protocol and raw measurements](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#paired-feature-shuffles).

</details>

### Reusing unchanged scores

**Same request, same answers.** Suppose two products both have zero
text similarity. Trading those zeros leaves the model input unchanged.
The native CPU ranker keeps the original score for that row. It scores
the changed rows and restores their positions before breaking ties.

For [Microsoft Web](msweb.md#when-a-shuffle-helps), the three groups
used **26–27% less time** in two sessions. The median fell from **3.83
to 2.81 s** and **3.79 to 2.81 s**. Peak RAM rose from **8.21 to 8.27
MiB** and **8.21 to 8.30 MiB**. On Retail, fewer rows stayed unchanged:
time fell by only **2–4%**, and one of twelve pairs was slower.

<div class="tr-figures">
<img src="assets/benchmark-shuffle-rank-all.svg" alt="Wall time as a percent of full scoring, lower is better. All individual inputs: Car Evaluation 64.4 and 69.4%, Online Retail 72.9 and 72.2%, Microsoft Web 75.6 and 75.4%.">
<img src="assets/benchmark-shuffle-rank-focused.svg" alt="Chosen groups: Car Evaluation 80.0 and 80.8%, Online Retail 95.7 and 97.9%, Microsoft Web 73.3 and 74.0% of full scoring time. Lower is better.">
</div>

**Full = 100%** of the time to rescore every shuffled row, separately
for each request and session. **Reuse · 1** and **Reuse · 2** show the
two sessions. The groups match the explorer above.

<details>
<summary>Matched requests · 72 pairs with wall time and peak RAM</summary>

{{#include ../design/shuffle-rank-times.md}}

**Full** and **Reuse** are medians of six fresh processes. **Paired Δ**
is the median of the six within-round differences (reuse minus full).
**Faster** counts pairs where reuse took less time. Each process used
one scoring thread, batches of 128 and ten shuffles on an Apple M5 Pro.

The ranker stores one original `f32` score per candidate in the current
query. A 128-product list needs 512 bytes for those scores. **Peak RAM**
covers the whole process, including the model, CSV reader and working
buffers. [Reproduce the measurements](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#reusing-ranking-scores).

</details>

### When a whole query can be reused

Suppose someone saw two site areas. All 292 remaining candidates get
`seen_count = 2`. Shuffling those copies of `2` cannot change the ranking.
**Zero change does not mean the feature is useless.** A network can use
the history length to give a different weight to another input. To test
that, [train with and without it](tuning.md#compare-feature-sets).

```sh
cargo playbook --only msweb
cargo tabrivet importance RUN/msweb/ranking/best.safetensors RUN/msweb/validation.csv --batch-size 128 --threads 1 --permutations 10 --seed 42 --shuffle-group seen_count
```

Replace `RUN` with the folder printed by the first command. Check
`per_shuffle`: all ten changes are zero. Try `--shuffle-group text`
instead. Only **188 of 3,398 visitors** had identical text scores for
all candidates. The native ranker checks the encoded values once per
query, including missing flags. If the selected inputs are constant,
it reuses that query’s original NDCG@10 for every draw.

**How much time does this save?** Both versions reuse unchanged rows.
The second also reuses whole queries. On Retail, shuffling just the
shopper’s history length took **114 ms instead of 123 ms** with one
thread. Peak RAM held at **7.94 MiB**. For the three groups that vary
in every query, both versions took about **603 ms**.

Switch from **Context only** to **Groups**, then pick a timing pair.
Each bar starts at zero. The scale stays fixed across the six pairs for
a given request and thread count.

<div class="tr-response" data-query-reuse hidden>
<template><!--
{{#include ../design/shuffle-queries.json}}
--></template>
</div>

**When is it worth it?** For Microsoft Web, checking only `seen_count`
cut median time by **11–14%** across two sessions and both thread
settings. In the one-thread repeat, time fell from **420 to 373 ms**
and peak RAM from **8.12 to 8.01 MiB**. The three groups tell a less
consistent story: one thread took **31% longer** in the first session
and **0.4% longer** when we reversed the run order.

<div class="tr-figures">
<img src="assets/benchmark-shuffle-queries-one.svg" alt="One thread. Time as a percent of row reuse (100%), lower is better. Singles, groups, context: Cars 97.2, 98.5, 97.2; Retail 98.6, 100.0, 92.4; Web 97.1, 130.6, 87.3; synthetic 71.4, 79.8, 27.9; Web repeat 97.4, 100.4, 88.8.">
<img src="assets/benchmark-shuffle-queries-four.svg" alt="Four threads. Time as a percent of row reuse (100%), lower is better. Singles, groups, context: Cars 97.3, 99.3, 96.6; Retail 101.5, 99.5, 88.0; Web 112.5, 62.9, 85.8; synthetic 76.6, 79.1, 31.5; Web repeat 103.6, 97.3, 85.7.">
</div>

**Row reuse = 100%** for each request. A bar at 80 means the same
request took 20% less time with query reuse. The largest saving came
from a synthetic example with a shared category that has 1,000 levels.

<details>
<summary>One and four scoring threads · 180 pairs with wall time and peak RAM</summary>

{{#include ../design/shuffle-queries.md}}

**Singles** tests each input separately. **Groups** uses the same
sets as the shuffle explorer above for the three real datasets.
**Context only** uses inputs that are fixed within each search, shopper
or visit. The extra **wide** example is synthetic: ten candidates per
query and a category with 1,000 levels. Its five groups are the four
individual inputs plus one pair. Time and RAM are medians of six processes.
**Paired Δ** is the median of six time differences (query minus row).
**Faster** counts rounds where query reuse took less time.

</details>

[Run the Rust benchmark or inspect all timings](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#reusing-whole-queries).
