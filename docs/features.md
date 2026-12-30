# Dense and sparse features

How do you turn purchases into a shopper profile? Multiply a sparse row
of purchase counts by dense product vectors. The result is a weighted
sum you can inspect, search or use as an input.

```sh
cargo run --locked --release --no-default-features --example features
```

This [Rust example](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/features.rs)
uses the bundled Online Retail data. It finds **21 products** in shopper
0’s history before August 2011. The strongest terms are **alarm**,
**bakelike** and **clock**. The closest item is a red alarm clock.

## Choose a matrix

| What you have | Rust operation |
| --- | --- |
| A flat buffer, e.g. three coordinates per point | `DenseMatrix::from_flat(3, values)` takes ownership in row order. |
| A sensor window | `SignalStats::from_samples(&samples)?` gives four [time-domain features](#summarize-a-signal-window) in one pass. |
| Purchases arriving in time order | `PriorEvents::observe` returns [earlier activity for a key](#use-only-earlier-events), excluding timestamp ties. |
| Raw rows for a fitted model | `model.transform_batch(&rows)` returns [the exact inputs to the first layer](predict.md#export-and-reuse-network-inputs) as a `DenseMatrix`. |
| Mostly zero model inputs | `model.transform_sparse(&rows, budget)` writes CSR for [CPU prediction and embeddings](predict.md#score-sparse-inputs-on-cpu). [Watch the columns move](sparse-inputs.md#follow-one-visitor). |
| Unordered `(row, column, weight)` triples | `CsrMatrix::from_triplets(rows, columns, entries)` sums duplicates and removes zeros. |
| A stream of rows with increasing column IDs | `CsrMatrix::from_sorted_rows(columns, rows)` skips the global sort. Use an empty row for no events. |
| Existing CSR buffers | `CsrMatrix::from_csr_parts(columns, offsets, pairs)` checks and takes ownership of sorted rows without copying. `csr_parts()` borrows both slices. |
| CSR counts with too many possible columns | [`CsrFrequencyFilter`](#keep-common-csr-count-columns) learns common columns on training rows and reuses them on queries. |
| Fallible rows or a fixed byte budget | `CsrBuilder::new(columns, budget)?` appends [one row at a time](#read-one-row-at-a-time). |
| Purchase days and shopper IDs | [`PurchaseHistory::window`](retail.md#export-a-purchase-window) returns aligned IDs, earlier counts and binary labels. Use `counts_before` to skip the labels. |
| Learned product embeddings | `model.embed_batch(&rows)` returns a `DenseMatrix`. [Reuse it for predictions](embedding-reuse.md) before normalizing. Keep one model and a consistent product order. |
| Text descriptions | `Tfidf::fit(&names, limit)?.transform(&names)?` returns a sparse product × word matrix. |
| Searchable titles | [`text::SearchIndex`](story-search.md) builds a word × document index with BM25 or TF-IDF weights. [Save it for another process](story-search.md#save-the-index-for-later). |
| A single sparse query | `postings.search_session()` [borrows a CSR index](story-search.md#bring-your-own-weights) and reuses the search buffers. |
| Only certain items are available | [`session.search_within(query, ids, k)`](story-search.md#search-only-available-titles) uses the original scores but selects only from the supplied IDs. Works for text and sparse queries. |
| Dense product vectors and a different list per shopper | [`CosineIndex::search_within`](dense-filter.md#try-the-search-in-rust) scores only eligible rows, with Float32 or Int8 coordinates. |
| Sparse product vectors, including zero and negative matches | [`SparseCosineIndex::session`](embeddings.md#keep-sparse-product-vectors-sparse) keeps the product rows compressed. Supply a CSR query and sorted eligible product IDs. |
| Labeled short texts | [Fit a word dictionary and a classifier](#train-directly-on-sparse-rows), optionally adding [character triples](#recognize-part-of-a-new-word). |
| Mostly nonzero measurements | [Train on dense rows](#train-directly-on-dense-rows) without allocating a second matrix. |
| Class labels and a fixed memory budget | [Fit a ridge classifier](#classify-with-ridge) on dense or CSR rows. |
| Two sparse inputs | `history.mul_sparse(&text, max_bytes)?` keeps every nonzero product in CSR. |
| One sparse row at a time | `let mut product = text.product_session(max_bytes)?;` then `product.row(weights)?` or [`product.normalized_row(weights)?`](live-profiles.md#build-the-query-in-rust). The result borrows the workspace. |
| A few matches per row | `profiles.mul_sparse_top_k(&index, k, max_bytes)?` keeps up to k positive scores. Use `mul_dense_top_k` for a dense index. |
| Scores already in CSR | `scores.top_k(k, max_bytes)?` [keeps the largest positive entries](#keep-fewer-links) in each row. |
| Lists with different score scales | `CsrMatrix::fuse_ranks(&sources, k, 60, max_bytes)?` combines [rank positions](#6-combine-two-rankings). |
| Repeated hybrid searches | `HybridIndex::new(text, graph, budget)?` [reuses both indexes](#7-reuse-the-catalog-across-batches) across batches. |
| Different interests per search | `HybridQuery::new(history).with_content(recent)` [changes only the text profile](#different-signals-for-text-and-buyers). |
| Some products sold out | [`search_within`](#recommend-only-available-products) limits both sources before their top votes. |
| A single shopper | `index.session()` [reuses one caller’s buffers](indexing.md#one-shopper-at-a-time). |
| Ordered clicks | `Transitions::probabilities()` gives a dense [current × next matrix](#from-clicks-to-transitions). |
| Large catalog, a few successors per product | `NextItems::after(id)` borrows a [ranked list of likely next products](repeats.md#try-likely-next-products). |
| Observed user and movie ratings | [`ratings::Config::fit`](ranking.md#predict-a-star-rating) learns biases and optional factors without allocating a user × movie matrix. |
| A new movie with known genres | [`ColdItems`](ranking.md#rate-a-movie-with-no-history) estimates a rating from the viewer’s history with those genres. |
| Recent history | `SuffixBuilder` [counts next events](#use-more-than-one-click) after paths of different lengths, storing only observed combinations. |
| Unordered baskets | `Associations::fit(&history, budget)?` estimates [support, confidence and lift](#is-a-pair-more-common-than-chance). |

**Dense** stores every cell as a 32-bit float. **CSR** (compressed sparse
rows) stores row offsets and sorted pairs of column IDs and values.
Indices start at zero. An absent sparse value means **zero**. If missing
and zero differ, model that distinction explicitly.

### Keep common CSR count columns

When counts are already in CSR—hashed buckets, products or sensors—you
can fit the column selection on training rows and reuse it for every
query batch. This example includes an empty training row.

```rust
use tabrivet::features::{CsrCountWeight, CsrFrequencyFilter};
use tabrivet::matrix::CsrMatrix;

let train = CsrMatrix::from_csr_parts(
    6, vec![0, 3, 6, 9, 9],
    vec![(0, 1.), (2, 9.), (4, 1.),
         (0, 4.), (2, 1.), (3, 1.),
         (0, 1.), (1, 2.), (3, 8.)],
)?;
let query = CsrMatrix::from_csr_parts(
    6, vec![0, 4, 5, 6],
    vec![(0, 4.), (2, 1.), (3, 9.), (5, 1.), (3, 1.), (5, 1.)],
)?;
let budget = CsrFrequencyFilter::fit_bytes(train.csr_parts().1.len(), 2)?;
let filter = CsrFrequencyFilter::fit(&train, 2, 2, budget)?;
assert_eq!(filter.columns().collect::<Vec<_>>(), [(0, 3), (2, 2)]);
let counts = filter.transform(&query, CsrCountWeight::Counts, 1024)?;
assert_eq!(counts.csr_parts().0, [0, 2, 2, 2]);
let weighted = filter.transform(&query, CsrCountWeight::SqrtIdf, 1024)?;
assert!((weighted.row(0)?[0].1 - 0.8741046).abs() < 1e-6);
assert!((weighted.row(0)?[1].1 - 0.48573777).abs() < 1e-6);
# Ok::<(), anyhow::Error>(())
```

Training document frequencies are `[3, 1, 2, 2, 1, 0]`. Columns 2 and 3
tie for the second slot, so the lower ID wins. Counting the query rows
as training data instead changes the retained IDs to `[0, 3]`. The fitted
filter never learns from a query; a discarded column and another query’s
arrival cannot change an existing projection.

`SqrtIdf` uses `sqrt(count × (1 + ln((N + 1)/(df + 1))))`, then L2
normalizes each row in Float64 before rounding to Float32. Unknown
columns are discarded, and empty projected rows keep their offsets.
Both modes reject negative or non-finite counts. The query width must
match training.

`fit_bytes` is a conservative logical peak for sorting stored coordinates,
selecting columns and retaining the model. It scales with stored nonzeros
and the cap, not the possible input width. The transform budget separately
covers output offsets and pairs. These budgets exclude the input,
allocator overhead, spare capacity and inline/stack state. A zero cap,
zero minimum frequency or fit that retains no columns is an error.

### Train directly on dense rows

If almost every feature is present, storing a column ID next to each
value can cost more than keeping the zeros. Give the online classifier
the same column order in training, validation and prediction.

```rust
use tabrivet::matrix::{DenseMatrix, classifier::{Architecture, Config}};
let x = DenseMatrix::from_flat(2, vec![1., 0., 2., 1., -1., 0., -2., 1.])?;
let valid = DenseMatrix::from_flat(2, vec![1.5, 0., -1.5, 0.])?;
let config = Config::new(Architecture::Logistic, 2);
let fit = config.fit_dense((&x, &[1, 1, 0, 0]), (&valid, &[1, 0]), 1024)?;
let p = fit.model.predict_proba_dense(&valid, 128)?;
assert!(p.row(0)?[1] > p.row(1)?[1]);
# Ok::<(), anyhow::Error>(())
```

`fit_bytes` budgets the same training buffers for both layouts. Count
the input matrices separately. With a ReLU layer, set `active_inputs`
to the typical number of nonzero features per row. On [HIGGS](bench-atlas.md#beyond-the-three-engine-table),
dense rows cut the online worker’s peak memory by 44.5%.

### Classify with ridge

Use ridge when you need a linear score for each class. In this example,
the first row belongs to class 0, the second to class 1. The call to
`decision_function` needs 32 bytes for four Float64 margins.

```rust
use tabrivet::matrix::{DenseMatrix, ridge::Config};
let x = DenseMatrix::from_flat(1, vec![-1., 1.])?;
let config = Config::new(2.);
let budget = config.classifier_bytes(1, 2)?;
let fit = config.fit_classifier(&x, &[0, 1], 2, budget)?;
let margins = fit.model.decision_function(&x, 32)?;
assert_eq!(margins, [0.5, -0.5, -0.5, 0.5]);
assert_eq!(fit.model.class(&margins[..2])?, 0);
# Ok::<(), anyhow::Error>(())
```

The largest margin wins. Ties go to the smaller class ID. Margins are
not probabilities. For CSR inputs use `fit_classifier_sparse` and
`decision_function_sparse`. [Compare the four classification tasks](bench-atlas.md#when-does-ridge-win).

### Normalize complete groups before ridge

When every measurement from an offline machine cycle is available,
`normalize_complete_groups` can remove a persistent per-machine offset
without adding the machine ID as a feature. It computes each column's
median and median absolute deviation in Float64, divides by the scaled
deviation with a floor, then clips. Optional recentering subtracts the
mean **after** clipping and does not clip a second time.
Without recentering, rounding to Float32 is adjusted inward if necessary
to keep the requested clip bound.

```rust
use tabrivet::matrix::{CompleteGroupRobust, DenseMatrix, ridge::Config};

let options = CompleteGroupRobust {
    mad_scale: 1.4826, scale_floor: 0.1, clip: 2., recenter: true,
};
let train = DenseMatrix::from_flat(1, vec![1., 3., 5., 101., 103., 105.])?;
let train_groups = [7_i64, 7, 7, 4, 4, 4];
let train_budget = train.complete_group_robust_bytes(&train_groups)?;
let train = train.normalize_complete_groups(&train_groups, options, train_budget)?;

// This is a separately collected, complete validation group.
let validation = DenseMatrix::from_flat(1, vec![201., 203., 205.])?;
let validation_groups = [12_i64, 12, 12];
let validation_budget = validation.complete_group_robust_bytes(&validation_groups)?;
let validation = validation.normalize_complete_groups(&validation_groups, options, validation_budget)?;
let config = Config::new(1.);
let fit = config.fit_classifier(&train, &[0, 0, 1, 0, 0, 1], 2, config.classifier_bytes(1, 2)?)?;
let margins = fit.model.decision_function(&validation, 3 * 2 * size_of::<f64>())?;
assert_eq!(margins.len(), 6);
# Ok::<(), anyhow::Error>(())
```

The byte estimate counts the output, one `(group key, row index)` per
row and reusable Float64 scratch for all rows. It excludes the borrowed
input, spare capacity, allocator overhead and stack. No matrix is cloned
per group. A group must be complete **within its own split**: a later row
can change all its results. Do not mix training and validation groups or
use an arbitrary minibatch as a fitted transform. Normalize a query batch
only when it is independently collected and genuinely complete; a single
future row needs a separately fitted calibration method. Labels are not
used. Centering sparse rows has different semantics and is not provided.

### Train directly on sparse rows

Does a message describe food or furniture? Give class `0` to food and
`1` to furniture. First learn the words on the training rows. Then use
that **same column order** for validation and new messages.

```rust,ignore
use tabrivet::features::BinaryVocabulary;
use tabrivet::matrix::classifier::{Architecture, Config, Output};

let train = ["green apple", "yellow pear", "pine chair", "oak table"];
let words = BinaryVocabulary::fit(train, 1, Default::default())?;
let budget = 1 << 20; // 1 MiB per call
let x = words.transform(train, budget)?;
let valid = words.transform(["apple pie", "oak chair"], budget)?;
let config = Config::new(Architecture::Relu { hidden: 8 }, 2);
let fit = config.fit((&x, &[0, 0, 1, 1]), (&valid, &[0, 1]), budget)?;

let new_rows = words.transform(["pear", "pine", "unknown"], budget)?;
fit.model.stream(&new_rows, Output::Probabilities, 1024, |i, p| {
    println!("row {i}: food {:.1}% · furniture {:.1}%", p[0]*100., p[1]*100.);
    Ok(())
})?;
```

`1` in `fit(train, 1, …)` means keep a word seen in at least one training
document. A word switches on at most once per row. The encoder lowercases
the whole string, then splits on non-alphanumeric characters. With
`try_fit` and `try_transform`, a stream of `anyhow::Result<String>` can
stop at a CSV error. Reopen the training stream to encode it.

**Try a simpler model.** Replace `Architecture::Relu { hidden: 8 }`
with `Architecture::Logistic`. Both train on CPU, visit each row once
per pass and restore the earliest pass with the lowest validation
**log loss ↓**. All-zero rows still get a prediction from the biases.
The four training rows here illustrate the API; use independent test
data to judge accuracy.

**Budget before fitting.** `config.fit_bytes(x.shape().0, x.shape().1)?`
counts parameters, AdaGrad accumulators, a checkpoint, row order, history
and scratch. Inputs and allocator overhead are extra. No dense document
matrix is allocated. `predict_proba` collects every row, `stream` reuses
a row buffer, and `embed` returns the hidden activations (raw logits for
logistic regression). Training uses the default `train` feature. Loading
and prediction work with `--no-default-features`.

### Select an epoch by balanced accuracy

Log loss gives every validation row equal weight. If each class matters
equally, you can instead select the epoch with the largest **unweighted
mean of class recalls**. Continuing the example above:

```rust,ignore
let selection = config.with_balanced_accuracy();
let required = selection.fit_bytes(x.shape().0, x.shape().1)?;
let chosen = selection.fit((&x, &[0, 0, 1, 1]), (&valid, &[0, 1]), required)?;
let epoch = chosen.fit.best_epoch; // one-based; earliest maximum wins
let mean_recall = chosen.validation_balanced_accuracy[epoch - 1];
println!("Selected epoch {epoch}: balanced accuracy {mean_recall:.3}");
```

For dense matrices use `selection.fit_dense`. The validation split must
contain at least one row of every configured class. Classes may appear in
any row order. Each epoch's ordinary log loss remains in
`chosen.fit.history`, while `validation_balanced_accuracy` holds the
corresponding values to **maximize**. Training still uses the same loss,
row order, and seed. `selection.fit_bytes` also counts two class-sized
integer arrays and one extra `f64` per epoch; it does not collect an
observations-by-classes prediction matrix.

For example, suppose three classes have 80, 22 and 4 validation rows.
An epoch that gets 80, 12 and 4 right has balanced accuracy
`(1 + 12/22 + 1) / 3 = 0.848485`. A later epoch may improve log loss
while getting 80, 22 and 0 right: ordinary accuracy rises from `0.905660`
to `0.962264`, but balanced accuracy falls to `0.666667`.

Class decisions use the returned `f32` probabilities; ties go to the
smallest class ID, as in `chosen.fit.model.class(probabilities)?`.
Selecting an epoch on validation data is not an independent estimate of
generalization. Evaluate the selected model on a later, untouched set of
groups or prompts.

```rust,ignore
use tabrivet::matrix::classifier::Classifier;
use std::path::Path;

let file = Path::new("desks.safetensors"); // choose a new file
let names = words.into_terms(); // move the ordered names without copying
fit.model.save(file, &names, &["food".into(), "furniture".into()])?;
let saved = Classifier::load(file, budget)?;
let restored = BinaryVocabulary::from_terms(saved.features, Default::default())?;
let rows = restored.transform(["pine chair"], budget)?;
let p = saved.model.predict_proba(&rows, budget)?;
println!("{:?}: {:?}", saved.labels, p.row(0)?);
```

The file carries the ordered mappings and weights. Keep the tokenizer
rules and limits with your application. `Classifier::inspect(file, budget)?`
returns the shape, feature and label lists and verified identity without
storing the weights. The load limit bounds file size; decoded strings and
weights also use memory. [Compare loading with inspection](bundles.md#measure-save-and-load).

### Reuse a word dictionary

Fit once on the training split or load the saved model once. Reuse the
encoder across batches. `column` looks up a single **already normalized**
term; `transform` handles case, punctuation and repeated words for you.

```rust
use tabrivet::features::BinaryVocabulary;

let vocab = BinaryVocabulary::fit(["red fox", "grey fox"], 1, Default::default())?;
assert_eq!(vocab.column("fox"), Some(0));
assert_eq!(vocab.column("Fox"), None);
let rows = vocab.transform(["Fox!", "fox FOX", "owl"], 128)?;
assert_eq!(rows.row(0)?, rows.row(1)?);
assert!(rows.row(2)?.is_empty());
println!("Lookup: {} bytes", vocab.lookup_bytes());
```

Small dictionaries like this one use binary search. Larger ones usually
build a lookup table with **8 bytes per retained word or triple**. A hash
narrows the search; the whole term must still match. Column order stays
the same. If a dictionary cannot use the table, the encoder falls back to
binary search and reports **0** extra lookup bytes.

`lookup_bytes()` counts the table separately from the strings and the
matrix. The `text` commands report it as `lookup_bytes`. The table is
rebuilt in memory, so it adds no bytes to a saved model. [Compare loading,
encoding and exporting a CSV](latency.md#how-much-does-word-lookup-cost).

### Recognize part of a new word

The word `catch` was never in the training data below. Can it still
activate the same columns as `cat`?

```rust
use tabrivet::features::TextFeatures;

let mode = TextFeatures::WordsAndTrigrams;
let vocab = mode.fit(["cat", "cats"], 2, Default::default())?;
assert!(vocab.terms().eq(["~^ca", "~cat"]));
let x = vocab.transform(["catch", "dog"], 128)?;
assert!(x.row_lengths().eq([2, 0]));
```

Pad each word with `^` and `$`. The windows of three characters in
`^cat$` are `^ca`, `cat` and `at$`. The `~` keeps a window separate
from a whole word. Only the first two windows occur in **both** training
documents. Setting `min_df: 2` in a recipe applies this rule independently
to each word and each window. Repeated matches in one row count once.

The [two review recipes](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/tree/main/examples/reviews)
show both modes. Choose `features: words_and_trigrams` for the richer
one. [Edit an example](reviews.md#try-a-review) or
[evaluate the saved model](classification.md#evaluate-labeled-text)
before relying on the extra matches: a shared spelling need not mean
a shared label.

### Use only earlier events

Suppose a model needs to know how often a shopper has ordered and how
long it has been since the last order. Process events in time order,
**before** shuffling training rows. Use the same stream across batches.

```rust
use tabrivet::features::PriorEvents;

let mut orders = PriorEvents::new(10_000); // limit on distinct keys
assert_eq!(orders.observe("shopper", 10, 12.0)?, None);
assert_eq!(orders.observe("shopper", 10, 18.0)?, None);
let prior = orders.observe("shopper", 14, 99.0)?.unwrap();
assert_eq!(prior.count, 2);
assert_eq!(prior.elapsed, 4); // same time unit as the input
assert_eq!(prior.mean, 15.0);
```

Both orders at time 10 see an empty history. At time 14 the current
amount, 99, does not affect the returned mean. `before(&key, time)` reads
without recording an event. A time earlier than the latest observation
on **any** key is an error. A nonfinite value, sum overflow or a new key
beyond the limit also fails without advancing the stream.

Record only values available at arrival. For online predictions, update
with earlier inputs even during validation and testing. If all forecasts
must be made at once, stop recording at the forecast cutoff and use
`before` for each future time. The map holds one summary per key; budget
for that state in addition to the model.

An order’s delivery time is unknown at purchase. Query at purchase,
then record the duration when the parcel arrives. Use the same time
unit for both events. A delivery at the exact query time stays hidden:

```rust
use tabrivet::features::PriorEvents;

let mut deliveries = PriorEvents::new(100_000);
let seller = 27_u32;
assert!(deliveries.before(&seller, 10)?.is_none()); // purchase
deliveries.observe(seller, 14, 4.0)?;               // delivered after four days
assert!(deliveries.before(&seller, 14)?.is_none());
assert_eq!(deliveries.before(&seller, 15)?.unwrap().mean, 4.0);
```

In the [Olist experiment](bench-atlas.md#which-orders-will-arrive-late),
we stopped recording deliveries before validation. The
[Rust example](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/native/bench_atlas/deliveries.rs)
queries three histories per purchase: seller, state pair and postal area.

### Summarize a signal window

```rust
use tabrivet::features::SignalStats;

let s = SignalStats::from_samples(&[2., 4., 4., 4., 5., 5., 7., 9.])?;
assert_eq!([s.mean, s.std, s.min, s.max], [5., 2., 2., 9.]);
```

The population variance divides by the window length. One constant-size
accumulator handles each channel, even for a long recording. An empty
slice, NaN or infinite sample returns an error. Repeat for each of the
nine channels in the [phone activity recipe](recipes.md#read-a-phone-sensor)
to make 36 inputs. Reversing the samples gives the same four statistics:
you lose the order of the movements.

### Read one row at a time

Suppose a CSV field lists the page IDs a visitor saw. Read directly
into CSR without first collecting a vector for every visitor:

```rust,ignore
use tabrivet::matrix::CsrBuilder;

let mut rows = CsrBuilder::new(294, 4 << 20)?; // 4 MiB for CSR
for field in ["1 4", "", "8 32 54 55"] {
    rows.try_push_row(field.split_whitespace().map(|s| Ok((s.parse()?, 1.))))?;
}
let visits = rows.finish()?; // 3 rows; the middle one is empty
```

Use `push_row([(2, 1.), (5, 3.)])` for already parsed cells. IDs must
increase within a row. If parsing, validation or the [byte budget](#check-the-memory-budget)
fails, the row does not count. Fix and retry it, or propagate the error
with `?` to keep visitor IDs aligned with labels.

### Select the same rows from two matrices

Use one list of indices to gather a mini-batch from dense features
and sparse labels. Selection keeps the order you specify. Repeated
indices sample a row more than once. Empty histories still take a row.

```rust,ignore
use tabrivet::matrix::{CsrMatrix, DenseMatrix};

let x = DenseMatrix::from_flat(1, vec![5., 8., 3.])?;
let y = CsrMatrix::from_triplets(3, 20, [(1, 4, 1.)])?;
let ids = [1, 2, 1];
let features = x.select_rows(&ids, 12)?;
let labels = y.select_rows(&ids, 48)?;
assert_eq!(features.into_flat(), [8., 3., 8.]);
assert!(labels.row_lengths().eq([1, 0, 1]));
```

Each byte limit applies to that output alone. Here three floats take
12 bytes. Two sparse pairs and four 64-bit offsets take 48 bytes.
Both methods reject an empty selection or an invalid index. To inspect
one row without copying, use `x.row(1)?` or `y.row(1)?`.

## 1. Turn text into product vectors

Fit the word dictionary on the catalog known at the first cutoff.
**TF-IDF** counts each word, gives common words less weight and scales
each nonempty row to length one. The 128 descriptions yield 233 columns.

```rust,ignore
{{#include ../examples/features.rs:text}}
```

Reuse `encoder` for new text. Unknown words are ignored. A description
with no known terms becomes a zero row: use a fallback before cosine
search. `1024` limits the number of distinct terms, not the number of
products. Fitting fails if the vocabulary exceeds the limit.

<details>
<summary>Exact tokenization and weighting</summary>

Split on non-alphanumeric characters and lowercase Unicode words. There
is no stemming or language-specific word segmentation. Columns are in
lexical order. Multiply the count by `1 + ln((1 + N) / (1 + df))`, where
`N` is the number of reference descriptions and `df` counts descriptions
containing the word. Repetitions affect the count but not `df`. Divide
the resulting row by its L2 norm if nonzero.

</details>

## 2. Project a sparse history

The event log already contains one row per shopper, product and purchase
day. Different days for the same item become a larger weight. We need
only **one** output vector for this shopper.

```rust,ignore
{{#include ../examples/features.rs:row}}
```

The dimensions are **1 × 128** times **128 × 233** → **1 × 233**.
`mul_dense_row` overwrites the output slice. Reuse it for another row.
For all shoppers, `history.mul_dense(&items, max_bytes)?` checks the
output size before allocating. Normalize the result with `normalize_rows()`
if you need unit vectors.

With many terms, keep **both** inputs sparse. `mul_sparse_row` overwrites
one dense buffer. Here it produces exactly the same 233 values:

```rust,ignore
{{#include ../examples/features.rs:sparse-row}}
```

[`PurchaseLog::from_sparse`](candidates.md#send-only-retrieved-rows-to-ranknet)
uses this operation when generating rows for training or ranking in memory.
For just a few profiles, [request the counts by shopper ID](retail.md#look-up-one-shopper)
with `log.history_for(cutoff, &ids, max_bytes)?`. It keeps empty rows and
repeated IDs in place. For one request at a time, [borrow a row from a
history session](retail.md#borrow-one-history-row-at-a-time).
To find when each product was last bought, pair the row with
[`past.item_ages(row)?`](retail.md#follow-one-shopper-across-windows).
Both slices contain only the products this shopper has bought.

## 3. Read the result

```rust,ignore
{{#include ../examples/features.rs:inspect}}
```

The top words share a weight of 5.15. The red, green and pink alarm
clocks have cosine similarities **0.659**, **0.582** and **0.571**.
Higher means closer to the shopper’s text profile. A similarity score
is not a probability of purchase. [Train a ranker](retail.md) to combine
it with popularity and repeat behavior.

## 4. Search all shoppers at once

The [candidates example](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/candidates.rs)
builds `history` for all 2,920 shoppers, one row each. Its columns
use the same product IDs as the rows of `text`. Keep both matrices
in compressed sparse rows (CSR). Sum the purchased product vectors,
then normalize before searching:

```sh
cargo run --locked --release --no-default-features --example candidates
```

```rust,ignore
{{#include ../examples/candidates.rs:profiles}}
let hits = profiles.mul_sparse_top_k(&words_to_items, 10, budget)?;
for (shopper, ids) in hits.ranked_columns().take(2).enumerate() {
    println!("{shopper}: {ids:?}");
}
```

The **2,920 × 233** profiles times the **233 × 128** index produce up to
ten products per shopper. The sparse search visits only products sharing
a term. A tie favors the smaller product ID. `row(i)` is in **column**
order; `ranked_columns()` gives one list of IDs per row in **score**
order. Empty results stay empty. For evaluation,
`hits.report_shortlists(&labels, &[1, 3, 10])?` [scores the matrix
directly](sparse-reports.md#choose-a-rust-report).

For signed features, `mul_sparse` keeps negatives too. Convert a dense
result with `to_sparse(max_bytes)` for all nonzeros or
`to_sparse_top_k(k, max_bytes)` for positive scores only. All
top-k methods accept 1–65,536. [Compare three search strategies on
2,877 products](candidates.md#compare-speed-and-ram).

### Let a previous purchase compete

Suppose a shopper bought a mug twice. Other buyers suggest tea with
score 0.5, but the mug has no incoming links. Add half a point per
purchase day **before choosing the winner**. The mug now scores 1.0.

```rust,ignore
let pool = history.mul_sparse_add_top_k(&graph, &history, 0.5, 50, budget)?;
```

This keeps one row of scores at a time. If you have room to keep the
**full** product `let scores = history.mul_sparse(&graph, budget)?;`,
try several weights with `scores.add_scaled_top_k(&history, weight, 50, budget)?`.
Truncating the product first can discard the eventual winner. The
adjustment can also be a penalty: pass a negative weight. [Count which
hits were new to each shopper](ranking.md#did-the-list-find-anything-new).

### Give recent purchases more weight

A shopper bought a mug on days 6 and 8. At day 10, with a **two-day
half-life**, those purchases contribute ¼ and ½. The mug’s new weight is
**¾**. A second purchase on day 8 adds nothing. Day 10 is still hidden.

```sh
cargo run --locked --release --no-default-features --example decay -- --half-life-days 60 --shopper 0
```

In [the example](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/decay.rs),
day 243 starts August. Freeze the earlier shoppers, counts and weights
together. Look up later purchases only to check the results.

```rust,ignore
{{#include ../examples/decay.rs:snapshot}}
```

Try `let bonus = history;` and then `let bonus = &recent;`. Use the
same `weight` for both. The graph and shopper order stay fixed.

```rust,ignore
{{#include ../examples/decay.rs:search}}
```

`before_with_decay` returns a second sparse matrix, bounded by `budget`
in bytes for its offsets and entries. It sums weights in `f64` and rounds
once per shopper and item to `f32`. An old purchase can round to zero.
Always pass the original `history` when counting repeats or excluding
seen items. A shopper with no remaining weight keeps an empty row.

For your own rule, give `before_with_affinity` a function from age in
days to a finite, nonnegative weight. Here only the last 30 days count:

```rust,ignore
let (past, month) = log.before_with_affinity(243, budget, |age| f64::from(age <= 30))?;
let age = past.days_since_last_purchase(0)?; // row zero, not shopper ID zero
```

[Follow the red clock](decay.md#follow-the-red-clock) to see why the
product with the largest bonus need not be the first recommendation.

### Recommend only unseen items

Suppose the two highest scores are for pages already visited. Taking
the top three and deleting those pages leaves only one suggestion.
**Exclude before selecting** to keep the next three available matches.

```rust,ignore
// Profiles: visitor × word. Index: word × page. Seen: visitor × page.
let hits = profiles.mul_sparse_top_k_excluding(&index, &seen, 3, budget)?;
```

The mask must have the **output shape**. Every stored location excludes
that item for that visitor, regardless of its weight. The sparse product
uses its existing column lookup. For a dense right side, call
`mul_dense_top_k_excluding` with the same arguments. Both keep only
positive scores, so a visitor may still get fewer than three.

## Check the memory budget

Call `history.summary()` before choosing a representation. At the
1 August cutoff, **30,946 of 373,760** shopper–product cells were
nonzero: **8.28% density**.

<figure class="tr-alerts">
<figcaption>2,920 shoppers × 128 products · buffer size ↓</figcaption>
<div><span>Dense</span><span class="tr-track" aria-hidden="true"><i style="width:100%"></i></span><b>1,460 KiB</b></div>
<div><span>CSR</span><span class="tr-track" aria-hidden="true"><i style="width:18.1223%"></i></span><b>264.6 KiB</b></div>
<p>On a 64-bit host, CSR stores 30,946 pairs and 2,921 offsets at eight bytes each. Each dense cell takes four bytes.</p>
</figure>

These are logical buffer sizes. Capacity, temporary sorting space and
the rest of the process count separately toward [peak RAM](metrics.md#speed-and-memory).
`to_dense`, `mul_dense` and `presence_cosines` take a byte budget for
their dense output. Transpose a CSR matrix with `transpose()` to access
items by shopper or shoppers by item without materializing every cell.

For sparse products and conversions the output budget covers **pairs
plus row offsets**. On a 64-bit host, budget `8 × (rows + 1 + rows × k)`
bytes for up to `k` entries per row. The sparse product also reuses
scratch for one row of touched columns. Its lookup table uses four bytes
per column up to 2²⁰ columns and a sparse map for wider inputs. The
streamed dense method needs one additional dense score row.

## 5. Find products bought by the same shoppers

Text search can miss a teapot when the search term is “mug”. Try
**co-purchase** instead. If 100 shoppers bought a mug, 25 bought a
teapot and 15 bought both, their similarity is `15 / √(100 × 25) = 0.30`.
Each shopper counts once per item, even after repeat purchases.
[Explore all 128 products](related.md#explore-the-links) and see which
links survive a higher minimum buyer count.

```rust,ignore
// One row per product: up to ten OTHER products sharing at least two buyers.
let graph = history.presence_neighbors(10, 2, budget)?;
// Weight those neighbors by the shopper’s purchase days. Keep 50 candidates.
let pool = history.mul_sparse_top_k(&graph, 50, budget)?;
```

`presence_neighbors` counts only pairs that share a shopper. It excludes
the diagonal **before** choosing the highest scores. Ties favor smaller
item IDs. An item can make another’s top ten without the reverse being
true. A past purchase can still return via a different product. Use
`ranked_columns()` to read the lists in score order.

Choose the minimum shared buyers with care: two items bought only by the
same one shopper have a perfect cosine of 1. Requiring two buyers removes
that pair but can leave rare items with no neighbors. Build the graph from
the **past** only and [count retrieval misses](ranking.md#count-retrieval-misses)
on the entire future label matrix.

For all pairs including self-matches, `history.presence_cosines(max_bytes)?`
produces a dense square table. An empty column has zero similarity to every
column. The output grows quadratically: 128 products need 64 KiB; 4,096
need 64 MiB. On a square similarity matrix, `to_sparse_neighbors(k, budget)`
drops the diagonal before selecting the top positive scores. Starting
directly with `presence_neighbors` avoids building the dense table. Its
scratch holds a CSR transpose, four bytes per product for counts and one
row of touched products.

### Weight repeat orders with BM25

Suppose two shoppers bought a mug and a clock. One bought only those
two items. The other bought nearly the whole catalog. The first pair
is a more specific clue. **Buyer BM25** gives it more weight. Buying
the mug on several days strengthens that clue, with diminishing returns.

```rust,ignore
use tabrivet::features::Bm25Params;

// Rows are shoppers, columns are products. Use nonnegative counts.
let graph = history.bm25_neighbors(10, Bm25Params::default(), budget)?;
let pool = history.mul_sparse_top_k(&graph, 50, budget)?;
// For discovery only, remove past products before choosing the best 50.
let unseen = history.mul_sparse_top_k_excluding(&graph, history, 50, budget)?;
```

The graph weights **shared buyers**. The query still uses the shopper’s
original counts. You can fit on one set of shoppers and query with
another as long as product IDs and catalog width agree.

- `k1` controls how quickly counts saturate. The default is `1.2`.
  Set it to `0` for presence alone in the graph.
- `b` controls how much to discount popular products. The default is
  `0.75`; `0` ignores total demand and `1` applies the full adjustment.
- Keep empty product columns. They affect both mean demand and the
  buyer weight `ln(products) − ln(1 + distinct products bought)`.
  With all but one product, a shopper contributes zero. With every
  product, the two weights are negative and their product is positive.

Each link is a dot product, so it can exceed one. The graph keeps
positive links to **other** items only, with smaller IDs first on ties.
`budget` covers its CSR output. Scratch grows with purchases, shoppers
and products, without a dense product square.
[Try item 82](related.md#what-if-basket-size-matters),
[compare first-time and repeat hits](buyer-bm25.md#who-gets-a-match) or
[use BM25 on words instead](story-search.md).

### Split one vote among other items

Suppose one shopper buys a mug and tea, another buys a mug, tea and
a pot, and a third buys only a mug. **Starting from the mug**, the
first shopper gives tea a whole vote. The second splits one vote
between tea and the pot. The third has no other item to suggest.
Average over the **two** voters: tea gets **0.75**, the pot **0.25**.

```rust,ignore
let graph = history.peer_votes(50, budget)?;
let hits = seen.mul_sparse_top_k_excluding(&graph, &seen, 10, budget)?;
```

`history` and `seen` must share a catalog. Only presence matters when
building the graph. Multiplication uses the **weights** in `seen`.
Use ones to give each visible item equal weight. For repeat purchases,
use `history.mul_sparse_top_k(&graph, 50, budget)?` to allow prior items.

Each source keeps up to 50 positive links here, with smaller IDs first
on ties. Cutting a list short discards its remaining votes. The links
are directional: from the pot, the mug gets **0.50**. `budget` covers
pairs and offsets for each CSR result. Construction also needs a sparse
transpose, eight bytes per item and a row of touched items.

Try [seven link limits](peer-votes.md#how-many-links-do-you-need),
[the same rule on two catalogs](peer-votes.md#does-it-work-for-shopping)
or [turn the votes into a RankNet feature](peer-votes.md#from-a-rule-to-a-neural-input).

### Keep fewer links

Suppose you want to try 50, 20 and 10 links per product. Build the
largest graph once, then keep the strongest links in each row:

```rust,ignore
let mut graph = history.peer_votes(50, budget)?;
for links in [20, 10] {
    graph = graph.top_k(links, budget)?;
    let pool = history.mul_sparse_top_k(&graph, 50, budget)?;
    println!("{links} links: {} candidates", pool.summary().nonzero);
}
```

You get the same IDs and weights as building each graph directly.
If two items tie for last place, the smaller ID wins. `top_k` drops
negative scores and keeps the remaining entries in **column order**.
Use `ranked_columns()` for best first.

The budget applies to the new graph. During selection, the previous
graph is still live and the working buffer holds up to **2 × k pairs**
(320 bytes for 20 links). You can shrink a graph this way but cannot
recover discarded links. **Run retrieval again** after each change:
different links can put different products at the top.

[Try a 256 KiB budget](graph-sweep.md#try-a-storage-budget) or run
`cargo xtask graph-sweep --archive` for both catalogs.

### Is a pair more common than chance?

Suppose 100 of **1,000** shoppers bought a mug, 25 bought a teapot
and 15 bought both. The direction matters if you’re using one purchase
to suggest another.

```rust,ignore
use tabrivet::features::Associations;

let pairs = Associations::fit(&history, 1 << 20)?; // up to 1 MiB
let rule = pairs.rule(mug, pot)?;
println!("{} together · lift {:?}", rule.shared, rule.lift);
```

| Statistic | Mug → pot | Pot → mug | Read it as |
| --- | ---: | ---: | --- |
| Support | 1.5% | 1.5% | 15 out of 1,000 bought both. |
| Confidence | 15% | 60% | Among buyers of the first item, how many bought the second? |
| Lift | 6× | 6× | Compared with the second item’s overall rate. 1× means no association. |

This describes baskets, not purchase order. Fit on **separate reference
rows** before hiding items for a recommendation task. Check `shared`
alongside lift: two rare items can look impressive after one co-purchase.
If an item was never observed, lift is `None`. If both appeared but never
together, it’s `Some(0.)`. Empty baskets count in the total.
Try [swapping two site areas](msweb.md#read-a-co-visit-rule) on 19,522
reference visitors to see which rates change.

The buffer stores each pair once and each item’s count on the diagonal:
`4 × items × (items + 1) / 2` bytes. For 294 items, that’s **173,460
bytes**. `storage_bytes()` reports this buffer, not process RAM. Prefer
the sparse neighbor graph for a wide catalog.

### Turn a set of visits into ranking inputs

For one candidate, summarize the rules from **each** visible area to
that candidate. `queries` uses the same columns as the reference matrix.
Each nonzero means present, regardless of its value.

```rust,ignore
let x = pairs.summarize(&queries, row, candidate)?;
println!("{} of {} visible areas have history", x.known_count, x.seen_count);
println!("Mean confidence {:.2}% · strongest lift {:.2}×",
         100. * x.mean_confidence, x.max_lift);
```

For Support Desktop and Search → Knowledge Base, the two confidences
are 39.93% and 15.01%. Their mean is **27.47%**. The maximum describes
the strongest single rule. These are inputs for the ranker, not a
probability conditioned on both visits.

`summarize` scans one nonempty row without building a dense similarity
table. It rejects a candidate already in the row. Missing evidence adds
zero, including in the mean. Check `known_count` and `candidate_count`
before interpreting a zero. See the [eight inputs](msweb.md#build-the-ranking-table)
and [how to draw alternatives](ranking.md#sample-training-alternatives).

## 6. Combine two rankings

Text returns a cosine. A buyer graph returns a sum across purchases.
Adding those numbers directly can let the larger scale dominate.
**Reciprocal rank fusion** gives each item a vote based on its place
in each list: `weight / (constant + rank)`, starting at rank 1.
An absent item gets no vote.

```rust,ignore
use tabrivet::matrix::CsrMatrix;

// Same shopper and same three product IDs in both matrices.
let text = CsrMatrix::from_sorted_rows(3, [[(0, 0.9), (1, 0.7)]])?;
let buyers = CsrMatrix::from_sorted_rows(3, [[(1, 7.), (2, 12.)]])?;
let sources = [(&text, 1.), (&buyers, 1.)];
let pool = CsrMatrix::fuse_ranks(&sources, 1, 60, 256)?;
assert_eq!(pool.row(0)?, [(1, 2. / 62.)]);
```

Item 1 placed **second twice**. Its combined score, `2 / 62`, beats
the two first-place items at `1 / 61` each. With a constant of zero
all three tie at 1, so item 0 wins. Raise a source’s weight to give it
more influence. [Try the weights on a teapot](hybrid.md#why-the-teapot-wins)
and compare results on earlier windows.

- Align shopper and item IDs first. Equal shapes alone do not guarantee
  that column 1 means the same product.
- Stored scores, including negatives, count. CSR drops zeros. Weights
  must be finite and nonnegative, with at least one positive.
- The output budget covers pairs and offsets. Scratch holds one ranked
  input row, one combined row and the [column lookup](#check-the-memory-budget).
  Truncate **after** summing votes. Ties favor smaller IDs.

Use `pool.report_recommendations(&labels, &[10, 50])?` to [measure
relevance and catalog coverage](ranking.md#how-much-of-the-catalog-appeared).
Or pass `Some(&pool)` to [RankNet](candidates.md#send-only-retrieved-rows-to-ranknet)
to learn the final order from named features.

## 7. Reuse the catalog across batches

If you serve many batches, build the product links and the word index
once. Use the **same product IDs** in the catalog, graph and queries.
The query rows can belong to entirely new shoppers.

```rust,ignore
use tabrivet::matrix::HybridIndex;

let budget = 64 << 20;
let graph = history.presence_neighbors(10, 1, budget)?;
let index = HybridIndex::new(text, graph, budget)?.with_threads(4)?;
println!("Index: {} bytes", index.sparse_bytes());
let pool = index.search(history, 50, budget)?;
```

For each shopper, `search` builds a profile from purchase days, finds
up to 50 positive matches **per source**, then keeps up to 50 after
fusion. It uses equal weights and constant 60. To customize the vote,
call `.with_fusion([2., 1.], 60)?` to double the text weight. The text
rows should have unit length for cosine similarity, as `Tfidf` produces.
Rebuild the graph when changing the reference period. Future purchases
belong in the labels, never in that graph.

For discovery, call `let index = index.exclude_seen();`. Items in the
original history cannot occupy a slot or take a vote in either source,
even if you change the scoring inputs. Leave this off for recurring purchases
such as [Online Retail](hybrid.md).

Use `search` for a CSR pool in product-ID order. To **stream** suggestions
in score order without collecting the pool, use `search_each` instead:

```rust,ignore
index.search_each(history, 50, |row, ranked| {
    // Includes empty lists. Use the first ten of this 50-item search.
    for &(item, score) in ranked.iter().take(10) {
        println!("{row},{item},{score}");
    }
    Ok(())
})?;
```

Calling `search` with `k = 10` also narrows both source lists to ten.
That can change who wins the vote. Take a prefix **after** fusion when
you want the first ten of the original 50.

The two byte limits are independent. The constructor checks the product
vectors, their transpose and the graph together. `search` checks only
the final pool. Each worker also needs temporary score and lookup buffers.
Start with the default single thread, then [compare time and peak RAM](indexing.md)
with `cargo xtask index`. Multiple workers still deliver rows in input order.

When shoppers arrive one at a time, create [a session](indexing.md#one-shopper-at-a-time)
once and call `session.search(history.row(i)?, 50)?` for each arrival.
The best-first slice borrows the session until its next use.
[Compare p50, p99 and peak RAM](requests.md#one-shopper-at-a-time)
with starting a separate search for each row.

### Recommend only available products

Keep your catalog and its original IDs. Give both searches the same
**increasing list of available products**. The next match can then
take the place of a sold-out item in each list. Both lists vote again,
so even the order of products still in stock can change.

```sh
cargo run --locked --no-default-features --example hybrid_query -- --shopper 0 --within 0,4,8,12,16,20,24,28 --exclude-seen
```

Remove `--exclude-seen` to allow repeats. A past purchase still helps
find similar products even if you cannot sell it today.
For shopper **0**, the **Count** list starts with product **4** (a lunch
bag), **28** (a harmonica) and **12** (a metal sign). Remove `4` from the
command and check which product moves into the first three.
[See the answer](hybrid-stock.md#change-the-shopping-list) or
[follow a buyer](hybrid-stock.md#follow-a-buyer) whose top ten get worse.

```rust,ignore
use tabrivet::matrix::HybridQuery;

let available = &[0, 4, 8, 12, 16, 20, 24, 28];
let query = HybridQuery::new(history);
let pool = index.search_within(query, available, 50, budget)?;
let mut session = index.session();
let best = session.search_within(query.row(0)?, available, 50)?;
```

The batch returns a CSR matrix in original product order. To stream
best-first lists in shopper order, use
`index.search_each_within(query, available, 50, emit)?`. Both share
the same candidate lookup across workers. For different stock per
shopper, change the slice on each session call. `&[]` means nothing
is available. A repeated, decreasing or out-of-range ID is an error.
`session.buffer_bytes()` reports retained capacity, excluding the
borrowed IDs and the shared index.

### Different signals for text and buyers

Imagine a shopper who buys coffee every month and started buying tea
last week. You can give tea more weight when matching descriptions
while keeping the full purchase counts for links between products.
Try all four combinations with the bundled 128 products:

```sh
cargo run --locked --release --no-default-features --example hybrid_query -- --shopper 0
```

`Count` uses the number of distinct purchase days in both searches.
`Both`, `Text` and `Buyers` say where to give recent days more weight.
Pass `--half-life-days 30` to halve the weight every 30 days.
[Compare the four queries](hybrid-age.md#change-one-search) on the same
shoppers, including buyers who contributed no links to the graph.

```rust,ignore
use tabrivet::matrix::{HybridIndex, HybridQuery};

{{#include ../examples/hybrid_query.rs:queries}}
```

The query borrows the matrices. An override **replaces** the input to
one search. It can have different nonzero items, but the rows and columns
must describe the same shoppers and products in the same order. An empty
override row gives that search no votes. `with_fusion` instead changes
how much a rank counts **after** retrieval.

```rust,ignore
let labels = log.labels_until(&past, 304)?;
let available: Option<&[u32]> = None; // or Some(&[0, 4, 8])
for (name, query) in queries {
{{#include ../examples/hybrid_query.rs:batch}}
    println!("{name}: {} new hits", report.at_k[0].new_hits);
}
```

Use `index.search_each_with(query, 50, emit)?` to stream, or
`session.search_with(query.row(i)?, 50)?` for a single request.
For live data, use sorted `(u32, f32)` slices directly:

```rust,ignore
let past: &[(u32, f32)] = &[(0, 6.), (2, 1.)];
let tea: &[(u32, f32)] = &[(2, 1.)];
let hits = session.search_with(HybridQuery::new(past).with_content(tea), 50)?;
```

Use unique IDs and finite, nonzero weights. Keep the complete history
for `exclude_seen()` and `report_discovery`, including purchases whose
decayed weight rounded to zero.

## From clicks to transitions

A purchase matrix counts what someone bought. A **transition matrix**
counts what followed what. Create a new pair only within a visitor’s
history, using training data. Here `0` means frontpage and `1` means sports.

```rust,ignore
use tabrivet::features::{History, Transitions};

let mut table = Transitions::new(2)?;
for visitor in [[0, 1, 1], [0, 1, 0]] {
    for pair in visitor.windows(2) {
        table.observe(pair[0], pair[1])?;
    }
}
assert_eq!(table.counts(0)?, [0, 2]);
assert_eq!(table.probabilities()?.row(0)?, [0.25, 0.75]);

// New visitor: supply only requests that have already happened.
let h = History::from_events(&[0, 0, 1, 0, 1])?;
assert_eq!((h.distinct, h.switches, h.streak, h.last_count), (2, 3, 1, 2));
```

Why 75% instead of 100%? Add one to both counts, then divide by their
sum: `[1, 3] / 4`. An unseen row starts uniform. The square table accepts
2–256 event types. `History` uses a 32-byte set to count different IDs,
independent of the number of events.

In the [MSNBC study](clicks.md), each visitor supplies just the fifth
and sixth requests to the training table. The classifier gets the first
five as categories, plus four numeric counts. [Run the notebook](notebooks.md)
to compare both on the same visitors.

## Use more than one click

Suppose two histories end in **sports**. One visitor just switched
from news; the other has been reading sports all morning. Should they
get the same suggestion?

`SuffixBuilder` counts what follows the last event, the last two,
and so on. A **suffix** is just the end of a path. Keep each training
target separate from its history. Here, `0` means news and `1` sports.

```rust,ignore
use tabrivet::features::SuffixBuilder;

let mut training = SuffixBuilder::new(2, 2, 4096)?; // states, depth, byte budget
training.observe(&[0, 1], 0)?;
training.observe(&[0, 1], 0)?;
training.observe(&[1, 1], 1)?;
let model = training.finish()?;
assert_eq!(model.counts(&[1])?, [2, 1]);
assert_eq!(model.counts(&[1, 1])?, [0, 1]);
let choices = model.top_k(&[1, 1], 2, 1)?; // strength 2, one suggestion
assert_eq!(choices[0].class, 1);
```

The full path occurred once. Predicting sports with 100% confidence
would be risky. Start with overall target counts plus one per class.
At each longer suffix, add **strength** observations distributed like
the shorter prediction, then divide by total count plus strength.
An unseen suffix keeps the previous probabilities. Here sports goes
from **40%** overall to **36%** after one sports visit, then to
**57.33%** after two. Choose strength using validation log loss ↓.

The builder accepts 2–256 event types and depths 0–16. The byte budget
covers the frozen tables. A rejected observation leaves all counts intact.
For a stream, reuse a `&mut [f64]` with `probabilities_into` and check
the returned `depth` and `support`. For batches, `probabilities_batch_into`
writes one row per history. `with_threads(4)` sets a private CPU pool.
`blend_batch` can update a network's predictions in place. Keep class IDs
and row order aligned.

For files, [fit the counts and mix them with a network](clicks.md#fit-and-reuse-history-counts).
[Follow one rare path](suffix.md#follow-five-clicks) to see what changes
when a shorter path contributes 100 votes instead of one.
