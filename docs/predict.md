# Prediction and evaluation

Use the inference bundle for applications. It includes float32 weights, model
shape, feature order and fitted normalization. The original training CSV and
optimizer are unnecessary for prediction.

```sh
tabrivet inspect runs/flowers/best.safetensors
tabrivet evaluate runs/flowers/best.safetensors examples/iris/test.csv
tabrivet predict runs/flowers/best.safetensors incoming.csv \
  --batch-size 256 --device cpu --output predictions.csv
```

An input CSV can omit the target for prediction. Names matter, column order
does not. The result contains one row per input row. The writer commits a
new output only after the entire file succeeds. Existing files are never
overwritten by `predict`.

Have **one file** trained with [`shared_members: 3`](ensemble.md#train-three-members-together)?
`predict` averages the three members. Add `--member 0` to inspect the
first one. Use a separate output file for each member. The selector
works with plain prediction only. `--top-k` ranks the combined probabilities.
Use [`--temperature`](classification.md#adjust-a-shared-classifier)
to adjust confidence after averaging. `--top-k` still ranks the original mean.
For one message in Rust, `scaled.predict(row)?` returns the answer by
value. [Compare its heap use with a one-row batch](shared-scratch.md#try-two-batch-sizes).
For a shopper and product, pass the original key to `predict_mixed`.
[Trace it to a single fitted column](shared-categories.md#find-column-38-in-rust).

Have several fits of one recipe? Use [`ensemble`](ensemble.md#use-your-own-models)
to average regression predictions or class probabilities. Repeat
`--model` for each fit. Add `-o` to export, or supply labels to evaluate.
With a classifier, `--top-k 3 -o guesses.csv` exports the [three most
likely classes per row](ensemble-review.md#shortlist-three-digits).
The command uses one CPU thread. In Rust, call
[`Ensemble::predict_mixed_batch`](ensemble-inputs.md#score-two-bank-contacts)
to share one conversion of numbers and category strings across all fits.
With labels, `ensemble --detailed` scores the mean probabilities.
Add `--group-by COLUMN` or call
[`Ensemble::grouped_classification_report`](ensemble-review.md#score-the-mean-in-rust)
to compare pooled and per-group scores in one pass.

For binary or multiclass predictions, you can also [combine the network
with a vote from labeled training rows](classification.md#ask-three-neighbors-for-a-second-opinion).
`classify-neighbors` writes the same columns and can compare the two
methods on a labeled CSV.

For ordered events, [predict the next click](clicks.md#fit-and-reuse-history-counts)
with `predict-history`. Use counts alone or add `--network` to
[blend two sets of probabilities](suffix.md#mix-two-predictions).

To retrieve matching documents from words alone, use
[`text search` or `text::SearchIndex`](story-search.md#try-three-queries).

For classification, use `text predict` with a model from `text train`.
The saved file includes the word or character dictionary and label order.
Run [`text inspect`](bundles.md#check-the-class-order) to see both counts
and the order of the probability columns.
With labels, [run `text evaluate`](classification.md#evaluate-labeled-text)
to score the same probabilities without writing a prediction file.

Full prediction CSVs use one **64 KiB** numeric output buffer per export,
shared across batches. This is separate from the input and model memory.
The [writer comparison](suffix.md#export-the-same-predictions) checks the
entire file, including class order, decimal digits and the final newline.

If you have the recipe and training CSV, [compare the incoming
features](analysis.md#check-classes-and-categories) with `describe --compare`
before scoring. It can flag a change in category shares even when the
batch contains no unseen levels.

The CLI uses one CPU thread by default. Pass `--threads N` (1–256) to
change this. Native Rust batches keep input order across worker threads.
To reproduce validation scores match the build, device, thread count and
batch size. Parallel float32 reductions can change the last digits.
For a runnable Rust example, [score two shells from dense inputs, sparse
inputs and cached vectors](row-projection.md#predict-two-ring-counts).

## Interpret the scores

**↓ Lower is better** · **↑ Higher is better** · [Metric definitions and examples](metrics.md)

- **Regression** reports RMSE ↓, MAE ↓ and R² ↑. MAE is the average
  absolute miss. RMSE gives large errors more weight. Both use the
  original units. Constant targets produce a null R².
- **Poisson regression** returns a positive expected count in `prediction`.
  The [count example](recipes.md#predict-a-count) reports mean deviance ↓,
  RMSE ↓ and MAE ↓. In Rust the result uses `Prediction::Regression`.
- **Binary classification** reports log loss ↓, accuracy ↑ and macro F1 ↑. The
  columns `probability_0` and `probability_1` follow the class IDs. The
  larger probability wins by default. Ties select class zero. To change
  the decision, [choose a threshold](decisions.md) and pass `--threshold`.
- **Multiclass classification** uses softmax and the same classification
  metrics. Equal maxima select the lowest ID. Macro F1 averages the F1 for
  all configured classes, assigning zero to classes with no observations
  and no predicted positives.
- **Quantile regression** reports [pinball loss ↓ and coverage](recipes.md#estimate-a-percentile).
  Compare coverage with the requested percentile.
- **Ranking** returns raw scores. [Order results per group](ranking.md) or
  evaluate NDCG@10 ↑ and MRR@10 ↑. Use `evaluate --detailed` for
  [MAP and five other measures](ranking.md#compare-shortlist-lengths).
  Use [`score-ranking` for external predictions](rank-map.md#keep-predictions-aligned).

Validation chooses the lowest RMSE, mean Poisson deviance, log loss or pinball loss, or the
highest NDCG@10 for ranking. Each metric accumulates
over records, including short final batches. Score only independent data
when comparing models for release.

If outcomes arrive later, [check which labels were visible](time-folds.md#which-labels-are-missing)
when you chose the checkpoint. Compare the positive rates before and
after all observed outcomes arrived.

For [weighted evaluation](weighted-evaluation.md), pass
`evaluate MODEL CSV --weight-column NAME` or call
`Predictor::evaluate_weighted`. The column sets each row’s contribution
to the summary metrics across all batches. For predictions from another
tool, use [`score-predictions`](weighted-evaluation.md#score-another-librarys-predictions)
or `PredictionCsv`. To [give each participant one vote](weighted-evaluation.md#give-each-group-one-vote),
use `--equal-groups subject` or `PredictionCsv::report_equal_groups`.
For a ranker use [`score-ranking`](rank-map.md).

For a [classifier report](classification.md), pass `evaluate --detailed`
or call `Predictor::classification_report`. The report adds per-class
errors, confidence bands, Brier score and binary ROC AUC and average precision.
It also measures [top-k accuracy](classification.md#shortlist-three-letters)
for every list length. Export a fixed shortlist with `predict --top-k 3`.
Add [`--group-by COLUMN`](groups.md#read-the-report) to `evaluate` or
`text evaluate` for the same scores by group. Use `--group-chart loss.svg`
to compare log loss and accuracy.
To [plot confidence against accuracy](classification.md#plot-reliability),
use `evaluate --reliability bands.svg` on a labeled CSV. This creates a
new file and includes the detailed JSON report.
To [adjust classifier probabilities](classification.md#adjust-the-probabilities)
on separate data, fit `temperature` and pass `--temperature file.json` to
`predict`, `evaluate` or `benchmark`.

Need to show uncertainty? Fit a cutoff with `calibrate`, then pass
`--calibration file.json` to `predict` for [intervals or class sets](calibration.md).
With the same option, `evaluate` measures coverage and average region size.
For [paired quantiles](calibration.md#vary-the-width-by-row), include
`--upper-model` on each call.

## Use the Rust API

Load a predictor once and reuse it. Supply features in the saved order. Use
`None` for a missing measurement. Inside another Cargo package, add
`anyhow = "1"` and `tabrivet = { path = "../tabrivet" }` to
`[dependencies]`, adapting the source path to your checkout.

For [prediction-only deployment](install.md#standalone-cpu-prediction),
add `default-features = false`. Both native builds can share a predictor
between threads. Set a private pool with `predictor.with_threads(4)?`.
To share that budget across models, use `other.with_shared_threads(&predictor)`.

```rust,ignore
use std::path::Path;
use tabrivet::{Predictor, device::Backend};

fn main() -> anyhow::Result<()> {
    let file = Path::new("runs/flowers/best.safetensors");
    let predictor = Predictor::load(file, Backend::Cpu)?;
    let rows = [
        [Some(5.1), Some(3.5), Some(1.4), Some(0.2)],
        [Some(6.6), None, Some(4.6), Some(1.3)],
    ];
    println!("{:?}", predictor.predict(&rows[0])?);
    println!("{:?}", predictor.predict_batch(&rows)?);
    Ok(())
}
```

For a new experiment use `fit` with the default `train` feature. Text and
numeric values follow their own feature lists:

```rust,ignore
use tabrivet::{Config, fit};

fn main() -> anyhow::Result<()> {
    let config = Config::load("../tabrivet/examples/mpg/regression.yaml".as_ref())?;
    let model = fit(&config, "runs/economy")?;
    let car = [Some(4.), Some(105.), None, Some(2200.), Some(15.), Some(80.)];
    println!("{:?}", model.predict_mixed(&car, &[Some("2")])?);
    Ok(())
}
```

`Config::new` and `Schema::new` also work without a config file. For
pauses and warm starts, use `train::train` and `train::resume`. See the
[end-to-end Rust example](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/playbook.rs).

`predict_batch` keeps the input order for numeric rows. For mixed tables,
use `Row` to borrow both slices. One batch call can use the private worker pool:

```rust,ignore
use tabrivet::{Backend, Predictor, Row};

fn main() -> anyhow::Result<()> {
    let model = Predictor::load("runs/books/best.safetensors".as_ref(), Backend::Cpu)?
        .with_threads(4)?;
    let candidates = [
        Row::new(&[], &[Some("Ada"), Some("science"), Some("print")]),
        Row::new(&[], &[Some("Ada"), Some("art"), None]),
    ];
    let vectors = model.embed_batch(&candidates)?;
    let predictions = model.predict_embeddings(&vectors)?;
    for (score, vector) in predictions.iter().zip(vectors.rows()) {
        println!("{score:?}: {} dimensions", vector.len());
    }
    Ok(())
}
```

For predictions alone call `model.predict_mixed_batch(&candidates)?`.
When you need both, `embed_batch` stores the learned vectors in one
row-major buffer and `predict_embeddings` applies only the output layer.
Pass `vectors.rows()` to [cosine search](embeddings.md#reuse-a-catalog-in-rust)
or call `into_flat()` to take ownership of the buffer. Break
large inputs into chunks, starting at 512 rows per call. The library
checks the batch size against the input width and model shape. A batch
must have 1–65,536 rows and fit both [memory estimates](scale.md).
Use `predict_csv` and `evaluate` to stream whole files.
Use `embed_csv` and `recommend_csv` to export vectors or top-k results.
For a single query in memory, [`model.rank_session(10)?`](ranking.md#serve-one-list-at-a-time)
returns a reusable CPU ranker. It keeps only the best ten rows and scores.
For categorical values, `session.rank(&candidates)?` reads the
[active weights directly](rank-inputs.md), so you can pass parsed rows.
For purchase logs, [`Snapshot::rerank_each`](candidates.md#send-only-retrieved-rows-to-ranknet)
streams each shopper’s top products and scores directly from memory.
Run `cargo doc --no-deps --open` for the local API reference.
The alpha exposes in-process inference. The HTTP service, load tests and
operational limits are a [later milestone](plan.md).

### Predict one document

Load the model from the [review example](classification.md#evaluate-labeled-text).
`predict_one` returns probabilities in `labels()` order. If no input
feature matches, the model still makes a prediction using its biases.

```rust,ignore
use tabrivet::text::Predictor;

fn main() -> anyhow::Result<()> {
    let model = Predictor::load("reviews.safetensors".as_ref())?;
    println!("Lookup table: {} bytes", model.vocabulary().lookup_bytes());
    let probabilities = model.predict_one("Delightful soup")?;
    for (label, p) in model.labels().iter().zip(probabilities) {
        println!("{label}: {:.2}%", p * 100.);
    }
    Ok(())
}
```

Keep the predictor alive to [reuse the word dictionary](features.md#reuse-a-word-dictionary).
Use [`model.content_sha256()`](bundles.md#load-once-in-rust) to check its
identity before the first call.
For a stream of individual messages, call `let mut session = model.session()?;`
once per caller. `session.predict_one(text)?` returns `&[f32]` and
`session.buffer_bytes()` reports the retained buffer capacity.
[Compare the two APIs on the same messages](messages.md).

For a classifier that also powers a search, use
`session.predict_with_embedding(text)?`. The returned
`text::PredictionWithEmbedding` holds borrowed `probabilities` and
`embedding` slices. [Search earlier reviews](text-pair.md#search-past-reviews)
before reusing the session. Use `session.embed_one(text)?` to build
the catalog without computing probabilities.

For a whole file, use `text::Predictor::export_csv` or
`text::Predictor::evaluate_csv`. To score predictions you already have,
pass each labeled row to
[`ClassificationScores::push_probabilities`](classification.md#score-another-classifier).

## Export and reuse network inputs

```sh
cargo tabrivet train examples/mpg/regression.yaml --run runs/fuel-inputs
cargo tabrivet transform runs/fuel-inputs/best.safetensors examples/mpg/validation.csv \
  -o runs/fuel-inputs/features.csv --batch-size 128
```

`transform` and `Predictor::transform_csv` stream the fitted float32 inputs
before the first network layer. The new CSV preserves row order, omits labels
and appears only after the full export succeeds. Existing files are never
overwritten. The JSON summary reports rows, dimensions per row, output path,
model content SHA-256, elapsed seconds and peak process RAM.

Columns follow model order: standardized `value_NAME` columns or
[fitted ramps](config.md#give-a-number-several-slopes) `ramp_0_NAME`,
`ramp_1_NAME`, … (all zero if missing), then one `missing_NAME` flag per
number, then one `category_ID_NAME` block per categorical feature.
ID 0 means missing, 1 pools rare training levels,
and IDs from 2 identify retained levels. An unseen level leaves its block
all zero. Auto MPG produces **17 columns**: 6 values, 6 flags and 5
channels for `origin`. The 58 × 17 matrix takes **3,944 bytes** as
float32 values in memory, excluding allocation overhead.

For a [hashed column](config.md#bound-a-large-category), pass raw strings
to `predict_mixed` and `Row::new`. `Vocabulary::bucket` gives the bucket
before pooling. `Vocabulary::id` gives the fitted channel within that
column. Frequent buckets get IDs from 2 in ascending bucket order. A
bucket absent from training leaves its block all zero. `levels()` is
empty for this column; `observed_levels()` counts occupied buckets and
`width()` counts output channels, including the two reserved slots.

In either Rust build, reuse a batch without preprocessing it again:

```rust,ignore
let inputs = model.transform_batch(&candidates)?;
let predictions = model.predict_transformed(&inputs)?;
```

`inputs` is a `tabrivet::matrix::DenseMatrix`; `as_flat()` borrows its
row-major buffer. **Matching width alone is insufficient.** The caller must
ensure identical fitted preprocessing, including feature order, scales,
ramp edges and category IDs. When caching inputs, save `model_content_sha256` alongside them
and compare it with `model.content_sha256()` before reuse.

For a classifier, use `model.top_classes_transformed(&inputs, 2)?`
to return just two guesses per row. Each probability still covers the
full set of classes. This works with one network, a shared ensemble or
an `Ensemble` of independent fits.
Choose the [shortlist method for your input](classification.md#choose-a-shortlist-by-input):
`transform_batch` gives inputs to the **first** layer, whereas
`embed_batch` gives inputs to the **last** layer.

Try step 5 of `cargo notebooks regression` to see the missing horsepower
flag. The [regression loss study](robust.md#time-and-peak-ram) uses
these same inputs for neural networks and boosted trees.

## Score sparse inputs on CPU

If each row activates only a few of the model’s channels, store just
their positions and values. `transform_sparse` applies the saved
preprocessing directly to each raw row. The first network layer reads
those pairs in order, without building a dense input matrix.

```rust,ignore
use tabrivet::Row;

let books = [
    Row::new(&[], &[Some("Ada"), Some("science"), Some("print")]),
    Row::new(&[], &[Some("Ada"), Some("science"), None]),
];
let x = model.transform_sparse(&books, 1024)?;
println!("{:?}", x.summary());
let vectors = model.embed_sparse(&x)?;
let scores = model.predict_embeddings(&vectors)?;
```

Use a [Bookshelf ranker](ranking.md#recommend-books) for this example.
For a short list instead of all scores, [start a ranking session](ranking.md#serve-one-list-at-a-time)
and call `session.rank_sparse(&x)?`.
For scores alone use `model.predict_sparse(&x)?`. For the top three
classes use `model.top_classes_sparse(&x, 3)?`. Both calls also work
on a [temperature-scaled classifier](classification.md#adjust-the-probabilities)
or an [independent ensemble](ensemble-review.md#inspect-an-image-in-rust).
If you already have the hidden vectors of a single network, use
`model.top_classes_embeddings(&vectors, 3)?` to run just the last layer.
For repeated classifications, [visit each CSR row](class-session.md#choose-a-session-input)
with `session.for_each_sparse(&x, visit)?` and reuse the same buffers.

**A missing value and a zero are different.** Omitted CSR entries are
zeros *after* preprocessing. A missing number sets its flag. A scalar
at its mean or a ramp at its minimum contributes no entry. Larger
values can activate several ramps, making CSR less economical. An unseen
category contributes no entry, but a missing category activates ID 0.
Supply a custom `CsrMatrix` only if it follows the fitted layout exactly.

`max_bytes` covers the logical CSR output. On a 64-bit machine allow
eight bytes per stored entry and eight per row offset, including the
initial offset. Use 1–65,536 rows per batch. The 64 MiB input limit
applies to the actual pairs and offsets; [activations have a separate
limit](scale.md#what-uses-memory). Small dense rows can take less space.
Compare `x.summary().sparse_bytes` with `x.summary().dense_bytes`.
Try the [batch comparison](sparse-inputs.md#choose-a-batch) to see
when smaller inputs reduce peak RAM.

Use `with_threads` for parallel native scoring. With `--features torch`,
load on CPU for these sparse calls. They use the Rust kernel, packing
larger models on each call. Dense LibTorch calls can round differently.

## Score learned vectors

`predict_embeddings` accepts the **original** dense float32 output of
`embed_batch`, `embed_transformed` or `embed_sparse`. Skip preprocessing
and all hidden layers. The result keeps row order, restores regression
units, converts Poisson outputs to rates and leaves ranking scores raw.
For a classifier, `top_classes_embeddings` ranks the logits and returns
probabilities computed over all classes. Both methods also work on
`TemperatureScaled`.

Keep the row IDs and `model.content_sha256()` with cached vectors.
The library checks the width, but two unrelated models can have the same
width. **Do not normalize these vectors before scoring.** Cosine uses
the direction; the output layer uses the length too. [Try both on
one visitor](embedding-reuse.md#keep-the-original-vector).

Each batch must have 1–65,536 rows. Its float32 vectors and logits
together must fit in 64 MiB. The native CPU build respects `with_threads`.
With LibTorch, vectors travel from host memory to the loaded model’s
device; include that transfer when timing an accelerator.

## In-process latency

Use `benchmark` with a real CSV. This Rust command works with every
task and accepts unlabeled candidates. It does not write predictions.

```sh
tabrivet benchmark runs/flowers/best.safetensors examples/iris/validation.csv \
  --batch-size 8 --passes 100
```

**Latency ↓**: 95% of batches took at most `timings.p95_us` microseconds.
Each timed call scores encoded rows and decodes the predictions. The last
short batch counts as one call. **Throughput ↑**: `rows_per_second` includes reading and
encoding the CSV on each pass. Model load and one warm-up call are timed
separately. Use 1–1,000 passes. Every timed batch counts, even in a
run with millions of calls.
For large tables, try `--batch-size 1024 --threads 4` and compare with one
thread. Use the same data and batch size in both runs.

**Which fit ran?** Compare the top-level `content_sha256` with
`tabrivet inspect` for the model. The benchmark reuses the identity
verified at load time, including preprocessing. Renaming the file keeps
that identity. Use a whole-file checksum separately if you need to verify
the exact bytes of a transfer.

For `benchmark --temperature file.json`, `load_us` includes loading and
checking the JSON. `temperature_bytes` gives its size separately. Each
timed call includes decoding the adjusted probabilities. Keep the
temperature value alongside the model hash when comparing results.

**Peak RAM ↓**: `timings.peak_rss_mib` includes the loaded model, CSV
buffers and timing samples. `timings.peak_rss_bytes` is the exact counter;
`model_bytes` is just the file size. Use a fresh command for each batch
size. In Rust, `Predictor::benchmark` returns the same process-wide
measurement in `Benchmark::memory`.

### How exact percentiles fit in memory

If 100 calls are sorted from fastest to slowest, p95 is the 95th call.
For 101 calls, round up to the 96th. TabRivet finds that value without
sorting the whole run or sampling a subset of calls.

- **Up to 2,048 calls:** keep each duration as an integer number of nanoseconds.
- **Longer runs:** center a 64 KiB table on the median of those first
  calls. Each of its 8,192 counters represents one exact nanosecond.
  The first calls also count. A million calls taking 458 ns can share
  one counter.
- **Outside the table:** keep both faster and slower durations, up to
  1,048,576 entries (8 MiB). Beyond that, a temporary file holds these
  durations at eight bytes each. It closes when the benchmark finishes.

`timings.timing_spill_bytes` is zero when the benchmark stayed in memory.
CSV throughput includes collecting timings and any temporary writes.
Percentile selection happens afterwards. The latency timer covers scoring
and decoding only. [Compare measured peaks on the same model](latency.md#timing-millions-of-calls).

The [interactive CPU comparison](latency.md) measures Rust and XGBoost
with prepared rows. Its per-request timing also includes each model’s
input transformations, so the two experiments answer different questions.

The default CPU and inference-only builds use Rust for all batch sizes.
The optional `torch` build uses the same Rust kernel on compact CPU
models for single rows and LibTorch for larger batches.
See [how inference selects a kernel](architecture.md#two-inference-builds).
Expect small differences in float32 reductions between devices, kernels
and batch sizes. Test the exact model and input distribution you deploy.

For a quick check of your own model after the [Iris walkthrough](quickstart.md),
the synthetic example is still available.

```sh
cargo run --release --locked --example latency -- \
  runs/flowers/best.safetensors --iterations 20000
```

This diagnostic generates rows from the model's fitted statistics. Use
the paired benchmark for comparisons with XGBoost. A network service
would need separate end-to-end measurements that include queueing,
serialization, concurrency and transport.

## Loading safely

Choose the [loader for your model](bundles.md#which-files-work). A
tabular checkpoint and a sparse classifier use different formats.
Use files from trusted sources. TabRivet limits artifact and header sizes,
validates expected names, shapes, types and finite values and checks a
SHA-256 digest before constructing tensors. A digest detects accidental
corruption. Anyone who replaces a model can also recalculate its digest.
Distribute artifacts with a trusted release signature or independently
verified hash. Keep arbitrary uploads outside the inference process.
