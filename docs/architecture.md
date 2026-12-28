# Architecture and design decisions

The `tabrivet` crate contains the public library and a thin CLI. A separate
Rust workspace member, `xtask`, handles repository tools. This keeps the
download, archive and documentation dependencies out of deployed binaries.

```text
CLI or Rust caller
  │
   ├─ config ── data ── bounded mixed batches or whole queries
  │               │                │
  │          fitted profile        ▼
  │               │        residual MLP + AdamW
  │               │                │
  │               └── artifact ────┤
  │                       │        └── training checkpoints
  │                       ▼
  └─ predict ──── best model ── metrics or ordered CSV
```

| Source | Responsibility |
| --- | --- |
| `main.rs`, `wizard.rs` | Clap arguments, interactive config creation, signal handler, JSON output |
| `report_cli.rs` | Shared chart options, output checks and binary review defaults for tabular, ensemble and text classifiers |
| `ensemble_cli.rs` | Choose a summary, diagnostic report or export and serialize the typed result with its model identities and timings |
| `config.rs`, `device.rs` | Validate settings, reject unknown keys, select and probe devices |
| `data/csv.rs`, `data/epoch.rs` | [Borrow validated CSV fields](#read-a-csv-row), verify training inputs and reconstruct shuffled batches |
| `data/parquet.rs`, `data/parquet/` | [Project named columns](#read-a-parquet-shard), validate split identities and restore a row within a group |
| `data/folds/time/labels.rs` | [Audit label availability](time-folds.md#which-labels-are-missing) in one CSV pass, even when outcomes arrive out of order |
| `data/categories.rs`, `data/categories/hash.rs` | Fit exact levels or [bounded hash buckets](config.md#bound-a-large-category), then share slot lookup across dense, packed and CSR inputs |
| `data/ranking_pairs.rs` | Count training comparisons and preview one shuffled query, including differences after preprocessing |
| `data/describe.rs`, `data/describe/heatmap.rs` | Compare inputs without reading comparison labels, accumulate pairwise correlations and render SVG |
| `matrix.rs`, `features.rs` | Dense and CSR matrices, sparse projections, co-occurrence and TF-IDF |
| `features/vocabulary.rs`, `text/rows.rs` | Count training documents per word or character triple, then encode CSV batches against frozen columns |
| `matrix/classifier.rs`, `matrix/classifier/` | Sparse logistic and ReLU training, inference, exact feature deletion and SafeTensors storage |
| `text.rs`, `text/train.rs`, `text_cli.rs` | Connect the sparse encoder, classifier, CSV exports and reports to Rust and the CLI |
| `text/session.rs`, `matrix/classifier/scoring.rs` | Reuse a binary feature row and the classifier’s working memory for individual messages |
| `text/search.rs`, `text/search/build.rs` | Count words in one catalog pass, then create [BM25 or TF-IDF posting lists](story-search.md#how-the-scores-work) |
| `text/search/file.rs`, `text/search/file/payload.rs` | Validate the [saved index](story-search.md#save-the-index-for-later) layout, then stream the weights and vocabulary directly into the final buffers |
| `matrix/sparse_product/search.rs` | Borrow a feature × item index, validate a query and reuse one caller’s scratch across searches |
| `matrix/sparse_product/candidates.rs` | Share a compact ID table across search sources and batch workers. Fall back to binary searches for scattered IDs. |
| `matrix/sparse_product/search/within.rs`, `text/search/candidates.rs` | [Score only available IDs](story-search.md#search-only-available-titles). Read one bounded, fingerprinted list for a CSV batch. |
| `matrix/sparse_product.rs` | Sparse products, row normalization and positive top-k selection with a CSR output budget |
| `matrix/sparse_product/product.rs` | [Project one borrowed row](live-profiles.md#build-the-query-in-rust) in product order, compact the sums in place and optionally normalize them in feature order |
| `matrix/sparse_product/fusion.rs` | Combine aligned lists with weighted reciprocal rank fusion before truncating |
| `matrix/sparse_product/hybrid.rs` | Reuse the item graph and text index, compute scores per shopper and emit parallel results in query order |
| `matrix/sparse_product/hybrid/within.rs` | [Restrict each source](features.md#recommend-only-available-products) before selection and rank voting. Measure [per-caller capacity](hybrid-stock.md#time-and-memory-per-caller) separately from the shared index. |
| `matrix/sparse_product/source.rs` | Reuse compact offsets or direct scores for single-source and hybrid search, then select [exact top-k across blocks of 16 products](shelves.md#why-can-we-skip-a-shelf) |
| `matrix/presence.rs` | Find nearest columns by shared rows, with minimum support and no diagonal matches |
| `features/history.rs`, `features/transitions.rs` | Project a prefix into behavior counts and learn next-event probabilities from training pairs |
| `baskets.rs` | Freeze purchase history, separate future labels and [move IDs and counts](retail.md#move-the-cutoff) into a serving workflow. Export all products or a CSR shortlist with the same features. |
| `baskets/purchases.rs`, `baskets/selected.rs` | Index purchases by shopper, day and product. [Look up requested rows](retail.md#look-up-one-shopper) in order, counting each purchase day once. |
| `baskets/affinity.rs` | Apply [a half-life or your own age rule](features.md#give-recent-purchases-more-weight) to distinct purchase days while retaining the original seen mask |
| `baskets/peers.rs` | Index buyers lazily, order matching shoppers by exact squared cosine and compute [weighted votes](shoppers.md) for multiple neighborhood sizes |
| `baskets/rerank.rs` | Generate dense or sparse catalog features, score batches and stream ordered products by shopper |
| `model.rs`, `model/native.rs` | Define shapes, initialize weights, differentiate the residual network and apply AdamW in Rust |
| `model/native/shared.rs`, `model/row/shared.rs`, `predict/shared.rs` | [Train several members together](ensemble.md#what-is-shared), project dense or sparse rows with their input factors, and combine decoded predictions |
| `model/torch.rs` | Optional backend using LibTorch operators and autograd |
| `model/row.rs` | Pack CPU weights by input column. Dense and CSR loops use fixed sums for [16](rank-projection.md) and [32 outputs](row-projection.md#how-the-loop-works), and a slice for other widths |
| `train.rs` | Control one writer, manage steps, select a model and log each run |
| `memory.rs` | Read peak resident RAM for the process from the operating system |
| `config/stopping.rs`, `stopping/` | Apply one stopping rule in training and [replay a grid on a saved log](stopping.md#replay-a-saved-run) |
| `tuning.rs`, `tuning/plan.rs` | [Plan or sample settings](tuning.md#put-a-budget-on-a-search), check split identities and rank paired validation runs |
| `cross_validation.rs`, `cross_validation/time.rs` | [Keep whole groups together](tuning.md#fit-all-folds-in-rust) or [move the selection and test windows forward](time-folds.md#fit-and-score-all-five-weeks) |
| `cross_validation/evaluation.rs`, `metrics/folds.rs` | Verify each selected model against the trainer’s digest and use the same predictions for fold, pooled and weighted scores and optional CSV export |
| `artifact.rs`, `storage.rs` | Validate, digest, rotate and atomically replace local artifacts |
| `metrics.rs`, `metrics/`, `predict.rs` | Share scoring, classifier reports, feature masking and permutation importance between the CLI and Rust callers |
| `metrics/weighted.rs`, `metrics/weighted/`, `data/aligned.rs` | Accumulate [weighted scores](weighted-evaluation.md) across batches. Share strict CSV scans, optional ID checks and file digests with ranking |
| `data/groups.rs`, `metrics/report/grouped.rs`, `metrics/curves.rs` | Intern exact IDs, accumulate [overall and group reports](groups.md) and merge binary scores with a single shared sort buffer |
| `predict/transform.rs` | Export fitted features and score dense or compressed sparse inputs |
| `predict/rank.rs`, `model/row.rs` | Reuse one numeric row and a bounded heap. [Project active categories](rank-inputs.md) in schema order before the first activation |
| `predict/calibration.rs` | Bind a split-conformal threshold to one model or a quantile pair and check coverage |
| `predict/benchmark.rs`, `order.rs`, `data/quartiles.rs` | Count common call durations and share bounded storage for exact latency percentiles, calibration scores and training quartiles |
| `predict/threshold.rs` | Choose a binary cutoff by total error cost and apply it to fresh rows |
| `ranking.rs`, `ranking/report.rs` | Sample ordered pairs and score several list lengths with one reusable heap and a 32-grade histogram. [Visit each buyer’s scores](ranking.md#count-retrieval-misses) before averaging |
| `ranking/shortlists.rs` | Feed [ranked IDs or sparse scores](sparse-reports.md#choose-a-rust-report) to one evaluator. Request a prefix per row, using only its length when ranking an unlabeled query without exposure. Validate external lists through the last ID. |
| `matrix/sparse_product/prefix.rs` | Share bounded selection between direct reports, [`rank_each`](sparse-reports.md#see-the-suggestions-and-their-scores) and `top_k`. Start at negative infinity for stored scores or zero for positive-only products. Break ties by smaller column ID. |
| `ranking/search.rs`, `ranking/batch.rs`, `ranking/quantized.rs` | Scan contiguous spans or [eligible catalog IDs](embeddings.md#search-only-eligible-products) with the same float32 or int8 arithmetic for single queries and bounded tiles. [Check the rankings](dense-filter.md#replay-offline) against a full sort. |
| `ranking/sparse_cosine.rs`, `ranking/sparse_cosine/batch.rs` | [Keep item vectors in CSR](embeddings.md#keep-sparse-product-vectors-sparse), expand one query per caller and reuse a fixed-size top-k heap and output list. Check a shared candidate list once and stream results in query order. |
| `ranking/sparse_cosine/inverted.rs` | [Borrow the posting lists](inverted-cosine.md#borrow-the-lists-in-rust), sum in column order and use the same session API for either layout. Shares the transpose with `CsrMatrix`. |
| `ranking/sparse_cosine/inverted/tiles.rs` | [Reuse a bounded set of product sums](inverted-cosine.md#reuse-32-product-sums). Search and work diagnostics share the same tile boundaries and posting slices. |
| `ranking/scores.rs` | [Score an external ranker](rank-map.md#rust-sdk) from sorted groups or aligned CSVs. Stream finite `f64` scores into the same reducer used by the model |
| `ranking/swap.rs` | Compute [pair weights from the first ten positions](ranking.md#weight-the-first-ten-results) for the Rust SDK and both training backends |
| `ranking/exposure.rs` | Measure catalog coverage across all lists alongside relevance on positive queries |

## Read a CSV row

`Decoder::read` returns a `Fields` view into two reusable buffers: the
decoded record and the end of each field. The borrow ends before the
decoder reads again. A new consumer can use `field` inside `data/csv.rs`
for trimmed tabular values or `raw_field` for exact text. Only keep
owned values across rows. Grouped reports intern each distinct key once.

Why check the boundaries too? Removing a comma between the bytes `C2`
and `A1` would make a valid `¡` even though neither field is valid UTF-8.
For non-ASCII rows, the decoder checks every field end, including unused
columns. The strict readers check quoting as they consume input.
`CsvFolds` writes the decoded header in its original order, preserving
spaces even though column lookup trims names.

`CsvFolds::from_recipe` and `CsvTimeFolds::from_recipe` share a
[single-source reader](time-folds.md#preview-five-weeks). It resolves
`data.train` beside the YAML or TOML file. Each split supplies its own
validation path. `Config::load` still checks two distinct files for
ordinary training and grouped cross-validation.

[`CsvTimeFolds`](time-folds.md#plan-in-rust) shares the grouped writer.
It checks time order in one pass. With forecast origins it makes a second
pass to compare boundary keys. Sorted row events retain at most one
pending label per fold, even when the gap exceeds a test window. A
one-row selection window checks its origin before saving its label.
Writing a fold streams the file again. Every pass checks the same SHA-256
before the staged directory becomes visible.

`backtest` makes the third pass once for all windows. It writes a
temporary CSV from the first training row onwards, retaining only byte
offsets at split boundaries. A quoted newline stays inside its record.
The source digest must match before the first fit. One 128 KiB buffer
copies overlapping ranges into each fold’s files while computing their
digests. Test windows already arrive in source order, so the export
needs no sorting or second prediction pass.

When the next ranking query belongs in the following shuffle block,
`Rows` defers its first record. `Decoder::replay` borrows and validates
that record again without reading or hashing more bytes. The saved cursor
still points to its start. [Compare scans and detailed reports](analysis.md#compare-the-same-csv-twice).

## Read a Parquet shard

Enable `parquet` for [ordered manifests](scale.md#read-selected-parquet-columns).
`Projection` opens one shard at a time and resolves the names against its
footer. Each selected column reader receives a slice containing only its
chunk. It reads definition levels for optional values, then formats the
present values into a reusable batch. The same `Rows` code as CSV handles
trimming, missing markers, categories, labels and weights.

During inspection, SHA-256 covers the projection order and a sequence of
fixed-size shard digests. A shared set of digests catches duplicate shards
within a split and across splits, even through copies. Resume repeats the
hash check before training. Keep the files immutable throughout both scans.

`Cursor.offset` packs a one-based shard number in the high 16 bits, a
zero-based group in the next 16 and a zero-based row in the low 32. Zero
still marks a fresh epoch. One past the last row is a valid boundary.
The reader checks the position against the number of preceding records in
the footers, then skips the prefix of each selected column in that group.
`Epoch` reconstructs the block and skips the saved prefix of its permutation.
CSV retains byte offsets. Neither format saves read-ahead as progress.

## Connect a classifier

Start at the narrowest interface you need:

- **Several fits of one recipe?** [`Ensemble`](ensemble.md#use-your-own-models)
  encodes [raw rows](ensemble-inputs.md#when-does-sharing-help) and CSV
  inputs once per batch. Each network computes its own hidden values.
  Batch prediction adds into the first member’s output. For classifier
  CSV calls, `predict/ensemble/classification.rs` lends each row of
  [mean probabilities](ensemble-review.md#score-the-mean-in-rust) to
  the writer, summary or detailed scorer. Choose
  `load` for repeat calls or `stream` to keep one model’s weights at a time.
- **Already have scores?** Feed logits or probabilities into
  [`ClassificationScores`](classification.md#score-another-classifier).
  This reuses the confusion matrix, calibration bins, exact binary ranking
  and review budgets without requiring a training recipe.
  Use [`GroupedClassificationScores`](groups.md#bring-your-own-predictions)
  when each row also has a group ID. In a binary report, keep the
  class-1 probability directly: `1 - p0` can round to zero. For either
  ensemble, use `push_probabilities_f64` to preserve the mean. `metrics/report/values.rs`
  handles the three input types. `metrics/curves/runs.rs` handles both
  key widths with one bounded external sort. All groups
  share the [same sorted runs](groups.md#when-does-a-report-need-disk).
  Merge by score, then group, and finish the entire tie before updating
  the overall ranking.
- **Already have sparse features?** Supply your own sorted columns to
  [`CsrBuilder`](features.md#read-one-row-at-a-time). Fit
  `matrix::classifier::Config` and use `Classifier::stream` to consume
  each output in order. Copy a row only if you need it after the callback.
- **Starting with sentences?** `text::Config` owns vocabulary fitting
  and checkpoint selection. `text::Predictor` reloads the vocabulary,
  class order and weights together. `evaluate_csv` and `export_csv` use
  one batch reader, so both count unmatched texts in the same way.
  [For one document at a time](messages.md), start a session per worker.
  The encoder sorts and deduplicates matching column IDs before scoring.
  The session pairs each ID with `1.0` as it feeds the same forward pass
  as the CSR reader. This preserves the order of floating-point additions
  without building an intermediate matrix.

Run `cargo doc --no-deps --lib --open` for signatures and Rust examples.
The `train` feature is optional when loading and evaluating saved models.

## CPU training in Rust

The default `train` feature uses `ndarray` with Rust matrix multiplication.
The input reader reuses a [packed shuffle block](scale.md#size-a-shuffle-block)
and a dense minibatch across epochs. It stores raw float32 values and
one 16-bit column position per categorical input. Normalization, missing
flags and one-hot expansion happen when the next batch is gathered.
Each worker reuses a buffer of layer activations, derivatives and gradients.
The backward pass adds the incoming derivative along each residual connection.
`tabrivet doctor` checks every parameter of a tiny model against finite
differences computed with the separate prediction kernel.

An isolated Rayon pool divides ordinary batches across at most `threads`
workers. Each shard uses the full batch denominator, including the sum
of [row weights multiplied by true-label weights](row-weights.md#what-happens-inside-a-batch)
when enabled. A zero-weight shard can share a batch with an active shard.
Only a completely inactive batch skips the optimizer. Gradients merge in
shard order, then one optimizer step updates the weights. Ranking keeps
one complete query per update. The two trainers share initialization,
shuffling, recovery, fitted profiles, metrics and artifact layout.

For quantile regression with a weight column, both trainers use zero
slope when the prediction equals the target exactly. This also applies
when every weight is 1. Without a weight column, LibTorch keeps its
original convention of averaging the two slopes at a tie. For quantiles
other than 0.5 that can change an update even with equal weights.

For [RankNet](rank-pairs.md), a stable counting sort stores one `u16`
row index per candidate. A grade with `w` rows and `p` lower-rated rows
contributes `w × p` pairs. At most 4,096 are visited per query. Below
or at that limit a cursor visits each lower row in order. Above it,
sampling uses a seeded set of offsets, mapped back to candidate rows
by grade. Both paths keep the original CSV order within each grade.

With uniform weights, native CPU training computes the pairwise derivative on every update.
It keeps the pre-update scores until the checkpoint decision. If the log
needs `last_batch_loss`, it replays the same pairs to compute the mean
logistic loss, including on a mid-epoch pause. The optional Torch trainer
computes the scalar loss directly for automatic differentiation.

With `rank_weighting: ndcg_at_10`, both trainers use the same Rust
calculation. A ten-entry heap finds the top positions. One byte per row
records rank 1–10 or zero for the tail. The kernel accumulates one `f64`
derivative per row and the scalar loss together, skipping the exponential
for zero-weight pairs. It divides once per query and returns `f32` slopes.
LibTorch copies detached scores to the host and sends the slopes back to
the training device. On an accelerator this adds a synchronization per
query. The network itself and prediction format are the same in both modes.

The optional `torch` feature selects [tch](https://github.com/LaurentMazare/tch-rs)
and LibTorch for CPU or accelerator training. LibTorch thread settings are
process-wide. Applications should set an explicit
thread budget and avoid changing it from concurrent training jobs. Keep
different jobs in separate processes when they need different settings.

## Two inference builds

Both builds verify the complete SafeTensors file before constructing a
predictor. A checkpoint has extra optimizer and recovery state. Inference
reads the current model weights and skips creating tensors for the other
groups. Use `best.safetensors` for the validation-selected model.

For [sparse classifier files](bundles.md), `matrix/classifier/storage.rs`
checks the header and exact tensor length before allocating weights.
`Classifier::load` decodes little-endian float32s into the final vector.
`Classifier::inspect` validates the same stream and retains the mappings
only. The text API then checks the vocabulary rules. Both paths use at
most 64 KiB of parameter scratch. Saving reuses that buffer to hash and
then write the immutable weights. The [RAM comparison](bundles.md#measure-save-and-load)
includes the header, decoded strings and process overhead.

With the optional `torch` feature, compact models on CPU also cache a
transposed copy for single-row Rust calls. The cache is limited to 65,536
float32 parameters (256 KiB), 256 encoded inputs, 128 hidden units and 128
outputs. A nonqualifying model uses LibTorch. Ordinary multi-row batches,
CSV jobs, training and accelerator calls continue through LibTorch.
For [calibration](calibration.md) and [binary decisions](decisions.md),
all CPU builds use the same Rust row kernel to keep cutoff ties stable
across batch sizes. Larger LibTorch CPU models pack the weights on demand
for the lifetime of the scoring pass or borrowed view.

The default Rust build and [inference-only build](install.md#standalone-cpu-prediction)
use the packed Rust network for every model within the normal
schema and parameter limits. It reuses two hidden buffers across a batch.
For layers with 16 or 32 outputs, the inner loop uses a fixed array of
running sums. On macOS with Apple silicon, the same optimization applies
to [64 outputs](bench-atlas.md#can-the-same-network-answer-faster).
Each sum still visits input columns in order.
Tests compare both kernels with an independent fixed model and a range of
depths, widths, missing values and output shapes. Different float32 reduction
orders can affect the last digits or a class decision near a tie.

For [sparse prediction](predict.md#score-sparse-inputs-on-cpu), the packed
first layer starts with the bias and visits each stored column in order.
Each column selects one contiguous vector of weights. An empty row starts
from the bias alone. The remaining layers, probability decoding and
shortlists use the same operations as dense Rust inference. LibTorch CPU
models outside the compact cache are packed per sparse call.

## Model and optimizer

Each numeric input has one standardized value and one missingness indicator.
Each text column uses a bounded training vocabulary and a one-hot
representation, dense during training. Its input weights act as learned vectors. The
network uses a linear projection and SiLU, followed by zero or more residual
blocks and one output layer. Each block adds a learned linear transformation
with SiLU activation to its input. Regression minimizes mean squared error
or [Huber loss](config.md#limit-the-influence-of-large-errors) on
[scaled labels](config.md#choose-a-target-scale).
For residual `e = prediction − target`, Huber uses `e² / 2` when
`|e| ≤ δ` and `δ × (|e| − δ / 2)` otherwise. Its derivative is `e` clipped
to `[−δ, δ]`. Each shard divides by the full batch size. For a cutoff
in original units, `δ = huber_cutoff / divisor`. The center cancels
when subtracting the two scaled values. The checkpoint preserves the
requested units and fitted divisor. Resume and warm starts use that
same divisor, including when the next table has a different spread.

Binary classification uses a stable loss on logits.
Multiclass training uses cross-entropy, quantiles use pinball loss and
ranking uses pairwise logistic loss. A local seeded generator initializes
weights on CPU before transferring tensors to the chosen backend.

For robust scaling, the quartile at probability `p` interpolates linearly
at zero-based position `(n − 1) × p` (type 7). TabRivet computes the two
ranks and the fractional weight with integers, then interpolates float32
labels in float64. Both signs of zero have the same key. Up to 1,048,576
keys (4 MiB), it partitions only the suffix beyond each selected rank.
Above that limit it counts upper 16-bit prefixes while writing all keys
to a temporary file (4 bytes per label). One sequential read counts the
low bits for up to six relevant prefixes. `check` reports temporary file
size separately as `target_quartiles.spill_bytes`. The file closes before
validation. Compare [measured RAM and disk usage](scale.md#fit-a-target-scale).

For [Poisson regression](recipes.md#predict-a-count), the output is a log
rate. The output bias starts at the logarithm of the training mean, floored
at `1e-6` for very sparse counts. Both backends bound the log rate to
`[-30, 30]` before exponentiation. Training minimizes `exp(z) − y × z`
for bounded log rate `z`. This drops the constant `log(y!)`, so the
reported training loss can be negative. Validation uses mean deviance.

The [optimizer bindings](https://docs.rs/tch/0.27.0/tch/nn/struct.Optimizer.html)
lack public serialization of their moments. TabRivet keeps two named tensors
per parameter and a global update count. A reference test compares weights
and both moments against PyTorch AdamW. Optional global gradient clipping
follows worker reduction and precedes the moment updates.

`model/regularization.rs` gives each update its own ChaCha8 stream. Each
hidden layer and row starts at a fixed offset, independent of the shard
boundary. Inverted dropout follows the input SiLU and each residual
branch's SiLU, leaving the skip connection intact. The Rust trainer folds
the mask into the stored derivative. The optional Torch trainer copies the
same Rust-generated factors to the device. The [schedule](config.md#regularization-and-optimization)
and masks depend on saved settings and the update count. Recovery tests
compare both the selected weights and the complete training state.

## Extension points

**Another data source.** For [Arrow record batches](https://arrow.apache.org/rust/parquet/arrow/arrow_reader/index.html),
project the requested columns before decoding. Define a stable shard
order, row group and row offset. Budget decoded bytes and queue depth. For
categories, reserve distinct missing, rare and unseen IDs and cap vocabulary
growth. For a network-backed store, pin immutable versions of every shard.

**Another task.** Add a shape contract, target validation, loss, prediction
decoding, selection metric and a hand-calculated fixture. The [ranking
recipe](ranking.md) shows how to define ties, gain, discount and skipped
groups. Its query column is explicit, as in the
[LightGBM ranker](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.LGBMRanker.html).

**Another estimator interface.** Require `fit`, `predict`, `get_params`,
`set_params`, clone behavior and training-only fitted attributes. A classifier
also needs `classes_` and `predict_proba`. Test pipelines, cross-validation,
search and [scikit-learn's estimator checks](https://scikit-learn.org/stable/modules/generated/sklearn.utils.estimator_checks.check_estimator.html).
Custom objectives should be compiled or explicitly registered by the caller.
Keep executable plugins out of serialized models.

**HTTP inference.** Benchmark a local Rust service with one warmed predictor
per worker, explicit concurrency and memory budgets, timeouts, backpressure
and optional microbatching. Serve an allowlisted model version with health
and readiness checks. Expose metrics without input values. Validate payloads,
limit body size, enforce authentication and TLS at the deployment boundary,
and retain a tested rollback. Follow the [OWASP REST guidance](https://cheatsheetseries.owasp.org/cheatsheets/REST_Security_Cheat_Sheet.html).

**Cloud training.** First run a single process from a frozen container with
read-only inputs and a persistent output volume. A durable object-store
checkpoint should upload immutable parts, verify every digest and publish a
manifest last with a [conditional write](https://docs.rs/object_store/latest/object_store/enum.PutMode.html).
Introduce data parallelism only after measuring communication cost and
testing restart with worker failure, duplicate input detection and changed
world size. The current file lock applies only to local runs.
