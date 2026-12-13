# Architecture and design decisions

The implementation starts with one Rust crate, one public library and one
thin executable. Each stage has a separate module and a focused test. Split
crates only when their dependencies, build costs or public interfaces justify
a separate release.

```text
CLI or Rust caller
  │
  ├─ config ── data ── bounded numeric batches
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
| `config.rs`, `device.rs` | Validate settings, reject unknown keys, select and probe devices |
| `data/` | Decode CSV and fit transforms. `epoch.rs` verifies training inputs and reconstructs shuffled batches |
| `model.rs`, `model/torch.rs` | Define tensor shapes, initialize weights, run LibTorch autograd and update AdamW moments |
| `model/row.rs` | Pack validated weights for CPU inference and evaluate the frozen residual network in Rust |
| `train.rs` | Control one writer, manage steps, select a model and log each run |
| `artifact.rs`, `storage.rs` | Validate, digest, rotate and atomically replace local artifacts |
| `metrics.rs`, `predict.rs` | Share metrics and prediction code between the CLI and Rust callers |

## Why Rust and LibTorch?

The native CLI was the first requirement. [tch](https://github.com/LaurentMazare/tch-rs)
lets us call PyTorch's tensor operators and autograd from Rust. This costs
binary compatibility work on every platform. Pinning the two versions,
checking download hashes and testing a real backward pass are part of
the build. A future Python wheel should wrap the same library through
[PyO3](https://pyo3.rs/main/) and [maturin](https://www.maturin.rs/).
A second training engine would double the number of recovery paths to test.

LibTorch thread settings are process-wide. Applications should set an explicit
thread budget and avoid changing it from concurrent training jobs. Keep
different jobs in separate processes when they need different settings.

## Two inference builds

Both builds verify the complete SafeTensors file before constructing a
predictor. A checkpoint has extra optimizer and recovery state. Inference
reads the current model weights and skips creating tensors for the other
groups. Use `best.safetensors` for the validation-selected model.

With the default `torch` feature, compact models on CPU also cache a
transposed copy for single-row Rust calls. The cache is limited to 65,536
float32 parameters (256 KiB), 128 input columns, 128 hidden units and 128
outputs. A nonqualifying model uses LibTorch. Multi-row batches, CSV jobs,
training and accelerator calls continue through LibTorch.

The [standalone CPU build](install.md#standalone-cpu-prediction) omits
LibTorch and uses the packed Rust network for every model within the normal
schema and parameter limits. It reuses two hidden buffers across a batch.
Tests compare both kernels with an independent fixed model and a range of
depths, widths, missing values and output shapes. Different float32 reduction
orders can affect the last digits or a class decision near a tie.

## Model and optimizer

Each input has one standardized value and one missingness indicator. The
network uses a linear projection and SiLU, followed by zero or more residual
blocks and one output layer. Each block adds a learned linear transformation
with SiLU activation to its input. Regression minimizes mean squared error
on standardized labels. Binary classification uses a stable loss on logits.
Multiclass training uses cross-entropy. A local seeded generator initializes
weights on CPU before transferring tensors to the chosen backend.

The [optimizer bindings](https://docs.rs/tch/0.27.0/tch/nn/struct.Optimizer.html)
lack public serialization of their moments. TabRivet keeps two named tensors
per parameter and a global update count. A reference test compares weights
and both moments against PyTorch AdamW. There is no dropout or implicit
random augmentation to restore. Any stochastic layer needs an explicit
random-state design and a restart test.

## Extension points

**Another data source.** Start with [Arrow record batches](https://arrow.apache.org/rust/parquet/arrow/arrow_reader/index.html)
and project the requested columns before decoding. Define a stable shard
order, row group and row offset. Budget decoded bytes and queue depth. For
categories, reserve distinct missing, rare and unseen IDs and cap vocabulary
growth. For a network-backed store, pin immutable versions of every shard.

**Another task.** Add a shape contract, target validation, loss, prediction
decoding, selection metric and a hand-calculated fixture. For ranking, use
a separate query ID and ordered relevance labels. Keep groups intact across
splits, shuffles, batch boundaries and workers. Begin with
[RankNet](https://www.microsoft.com/en-us/research/publication/learning-to-rank-using-gradient-descent/)
and a bounded sample of unequal-relevance pairs. Evaluate macro NDCG@10.
Define stable ties, gain, discount and the treatment of zero ideal gain in
the recipe. Report skipped groups. Keep the ranking API explicit about
groups, as in the [LightGBM ranker](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.LGBMRanker.html).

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
