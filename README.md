![TabRivet connects a table of data to a neural network](docs/assets/tabrivet.webp)

# TabRivet · Tabular deep learning in Rust

[![Public alpha](https://img.shields.io/badge/status-public%20alpha-116e65?style=flat-square)](docs/plan.md)
[![Native CLI tests on Linux, macOS and Windows](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/actions/workflows/ci.yml)
[![Rust edition 2024](https://img.shields.io/badge/Rust-2024-b44c29?style=flat-square)](Cargo.toml)
[![Native Rust CPU](https://img.shields.io/badge/CPU-native%20Rust-116e65?style=flat-square)](docs/install.md)
[![Lean 4 proofs](https://img.shields.io/badge/Lean%204-8%20specifications-315778?style=flat-square)](docs/contributing.md#what-lean-checks)

**Train and serve tabular neural networks in Rust.** Predict a number,
classify rows, rank search results, recommend items or export embeddings.
The default CPU build needs Rust and a platform linker. It streams CSV,
learns from numeric and categorical columns, and can restart mid-epoch.
Use [YAML or TOML](docs/config.md) and the same SafeTensors file in the CLI
and your Rust application.

[Manual](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/) · [Configuration](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/config.html) · [Model quality](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/evaluation.html) · [Inference benchmarks](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/latency.html) · [Roadmap](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/plan.html) · [Contribute](CONTRIBUTING.md)

[Español][es] · [Português][pt] · [Français][fr] · [Italiano][it] · [日本語][ja] · [简体中文][zh] · [العربية][ar] · [Deutsch][de] · [हिन्दी][hi] · [한국어][ko] · [Bahasa Indonesia][id] · [Türkçe][tr]

[es]: https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/start-es.html
[pt]: https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/start-pt-BR.html
[fr]: https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/start-fr.html
[it]: https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/start-it.html
[ja]: https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/start-ja.html
[zh]: https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/start-zh-Hans.html
[ar]: https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/start-ar.html
[de]: https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/start-de.html
[hi]: https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/start-hi.html
[ko]: https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/start-ko.html
[id]: https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/start-id.html
[tr]: https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/start-tr.html

## Run the examples

Install [Rust](https://rustup.rs/) 1.90 or later. From a terminal:

```sh
git clone https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning.git tabrivet
cd tabrivet
cargo playbook
```

The [playbook](docs/recipes.md) fits fourteen models on nine bundled datasets
and writes validation predictions under `runs/playbook.*/`. Look for
`shelf/recommend/books.csv` for the top two titles per reader,
`letters/classifier/shortlist.csv` for three guesses per letter and
`abalone/regression/regions.csv` for [prediction intervals](docs/calibration.md). To use the
held-out test splits after model selection, run `cargo playbook --test`. For a
single classifier run `cargo xtask demo`. To follow the translated quickstarts
in one command, run `cargo xtask guide`. It pauses and resumes training,
checks the predictions, recommends books and measures interval coverage.
Open `runs/guide.*/` for each step’s JSON report and the five CSV outputs.

## Use the library

Add `tabrivet = { path = "../tabrivet" }` and `anyhow = "1"` under
`[dependencies]` in a neighboring Rust project. Run this once with a new
directory:

```rust
use tabrivet::{Config, fit};

fn main() -> anyhow::Result<()> {
    let config = Config::load("../tabrivet/examples/shelf/recommend.yaml".as_ref())?;
    let model = fit(&config, "runs/books")?;
    let row = [Some("Ada"), Some("science"), Some("print")];
    println!("{:?}", model.predict_mixed(&[], &row)?);
    println!("{:?}", model.embed_mixed(&[], &row)?);
    Ok(())
}
```

For repeated requests [load the best model](docs/predict.md#use-the-rust-api)
once. See [cosine search](examples/neighbors.rs) and [grouped ranking](docs/ranking.md).

## Try a checkpoint

```sh
cargo tabrivet doctor --device cpu
cargo tabrivet check examples/iris/multiclass.toml
cargo tabrivet train examples/iris/multiclass.toml --run runs/flowers --max-steps 7
cargo tabrivet inspect runs/flowers/latest.safetensors
cargo tabrivet resume runs/flowers
cargo tabrivet evaluate runs/flowers/best.safetensors examples/iris/test.csv --detailed
cargo tabrivet benchmark runs/flowers/best.safetensors examples/iris/validation.csv --batch-size 8 --passes 100
cargo tabrivet predict runs/flowers/best.safetensors examples/iris/test.csv -o runs/flowers/predictions.csv
```

The seventh update is in epoch two. Resume restores the weights, AdamW
moments, shuffle position and validation history. A new experiment needs a
fresh run directory. Press **Ctrl+C** during training to checkpoint at an
update boundary. For [fine-tuning](docs/training.md), start a new run with
`train --from` and a compatible configuration.

## Bring your own table

```sh
cargo tabrivet init experiment.yaml --interactive
cargo tabrivet check experiment.yaml
cargo tabrivet train experiment.yaml --run runs/first
```

Choose features, a target and separate training and validation files.
Only training rows determine normalization and category IDs. Check
[input importance](docs/embeddings.md#shuffle-one-feature-at-a-time) on
validation data. Use `importance` to mask inputs or `importance --permutations 10`
to shuffle one feature at a time.

| Task | Output | Evaluation |
| --- | --- | --- |
| Regression | A prediction in the target’s original units | RMSE, MAE, R² |
| [Poisson regression](docs/recipes.md#predict-a-count) | A positive expected count | Mean Poisson deviance, RMSE, MAE |
| Quantile | A conditional percentile | Pinball loss, coverage |
| Binary classification | Class and two probabilities | Log loss, accuracy, macro F1 |
| Multiclass classification | Class and one probability per class | Log loss, accuracy, macro F1 |
| Ranking | Score per row and optional top-k per group | NDCG@10, MRR@10 |

`evaluate --detailed` adds a [classifier report](docs/classification.md)
with a confusion matrix, per-class scores, top-k accuracy, Brier score and confidence bands.
Binary reports also include exact ROC AUC and average precision.
Use `predict --top-k 3` for a [ranked list of likely labels](docs/classification.md#shortlist-three-letters).

For a range of values or a set of likely classes, use `calibrate` on a
separate labeled split. Pass the saved JSON to `predict --calibration`
and check coverage on fresh data with `evaluate --calibration`.
For [intervals that adapt to the row](docs/calibration.md#vary-the-width-by-row),
pair lower and upper quantile models with `--upper-model`.

Use JSON on standard output for scripts and `metrics.jsonl` for experiment
tracking. Applications can load `best.safetensors` once and use the
[Rust prediction API](docs/predict.md) for single rows, batches or files.
For a smaller deployment, run `cargo build --locked --profile inference --no-default-features` to build
`target/inference/tabrivet`. Enable [optional LibTorch](docs/install.md)
for Apple MPS or compatible CUDA installations.

## What we measured

The [Rust CPU replay](docs/scale.md) trained on 100 million generated rows
in 86.93 s with 20.34 MiB peak RSS on an Apple M5 Pro. The resumed model
and checkpoint matched the uninterrupted digests at four threads.

The [native Rust comparison](docs/latency.md#native-rust-and-xgboost)
includes XGBoost validation quality, inference latency, throughput, memory
and model size. Verify the saved measurements with `cargo xtask verify`.

### Earlier LibTorch results

- **Iris.** TabRivet and XGBoost trees both classified 28 of 30 test
  rows correctly in each of the binary and multiclass tasks.
- **Bike Sharing.** Median held-out RMSE across three seeds was 71.03
  rentals per hour for TabRivet and 83.63 for XGBoost trees. Lower is
  better. See the [comparison with XGBoost, LightGBM and
  CatBoost](docs/evaluation.md) for all budgets, ranges and limitations.
- **One billion generated rows.** With eight numeric features and one
  CPU thread, a full epoch took 12 minutes 13 seconds and peaked at
  104.72 MiB of process memory on an Apple M5 Pro. A separate Linux run
  trained on ten million rows in a 256 MiB container. See the [workload,
  recovery checks and limitations](docs/scale.md). Run `cargo xtask replay` to
  try the million-row comparison locally.

### How fast is a prediction?

Warm, single-row **microseconds per request** on one Apple M5 Pro CPU
thread. Each cell gives p50, p95 and p99 in that order.

| Task | TabRivet · p50 / p95 / p99 | XGBoost trees · p50 / p95 / p99 |
| --- | ---: | ---: |
| Iris binary | 0.250 / 0.292 / 0.334 | 5.083 / 5.625 / 6.584 |
| Iris multiclass | 0.250 / 0.292 / 0.334 | 9.167 / 10.083 / 11.375 |
| Bike Sharing regression | 0.750 / 0.875 / 1.000 | 44.709 / 52.125 / 68.458 |

These are medians of nine processes on repeated validation rows. The
timers exclude startup and network traffic. On Bike Sharing the full
build used 94.6 MiB peak process memory, XGBoost used 29.1 MiB and
standalone Rust used 4.3 MiB. The full build had the highest throughput
at 512 rows per request. Explore the [interactive XGBoost comparison](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/latency.html)
to change the task, batch size and metric.

For a local Rust run, use `cargo xtask compare --task binary`.
Open `runs/compare.*/report.html` for an offline interactive report.
The default uses archived XGBoost quality scores. Pass `--xgboost PATH`
to fit and time the official 3.4.1 shared library in a separate process.
See the [benchmark protocol](benchmarks/README.md) for all three tasks.

This alpha supports mixed CSV on a single machine. [CPU tests](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/actions/workflows/ci.yml)
cover Linux x86-64, Apple Silicon and Windows x64. We also tested training
and recovery on an Apple GPU. CUDA still needs hardware verification.
The [development plan](docs/plan.md)
covers sparse inputs, Parquet, broader ranking benchmarks and distributed training.

## Build with us

`cargo tabrivet --help` lists model commands. `cargo xtask --help` lists repository
tools, including `bike`, `replay`, `proof` and `docs`. Run `cargo xtask check` for
formatting, Clippy and tests. Run `cargo xtask docs` and open `book/index.html`.
The [contribution guide](CONTRIBUTING.md) explains the optional Lean proofs
and device tests.

The code license is still undecided. Dataset credits and terms are
documented in the [dataset notes](examples/README.md).
