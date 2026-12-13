![TabRivet connects a table of data to a neural network](docs/assets/tabrivet.webp)

# TabRivet · Tabular deep learning in Rust

[![Public alpha](https://img.shields.io/badge/status-public%20alpha-116e65?style=flat-square)](docs/plan.md)
[![Native CLI tests on Linux, macOS and Windows](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/actions/workflows/ci.yml)
[![Rust edition 2024](https://img.shields.io/badge/Rust-2024-b44c29?style=flat-square)](Cargo.toml)
[![PyTorch LibTorch 2.15.0](https://img.shields.io/badge/LibTorch-2.15.0-b44c29?style=flat-square)](docs/install.md)
[![Lean 4 batch proofs](https://img.shields.io/badge/Lean%204-batch%20proofs-315778?style=flat-square)](proofs/Batch.lean)

**Train a neural network from a CSV. Stop mid-epoch. Resume from the same
batch order.** TabRivet is a native Rust CLI and library for classification
and regression on tabular data. It uses PyTorch’s LibTorch runtime and
requires no Python interpreter for training or prediction.

[Manual](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/) · [Configuration](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/config.html) · [Model quality](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/evaluation.html) · [Inference benchmarks](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/latency.html) · [Roadmap](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/plan.html) · [Contribute](CONTRIBUTING.md)

## 🚀 Run your first classifier

On Apple Silicon or x86-64 Linux, install Rust, a C++20 toolchain and
the [build prerequisites](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/install.html). Windows users can
follow the [PowerShell instructions](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/install.html#windows-x64).

On macOS or Linux, run

```sh
git clone https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning.git tabrivet
cd tabrivet
make bootstrap
make demo
```

`make bootstrap` fetches the pinned LibTorch runtime and Rust dependencies.
The demo uses the included [Iris dataset](examples/iris/README.md). It
trains on 90 rows, selects an epoch on 30 validation rows and scores 30
held-out examples. Look under `runs/iris.*/` for a model, logs and a CSV
with a probability for each flower species.

## Try a checkpoint

```sh
make release
export PATH="$PWD/target/release:$PATH"

tabrivet doctor --device cpu
tabrivet check examples/iris/multiclass.toml
tabrivet train examples/iris/multiclass.toml --run runs/flowers --max-steps 7
tabrivet inspect runs/flowers/latest.safetensors
tabrivet resume runs/flowers
tabrivet evaluate runs/flowers/best.safetensors examples/iris/test.csv
tabrivet predict runs/flowers/best.safetensors examples/iris/test.csv \
  --output runs/flowers/predictions.csv
```

The seventh update is in epoch two. Resume restores the weights, AdamW
moments, shuffle position and validation history. A new experiment needs a
fresh run directory. Press **Ctrl+C** during training to checkpoint at an
update boundary. For [fine-tuning](docs/training.md), start a new run with
`train --from` and a compatible configuration.

## Bring your own table

```sh
tabrivet init experiment.toml --interactive
tabrivet check experiment.toml
tabrivet train experiment.toml --run runs/first
```

Choose named numeric columns, a target and separate training and validation
files. Tune the residual network, learning rate, batch size and early stopping
in [TOML](docs/config.md). Missing features get a learned signal through a
separate indicator. Only training rows determine normalization.

| Task | Output | Evaluation |
| --- | --- | --- |
| Regression | A prediction in the target’s original units | RMSE, MAE, R² |
| Binary classification | Class and two probabilities | Log loss, accuracy, macro F1 |
| Multiclass classification | Class and one probability per class | Log loss, accuracy, macro F1 |

Use JSON on standard output for scripts and `metrics.jsonl` for experiment
tracking. Applications can load `best.safetensors` once and use the
[Rust prediction API](docs/predict.md) for single rows, batches or files.
For a smaller deployment, run `make inference` to build
`target/inference/tabrivet`. The [standalone CPU predictor](docs/install.md#standalone-cpu-prediction)
loads the same model files without LibTorch.

## 📊 What we measured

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
  recovery checks and limitations](docs/scale.md). Run `make replay` to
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

With uv installed, run `make compare-quick` for single rows or
`make compare` for all sizes. Open `runs/compare.*/report.html` for
an offline interactive report. The [benchmark protocol](benchmarks/README.md)
explains how to compare a change against a saved build and XGBoost.

This alpha supports numeric CSV on a single machine. [CPU tests](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/actions/workflows/ci.yml)
cover Linux x86-64, Apple Silicon and Windows x64. We also tested training
and recovery on an Apple GPU. CUDA still needs hardware verification.
The [development plan](docs/plan.md)
covers categorical features, Parquet, scikit-learn estimators, learning to
rank, HTTP inference and distributed training.

## Build with us

`make help` lists commands. Run `make check` for formatting, Clippy and
tests. Run `make docs` and open `book/index.html` for the searchable manual.
The [contribution guide](CONTRIBUTING.md) explains the optional Lean proofs
and device tests.

The code license is still undecided. Dataset credits and terms are
documented separately for
[Iris](examples/iris/README.md) and [Bike Sharing](docs/evaluation.md).
