![TabRivet connects a table of data to a neural network](docs/assets/tabrivet.webp)

# TabRivet · Tabular deep learning in Rust

[![Local alpha](https://img.shields.io/badge/status-local%20alpha-116e65?style=flat-square)](docs/plan.md)
[![Rust edition 2024](https://img.shields.io/badge/Rust-2024-b44c29?style=flat-square)](Cargo.toml)
[![PyTorch LibTorch 2.15.0](https://img.shields.io/badge/LibTorch-2.15.0-b44c29?style=flat-square)](docs/install.md)
[![Lean 4 batch proofs](https://img.shields.io/badge/Lean%204-batch%20proofs-315778?style=flat-square)](proofs/Batch.lean)

**Train a neural network from a CSV. Stop mid-epoch. Resume from the same
batch order.** TabRivet is a native Rust CLI and library for classification
and regression on tabular data. It uses PyTorch’s LibTorch runtime and
requires no Python interpreter for training or prediction.

[Manual](docs/index.md) · [Configuration](docs/config.md) · [Benchmarks](docs/evaluation.md) · [Roadmap](docs/plan.md) · [Contribute](CONTRIBUTING.md)

## 🚀 Run your first classifier

From a source checkout on Apple Silicon or x86-64 Linux, install Rust, a
C++17 toolchain and [build prerequisites](docs/install.md). Then run

```sh
make bootstrap
make demo
```

The first command fetches the pinned LibTorch runtime and Rust dependencies.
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

Run `make compare` with uv installed to reproduce the [validation
comparisons](benchmarks/README.md) against XGBoost decision trees.

This local alpha supports numeric CSV on a single machine. We exercised
macOS CPU and Apple Silicon MPS, plus Linux x86-64 CPU under emulation.
Windows and CUDA need hardware verification. The [development plan](docs/plan.md)
covers categorical features, Parquet, scikit-learn estimators, learning to
rank, HTTP inference and distributed training.

## Build with us

`make help` lists commands. Run `make check` for formatting, Clippy and
tests. Run `make docs` and open `book/index.html` for the searchable manual.
The [contribution guide](CONTRIBUTING.md) explains the optional Lean proofs
and device tests.

TabRivet is a working name. The code license and public distribution are
pending review. Dataset credits and terms are documented separately for
[Iris](examples/iris/README.md) and [Bike Sharing](docs/evaluation.md).
