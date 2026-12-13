<div class="cover"><img src="assets/tabrivet.webp" width="2172" height="724" alt="TabRivet. A table of cells connects to a neural network."></div>

# Tabular deep learning in Rust

Train a small neural network from a CSV file. Pause it, resume it, then take
one file into your application. TabRivet uses PyTorch's native LibTorch
runtime. The library and CLI share the same Rust code.

<div class="routes">

[**Start with Iris**<span>Train and test offline</span>](quickstart.md)
[**Use your data**<span>Set up a TOML file</span>](config.md)
[**Resume a run**<span>Restore a checkpoint</span>](training.md)

</div>

## First run

On Apple Silicon or x86-64 Linux, clone the [GitHub repository](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning)
and run the Iris demo. See [installation](install.md) for prerequisites
and Windows.

```sh
git clone https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning.git tabrivet
cd tabrivet
make bootstrap
make demo
```

The demo creates a fresh directory under `runs/`. It trains on 90 Iris
observations, selects a model using 30 validation rows and scores a separate
30-row test split. It also writes the three class probabilities for each row.

## What the alpha supports

| Goal | Task | Main score |
| --- | --- | --- |
| Predict a number such as rental volume | `regression` | RMSE in the original units |
| Estimate the probability of an event | `binary` | Log loss |
| Choose from three or more classes | `multiclass` | Log loss |

Inputs are numeric CSV columns with optional missing values. The
[roadmap](plan.md) covers categorical embeddings, Arrow and Parquet,
scikit-learn, query ranking, web serving and distributed training.
Compare [validation and test scores](evaluation.md) and [CPU latency and
memory](latency.md) against XGBoost trees. For deployment without LibTorch,
build the [standalone Rust predictor](install.md#standalone-cpu-prediction).
