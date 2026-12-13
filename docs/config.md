# Prepare a CSV table and TOML config

## Create the config

Use guided prompts or pass all settings from a script.

```sh
tabrivet init experiment.toml --interactive
```

```sh
tabrivet init price.toml --task regression --train train.csv \
  --validation validation.csv --features length,width,height --target price
tabrivet check price.toml
```

Both commands create ordinary files for review. Paths are relative to the
TOML file. The `check` command reads data. The `init` command can run before
the CSV files exist. Existing configs are protected from overwrite.

## A minimal experiment

```toml
version = 1

[data]
train = "train.csv"
validation = "validation.csv"

[schema]
task = "regression"
target = "price"
features = ["length", "width", "height"]
```

CSV files must have a header. The example below fits the schema.

```text
width,length,height,price
2.2,3.1,1.0,43
1.5,2.7,,35
4.0,2.4,1.3,55
```

- Columns are matched by name. Extra columns are ignored. The target cannot
  appear in the feature list. Check for indirect leakage such as IDs or
  totals calculated after the outcome.
- Features must be numeric. A blank cell, `NA` or `null` is missing. Training
  computes a mean and population standard deviation over observed values per
  feature. Constant columns use a scale of one. A completely missing training
  column is rejected.
- A missing feature maps to zero after normalization. A second input channel
  per column records missingness. Holdout and prediction statistics never
  change the fitted transform.
- Use finite numeric labels for regression, 0 or 1 for binary and contiguous
  integer IDs from zero for multiclass. Only multiclass needs `classes = 3`
  or another count from 3 through 256 under `[schema]`. Every class must
  occur in the training split. Labels cannot be missing during evaluation.
- Keep the two input files immutable. Identical training and validation files
  fail validation. Partial row overlap, entity leakage and time leakage
  require your own split checks.

## Tuning defaults

These two sections are optional. All values shown are the defaults.

```toml
[model]
width = 32
blocks = 1

[training]
device = "cpu"
threads = 1
seed = 42
epochs = 30
batch_size = 64
shuffle_batches = 16
learning_rate = 0.003
weight_decay = 0.01
patience = 5
checkpoint_steps = 1000
```

| Change | When to try it | What to watch |
| --- | --- | --- |
| Lower `learning_rate` | Loss spikes or training diverges | Number of updates to reach the same score |
| Increase `width` or `blocks` | Both training and validation are weak | Model memory, latency and overfitting |
| Increase `batch_size` | Small batches leave the accelerator idle | Peak memory and updates per epoch |
| Increase `shuffle_batches` | Similar records arrive together | Buffer memory and time to the first update |
| Change `threads` | CPU training is slow | Oversubscription and process-wide LibTorch settings |
| Lower `checkpoint_steps` | Preemption is likely | Write time, storage and maximum replay |

Use `patience = 0` to disable early stopping. Use `checkpoint_steps = 0`
to turn off periodic saves within an epoch. Completed epochs and graceful
pauses still create checkpoints. Change one setting at a time in a **new
run**, keep the split fixed and select settings on validation scores.
Report several seeds before drawing conclusions.

## Local limits

Currently the CLI accepts 1–1,024 numeric features, up to 4,096 CSV fields
and 1 MiB of decoded data per record. Feature names are trimmed and limited
to 256 bytes. Models support 1–1,024 hidden units, 0–8 residual blocks and up
to two million parameters. Configuration validation checks the shuffle and
activation sizes before starting training. The [scaling notes](scale.md)
explain what contributes to process memory.
