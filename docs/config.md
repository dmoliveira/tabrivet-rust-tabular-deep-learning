# Prepare a table with YAML or TOML

Use `.yaml` or `.yml` for YAML and `.toml` for TOML. The same schema,
defaults and checks apply. Unknown keys fail early.

## Create the config

Use guided prompts or pass all settings from a script.

```sh
tabrivet init experiment.yaml --interactive
```

```sh
tabrivet init price.yaml --task regression --train train.csv \
  --validation validation.csv --features length,width,height --target price
tabrivet check price.yaml
```

Relative paths start beside the config file. `init` protects existing files.
In the guided form enter `-` for no numeric columns. Leave the categorical
prompt blank for a numeric table. You can write a template before getting data.

### Use an external drive

Set `TABRIVET_DATA_ROOT` in your shell to an **existing absolute directory**.
Keep the drive name in that setting. You can share the same recipe across
machines by writing `@data/` before the path inside that directory.

```sh
export TABRIVET_DATA_ROOT="/path/to/My Datasets"
cargo xtask data-root
cargo xtask bike
cargo tabrivet check '@data/bike/seed-7.toml'
```

In PowerShell use `$env:TABRIVET_DATA_ROOT = 'E:\My Datasets'`.
`cargo xtask bike` prepares or verifies `bike/` under that root.
The other [dataset commands](recipes.md#choose-where-to-store-downloads)
use the same layout. To keep the recipe in your project instead:

```sh
cargo tabrivet init rentals.yaml --infer --target cnt \
  --train '@data/bike/train.csv' --validation '@data/bike/validation.csv'
cargo tabrivet check rentals.yaml
```

`init` keeps the marker in the file. Quote it in hand-written YAML:

```yaml
data:
  train: "@data/bike/train.csv"
  validation: "@data/bike/validation.csv"
```

You can mix these inputs with ordinary absolute paths and files beside the
recipe. The marker works for tabular and text recipes, fold inputs,
[tuning grids](tuning.md#run-the-six-fits) and CLI CSV arguments such
as `predict` and `evaluate`. In Rust, `Config::load`
resolves recipe inputs; for a separate file use
`tabrivet::config::dataset_path("@data/bike/test.csv")?`.
The dataset root leaves output paths alone. A run's saved config contains
resolved input paths for recovery, so share the original recipe.

If the drive moves, change the setting before reading the recipe again.
A missing root fails early. `@data/` requires the setting and rejects `..`.
Use `./@data/` for a literal folder named `@data` beside a recipe.

### Keep runs on a separate drive

Point `TABRIVET_RUN_ROOT` at an **existing, writable, absolute directory**
on the mounted drive. Use a directory that disappears when the drive is
offline. Check the mount before starting or resuming. TabRivet cannot tell
whether an empty directory already present at startup is the intended drive.

```sh
export TABRIVET_RUN_ROOT="/path/to/Training Runs"
cargo tabrivet train examples/iris/multiclass.toml --run '@run/iris/first' --max-steps 7
cargo tabrivet resume '@run/iris/first'

cargo tabrivet tune examples/cars/classifier.yaml --grid examples/cars/members.yaml \
  --run '@run/cars/search' --max-fits 1
cargo tabrivet tune examples/cars/classifier.yaml --grid examples/cars/members.yaml \
  --run '@run/cars/search' --resume
```

In PowerShell use `$env:TABRIVET_RUN_ROOT = 'E:\Training Runs'`.
The first command writes under `iris/first` on that drive. The search
keeps its plan, fits and winner together under `cars/search`. The Rust
`train::train`, `train::resume`, `fit` and `Grid` training methods accept
the same marker for the run directory. Reports give resolved paths.

Only a leading `@run/` in these run arguments selects the drive.
`runs/iris`, absolute paths and `./@run/iris` remain literal, even if
the setting is invalid. Other paths, including `--output`, `--from`
and the source of `--extend-from`, stay literal. Use `/` between UTF-8
names. Avoid `..`, links below the root, colons, backslashes, single
quotes, control characters and names ending in a space or dot.

**If a write fails**, restore the original volume and inputs first. Use
`resume` for a fit with a committed checkpoint or `tune --resume` on the
search directory with the original recipe, grid and trial count. Leave
`latest.safetensors` and `previous.safetensors` together. When there is
no complete checkpoint for a started fit, preserve the failed directory
for inspection and start a new run under another name.

TabRivet probes writability and holds directory handles for the invocation.
It checks their identities again after syncing a temporary checkpoint,
before renaming it. A missing root or changed directory stops the write.
These checks cover ordinary disconnects and replacements between operations.
They cannot prevent a simultaneous mount change inside a filesystem call.
Before relying on a network volume, test locking from two clients, atomic
rename, stable file identities, sync and recovery after reconnecting with a
disposable run. A stalled filesystem call can still delay an error.

### Suggest inputs from CSV

```sh
tabrivet init books.yaml --infer --task ranking --group visit \
  --target relevance --exclude title --min-frequency 2 \
  --train examples/shelf/train.csv --validation examples/shelf/validation.csv
tabrivet check books.yaml
```

`--infer` scans only the training file. It skips the target, query ID,
`--weight-column` and `--exclude` columns. Here it finds three categories: `reader`, `topic` and
`format`. A column of finite numbers and blanks becomes numeric. Use
`--categorical origin` to force a numeric code to stay categorical.
Review the suggested list for IDs and other labels. For example, exclude
`virginica` when predicting `species` on Iris. `check` reads both splits.
Use [describe](analysis.md) to compare inputs, count missing values and
look for shifts or unfamiliar categories before training.

## A minimal experiment

```yaml
version: 1
data: {train: train.csv, validation: validation.csv}
schema:
  task: regression
  target: price
  features: [length, width, height]
```

The equivalent TOML:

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

**Only one input file?** For [`time-folds` or `backtest`](time-folds.md#preview-five-weeks)
and [`group-folds`](tuning.md#save-one-split), use
`data: {train: train.csv}` in YAML or omit `validation` in TOML.
These commands create validation splits from that source. They also
accept the two-path template from `init` when `validation.csv` does
not exist. `check`, `train` and `cross-validate` require both files.

With `--features parquet`, `data.train` and `data.validation` can also
point to [Parquet manifests](scale.md#read-selected-parquet-columns).
Each manifest lists the columns and shards to read, in order.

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
- Put numeric columns in `features`. A blank cell, `NA` or `null` is missing. Training
  computes a mean and population standard deviation over observed values per
  feature. Constant columns use a scale of one. A completely missing training
  column is rejected.
- A missing number maps to zero in all its value channels. A separate
  flag per number records missingness. Holdout and prediction statistics
  never change the fitted transform.
- Use finite numeric labels for regression or quantiles, 0 or 1 for binary and contiguous
  integer IDs from zero for multiclass. Only multiclass needs `classes = 3`
  or another count from 3 through 256 under `[schema]`. Every class must
  occur in the training split. Labels cannot be missing during evaluation.
- Keep the two input files immutable. Identical training and validation files
  fail validation. For repeated customers, subjects or queries, use
  [whole-group folds](tuning.md#keep-each-person-together). Check other
  sources of overlap and keep time-based holdouts in chronological order.
- Keep [calibration](calibration.md) and test files out of the training
  config. Pass them to `calibrate` and `evaluate` after model selection.

## Give a number several slopes

By default, each number enters the first layer as one standardized value.
If a change of 100 Hz matters more at low frequencies than at high ones,
try giving that layer a different slope in each range. Add `piecewise_bins`
under `schema` for just the numbers you want to change:

```yaml
{{#include ../examples/airfoil/ramp5.yaml}}
```

```sh
cargo tabrivet check examples/airfoil/ramp5.yaml
cargo run --locked --release --example piecewise
```

The five ranges start and end at **200, 630, 1,250, 2,500, 5,000 and
20,000 Hz**, from the 887 training rows. Each channel measures how far
through one range you are. At **1,000 Hz** the first range is complete
and the second is 370 of 620 Hz complete. The row contains
`[1, 0.597, 0, 0, 0]` after rounding. The model still takes one raw
frequency. Other numbers keep their usual scaling.

- A value at or below 200 gives five zeros. A missing value also gives
  five zeros, **with the missing flag set**. Above 20,000 all five
  channels stay at one. If extrapolation matters, compare the scalar.
- TabRivet places edges at equally spaced training quantiles. It ignores
  missing values and includes rows with zero training weight. Repeated
  edges merge. A constant keeps one zero channel and a flag.
- `check` and `inspect` show the saved `profile.piecewise_edges` and
  zero-based `piecewise_layout`. Here `start: 4, width: 5, missing: 13`
  means positions 4 through 8 and a flag at 13. A fresh fold fits its own
  edges. `--from` and `resume` use the saved ones.
- [`audit-ramps`](piecewise.md#check-for-clipping) compares a new feature
  CSV with the saved endpoints. It counts clipped rows and values separately.
- Request 2–64 intervals per numeric column, at most 32 columns and
  1,024 intervals in total. In TOML, put `piecewise_bins = { frequency_hz = 5 }`
  under `[schema]`. With `init`, repeat `--piecewise-bins COLUMN=COUNT`.
  With `--infer`, each named column must be inferred as numeric.

Compare `scalar.yaml`, `ramp5.yaml` and `ramp9.yaml` in `examples/airfoil/`
using validation RMSE ↓ (lower is better). They put frequency last so
the other four numbers keep the same positions. Extra channels use
[more batch memory](scale.md#what-uses-memory) and add model parameters.
See [what each channel contains at 500 Hz](piecewise.md) and compare
with an equally wide model that still uses one frequency.

<details>
<summary>Rust: inspect the ranges and encode four readings</summary>

```rust,ignore
{{#include ../examples/piecewise.rs:2:}}
```

`Profile::numeric_inputs()` gives the actual positions after merging ties.
For existing Rust struct literals, add `piecewise_bins: Default::default()`
to `Schema` and `piecewise_edges: vec![]` to `Profile`, or use `Schema::new`
and `data::inspect`. Existing YAML, TOML and model files work as before.
Models with ramps require a reader that understands the new fields.

</details>

## Categories and task settings

```yaml
{{#include ../examples/shelf/recommend.yaml}}
```

- Put text or code columns in `categorical`. Omit `features` for an all-text
  table. The two lists, group and target must be disjoint. Use
  `--categorical reader,topic,format` with `init`.
- Values are trimmed and case-sensitive. Empty, `NA` and `null` are missing
  (the two markers ignore case).
  Only training rows create levels. With `min_frequency: 2`, singletons
  share the rare channel. The default is 1. Missing has its own channel;
  an unseen level activates none. Each active channel selects one learned
  vector in the input layer. [Compare category shares before and after
  pooling](analysis.md#check-classes-and-categories) with `describe`.
- `task: ranking` requires `group` and sorted rows. Use `--group visit`
  with `init`. Choose `--rank-weighting ndcg-at-10` to give swaps near
  the top more weight. See [query rules](ranking.md#prepare-your-own-groups).
- `task: quantile` requires `quantile` strictly between 0 and 1, such as
  `0.9`. Use `--task quantile --quantile 0.9` with `init`.
- `task: poisson` accepts counts from 0 to 16,777,216, the range where
  every nonnegative integer fits exactly in float32. Use the same time
  window or exposure for each row. See [daily rentals](recipes.md#predict-a-count).
- `task: multiclass` requires `classes`. For example, `classes: 4`
  accepts 0, 1, 2 and 3. Use `--task multiclass --classes 4` with `init`.

## Bound a large category

Have more product codes than you can keep in a vocabulary? Give one
column a fixed number of **buckets**. Each code always goes to the same
bucket. Two codes that land together share one learned vector. Leave
smaller categories exact so that you can still distinguish their values.

```yaml
schema:
  task: binary
  target: bought
  features: [price]
  categorical: [sku, department]
  hash_buckets: {sku: 256}
  min_frequency: 2
```

Here `min_frequency` counts **buckets** for `sku` and **strings** for
`department`. Two different codes seen once each can together reach the
threshold of two. A new code can land in a familiar bucket. A bucket
absent from training activates no channel. Missing values bypass hashing.

Try a deliberately small example with three readers and two buckets:

```sh
cargo tabrivet init readers.yaml --task ranking --group visit --target relevance \
  --train examples/shelf/train.csv --validation examples/shelf/validation.csv \
  --categorical reader,topic,format --hash-buckets reader=2 --min-frequency 2
cargo tabrivet check readers.yaml
cargo tabrivet describe readers.yaml --category-shift readers.svg
cargo run --locked --example hash_buckets
```

`init` adds the named column to `categorical` if needed, even for numeric
codes with `--infer`. Repeat `--hash-buckets COLUMN=COUNT` for other
columns. Each has its own block. Choose positive counts totaling at most
4,096. In TOML use `hash_buckets = { sku = 256 }` under `[schema]`.
Use [`describe --vocabulary`](analysis.md#check-the-training-vocabulary-budget)
to see which exact columns use the shared level and key-byte limits before
you choose a hash width.

**In Rust**, send the original strings to the fitted model. Ada and Mei
both land in bucket 1 and get the same score for a printed science book.
Kai lands in bucket 0. The two occupied buckets plus missing and rare
use four channels.

```rust,ignore
{{#include ../examples/hash_buckets.rs:2:}}
```

`data::category_bucket("foo", 100)?` returns `Some(12)` before fitting.
The rule for a nonmissing token matches the index of scikit-learn’s
[`FeatureHasher`](https://github.com/scikit-learn/scikit-learn/blob/1.8.0/sklearn/feature_extraction/_hashing_fast.pyx)
with `alternate_sign=false`: MurmurHash3 x86 32 on trimmed UTF-8 bytes,
seed zero, unsigned magnitude of the signed result modulo the bucket count.
No Unicode normalization is applied. TabRivet then assigns [model slots](predict.md#export-and-reuse-network-inputs)
using training counts. A bucket number and a slot are different.

Hashing bounds the vocabulary, but collisions can hide [changes in the
incoming data](analysis.md#check-classes-and-categories). Compare validation
scores against leaving the column out. A saved hashed vocabulary contains
slot numbers instead of the raw codes. Hashing is deterministic and does
not anonymize the input.

For a real example, [compare 25,844 shopper–product keys](hash-buckets.md).
See why 5,102 new keys produced zero new buckets, then measure what
changes when you leave the column out.

## Tuning defaults

These two sections are optional. All values shown are the defaults.

```toml
[model]
width = 32
blocks = 1
shared_members = 1

[training]
device = "cpu"
threads = 1
seed = 42
epochs = 30
batch_size = 64
shuffle_batches = 16
learning_rate = 0.003
weight_decay = 0.01
dropout = 0.0
label_smoothing = 0.0
warmup_steps = 0
cosine_steps = 0
patience = 5
min_delta = 0.0
checkpoint_steps = 1000
```

| Change | When to try it | What to watch |
| --- | --- | --- |
| Lower `learning_rate` | Loss spikes or training diverges | Number of updates to reach the same score |
| Try `huber_delta: 0.5` | A few regression labels look extreme | Validation RMSE ↓ and MAE ↓ in the original units |
| Add `clip_norm: 1.0` | A few batches have very large gradients | Training progress after clipping |
| Try `dropout: 0.1` or a smaller network | Training improves while validation stalls | Best validation score across seeds |
| Try `label_smoothing: 0.02` | A classifier is overconfident on mistakes | Validation log loss and Brier score |
| Compare `class_weights: [1, 4]` with equal weights | A binary classifier misses rare positives | Recall, false alarms and probability error on unweighted validation rows |
| Set [`weight_column: share`](row-weights.md) | Rows have different costs, even within one class | Positive examples per class, effective rows and unweighted validation error |
| Compare [`rank_weighting: ndcg_at_10`](ranking.md#weight-the-first-ten-results) with `uniform` | Only a few slots are visible | Validation NDCG@10 ↑ on complete queries |
| Increase `width` or `blocks` | Both training and validation are weak | Model memory, latency and overfitting |
| Try [`shared_members: 3`](ensemble.md#train-three-members-together) under `model` | You want to average predictions from one fit | Validation loss of the mean, file size and time for three passes |
| Increase `batch_size` | Small batches leave the accelerator idle | Peak memory and updates per epoch |
| Increase `shuffle_batches` | Similar records arrive together | Buffer memory and time to the first update |
| Change `threads` | Large batches run slowly | Wall time and memory per job. Start with 1, then try 2 and 4. |
| Lower `checkpoint_steps` | Preemption is likely | Write time, storage and maximum replay |
| Raise `checkpoint_epochs` | Short epochs spend much of their time saving | Save time and epochs to replay after a hard stop |
| Raise `min_delta` | Tiny validation gains keep extending training | [Epochs saved and quality on new groups](stopping.md#how-much-work-did-it-save) |

Run `cargo tabrivet check examples/msnbc/next.yaml` to see the
[input budgets](scale.md#size-a-shuffle-block). `buffers.max_shuffle_batches`
gives the largest allowed block at this batch size. Larger blocks can
change the order of training rows, so compare validation scores too.

Use `patience = 0` to disable early stopping. The absolute `min_delta`
still applies when choosing `best.safetensors`. It must be finite and
nonnegative. Change one setting at a time in a **new
run**, keep the split fixed and select settings on validation scores.
Report several seeds before drawing conclusions. Use the
[tuning walkthrough](tuning.md) to compare settings on the same split.

## Set the checkpoint interval

The default saves every epoch and every 1,000 optimizer updates. To save
every fifth epoch with no update-based saves, set these two fields in YAML:

```yaml
training:
  checkpoint_epochs: 5
  checkpoint_steps: 0
```

`checkpoint_epochs` accepts 1–1,000,000. The trainer still evaluates every
epoch and keeps the best weights in memory. It saves at multiples of the
interval, at any enabled step boundary, on a graceful pause and at the
end of training, including early stopping. Coincident triggers save once.
An abrupt exit can require replaying four more epochs in this example.
See [checkpoint files and recovery](training.md#checkpoint-files-and-recovery).

In the [paired benchmark](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/bench_atlas/cycles/checkpoints-scores.md),
saving every five epochs cut median paired fit wall time by 70.7% on Breast
Cancer and 68.3% on grouped Concrete. Each pair selected the same model. Try
it when saves take a large share of the run and the extra replay is acceptable.

In Rust, set `config.training.checkpoint_epochs = 5` and
`config.training.checkpoint_steps = 0`. Full `Training` struct literals
need `checkpoint_epochs: 1` to keep the default. Existing recipes and
saved runs that omit the field use 1.

## Limit the influence of large errors

**Huber loss** grows quadratically for small misses and linearly beyond
the threshold. For `task: regression`, set **one** of these under
`training`. Omit both for mean squared error.

| What you know | YAML | Meaning on Auto MPG |
| --- | --- | --- |
| How large a miss matters | `huber_cutoff: 3.0` | Always 3 mpg |
| How large a miss is relative to the training spread | `huber_delta: 0.5` | Half the fitted divisor |

If the divisor is 6 mpg, these settings agree. With either one, misses of
3 mpg and 30 mpg in the same direction have the same loss slope. If the
divisor doubles, only the **cutoff** setting keeps the transition at 3 mpg.

In Rust set `config.training.huber_cutoff = Some(3.0)` or
`config.training.huber_delta = Some(0.5)`. In TOML use `=` under
`[training]`. When creating a recipe, pass `--huber-cutoff 3` or
`--huber-delta 0.5` to `cargo tabrivet init`.

`check`, `train` and `resume` report both `huber.cutoff` and `huber.delta`.
The cutoff must be finite and positive. The delta, whether supplied or
calculated as `cutoff / divisor`, must be in `[0.000001, 1000000]`.
Check the fitted value before [tuning on paired seeds](tuning.md#compare-regression-losses).
Validation chooses the lowest RMSE ↓. `clip_norm` acts later, on the
combined parameter gradients for the whole batch.

[Move the error slider](robust.md#how-much-can-one-mistake-matter) to see
how the slopes differ and how to convert δ into the units of your labels.

## Choose a target scale

For `task: regression`, TabRivet trains on `(label − center) / divisor`.
It learns both numbers from training rows and converts predictions back to
your units. Input scaling is independent of this choice.

| `schema.target_scaling` | Center | Divisor |
| --- | --- | --- |
| `standard` (default) | Mean | Population standard deviation |
| `robust` | Median | Middle 50% span `(Q3 − Q1) / 1.3489795` |

The constant makes the two divisors comparable for normally distributed
labels. A zero spread uses **1**, even when the middle half is flat but
the tails vary. Check that fallback before choosing a Huber threshold.
Neither mode removes or clips labels.

Try this from the repository root:

```sh
cargo tabrivet init examples/abalone/shells.yaml --target rings --infer --target-scaling robust
cargo tabrivet check examples/abalone/shells.yaml
```

Look for `target_quartiles`: Q1 **8**, median **10**, Q3 **11**. The
divisor is **2.224 rings**. At δ 0.25 the slope levels off at a miss of
**0.556 rings**. In Rust set `config.schema.target_scaling =
tabrivet::TargetScaling::Robust`. In an existing recipe add
`target_scaling: robust` under `schema`. This works with MSE or Huber.

In a saved model, `profile.target.mean` stores the center and
`profile.target.std` stores the divisor for either mode. `check --from`,
`train --from` and `resume` reuse the original transform. Start a fresh
run to [compare modes](tuning.md#compare-target-scales).

## Regularization and optimization

AdamW shrinks all weights and biases by a factor of `1 − learning_rate ×
weight_decay` at each step. The default decay is `0.01`; zero turns it off.
Early stopping keeps the best validation epoch. Rare-category pooling
(`schema.min_frequency`) also limits what the model can memorize.

Here is a **classifier** experiment. Replace the `training` section of a
copy of `examples/cars/classifier.yaml` in the same folder:

```yaml
training:
  epochs: 40
  batch_size: 128
  patience: 6
  threads: 2
  weight_decay: 0.01
  dropout: 0.1
  label_smoothing: 0.02
  clip_norm: 1.0
  learning_rate: 0.003
  warmup_steps: 9
  cosine_steps: 270
  min_learning_rate: 0.0003
```

- **Dropout** randomly zeros a fraction of hidden activations during
  training and rescales the rest. The allowed range is 0–0.9. Prediction,
  embeddings and validation always use the full network.
- **Label smoothing** mixes the label with a uniform distribution over all
  classes. With two classes, `0.02` turns `[0, 1]` into `[0.01, 0.99]`.
  Choose a fraction from 0 up to but excluding 1. Omit it for other tasks.
  Validation still uses the original labels.
- **Class weights** change training only. Supply one value from `0.000001`
  to `1000000` per class, in ID order. For example, `[1, 1, 3]` gives
  class 2 three times the weight of either other class. Each row’s original
  label sets its weight, even with smoothing. Divide the weighted loss by
  the sum of weights across the whole batch. This has no effect in a
  single-class batch. Weights can change probability estimates; compare
  [precision, recall and Brier score](classification.md) before using them.
  To change decisions after training, [fit a threshold](decisions.md).
- **Row weights** use a separate training CSV field. Set `weight_column`
  to its name. Use zero or `0.000001` to `1000000`, with at least one
  positive value. Multiply by any class weights before dividing by the
  batch total. A batch of zeros skips the optimizer step. Preprocessing
  and validation give all rows equal weight. [Try the calculator](row-weights.md#change-one-weight).
- **Gradient clipping** is an optimization safeguard. `clip_norm` caps the
  global L2 norm before AdamW. Omit it to disable clipping.
- **Learning rate** rises linearly to `0.003` at update 9, then follows a
  cosine curve down to `0.0003` at update 279 and stays there. Without
  warmup the first update uses the peak. A positive `cosine_steps` enables
  decay; its optional floor defaults to 10% of the peak. Both lengths
  count optimizer updates, one per batch or ranking query.

The log records the rate of the last update at each checkpoint and epoch.
`resume` preserves the schedule and dropout sequence even if you extend
the epoch limit. `train --from` starts a new schedule and optimizer.

## Local limits

Currently the CLI accepts 1–1,024 total features, up to 4,096 CSV fields
and 1 MiB of decoded data per record. Feature names are trimmed and limited
to 256 bytes. Models support 1–1,024 hidden units, 0–8 residual blocks and up
to two million parameters, including all input factors and output layers.
`shared_members` accepts 1–32; values above 1 require native CPU point
regression, binary or multiclass. Configuration validation checks the shuffle and
activation sizes before starting training. The [scaling notes](scale.md)
explain what contributes to process memory. Exact vocabularies together accept
4,096 distinct levels and 256 KiB of text **before** pooling. The model
retains those strings. [Hash buckets](#bound-a-large-category) have a separate
budget. Use at most 256 UTF-8 bytes per trimmed value, with no control
characters. `check` validates the dense input size again after fitting.
