# Train, resume and fine-tune

## Choose the right operation

| Intent | Command | State reused |
| --- | --- | --- |
| Start an independent trial | `tabrivet train config.toml --run runs/a` | Nothing |
| [Compare settings](tuning.md) | `tabrivet tune config.toml --grid grid.yaml --run runs/search` | Same split and seed list, fresh weights per fit |
| Recover the same experiment | `tabrivet resume runs/a` | Weights, AdamW moments, cursor, early stopping and best weights |
| Increase a completed epoch limit | `tabrivet resume runs/a --epochs 60` | Same state, higher total epoch limit |
| Adapt to new examples | `tabrivet train new.toml --from runs/a/best.safetensors --run runs/b` | Weights and preprocessing, new optimizer and counters |

The warm-start configuration needs the same model shape and schema, including
category settings, group and quantile. Run
`tabrivet check new.toml --from runs/a/best.safetensors` before adapting.
This checks the new splits with the original scales, categories and class
IDs. An entire numeric column can be missing in the new window and some
classes can be absent. New category names follow the unseen-value rule.
Choose a lower learning rate if the model
already fits well. If the distribution changes substantially, compare a fresh
fit with a warm start on the new validation window.

## How much improvement counts?

By default, every new low in the validation score saves a new
`best.safetensors` and resets the wait for another improvement.
If a tiny change is worth less than another pass through the data, set
**`min_delta`** in `training`. The first epoch always qualifies. Later
epochs must beat the **selected** score by **more than** that margin.

For example, suppose errors are measured in minutes. Try this inside a
regression recipe:

```yaml
training:
  patience: 3
  min_delta: 1.0
```

| Epoch | Validation RMSE ↓ | Selected epoch | Wait | Why |
| ---: | ---: | ---: | ---: | --- |
| 1 | 5.0 | 1 | 0 | First score |
| 2 | 4.5 | 1 | 1 | Half a minute better |
| 3 | 4.0 | 1 | 2 | Exactly one minute is a tie at the boundary |
| 4 | 3.5 | 4 | 0 | The gain since epoch 1 is now 1.5 minutes |
| 5 | 3.0 | 4 | 1 | Compare with 3.5 now |

With `patience: 2`, training would have stopped at epoch 3 with epoch
1 selected. With `patience: 0`, it runs to the epoch limit and still
uses the margin for selection. In `metrics.jsonl`, `improved: true`
means a checkpoint qualified. The final report’s `last` can have a
lower score than `best`.

The exact test is `new_score < selected_score - min_delta` in `f64`.
Use a finite, nonnegative margin in the score’s units:

| Task | Selection score ↓ |
| --- | --- |
| Regression, including Huber | RMSE in original target units |
| Counts | Mean Poisson deviance |
| Quantiles | Pinball loss |
| Binary or multiclass | Log loss |
| Ranking | 1 − NDCG@10, so `0.01` asks for more than one percentage point of gain |

For binary classification, `training.selection_metric: roc_auc` maximizes
validation ROC AUC. Both labels must occur in validation. Selection and
replay minimize `1 - roc_auc`; `min_delta: 0.01` requires a gain of more
than one percentage point. The report includes `best.roc_auc` and
`last_roc_auc`, and epoch events include raw `roc_auc`. Log loss remains
available and the training objective stays the same. Each epoch sorts
exact validation scores with half credit for ties. Above 1,048,576 rows
the 8 MiB buffer spills to temporary disk. Default training skips the sort.
The recipe and checkpoint must agree on this setting when resuming.

In Rust set `config.training.min_delta` before calling `train::train`,
`fit` or `cross_validate`. The margin changes which weights you keep
and when you stop. It does not change the gradient. Resume uses the
saved setting and wait count. To change either the margin or patience,
start a new run.

To try another setting first, [replay a saved log](stopping.md#replay-a-saved-run)
with `preview-stopping`. To train both policies, try the
[six-fit restaurant comparison](tuning.md#compare-stopping-rules).

### Measure validation costs

Build the synthetic probes once and run each workload in a fresh process:

```sh
cargo build --locked --release --example diagnostic_cost
target/release/examples/diagnostic_cost validation 131072
target/release/examples/diagnostic_cost sort 1048576
target/release/examples/diagnostic_cost sort 1048577
target/release/examples/diagnostic_cost multiclass 32768
```

`validation` times log loss and the full binary report used for AUC
selection on the same rows and checks that their ordinary metrics agree.
`sort` separates ingestion (including any spill) from the final sort and
merge. At 1,048,576 rows all keys fit in memory. One extra row writes a
single 8 MiB temporary run. `multiclass` compares scoring 256 classes
with and without curves for three selected columns. Paired timings
alternate execution order after one warm-up pair.

### What did balancing and sharing cost?

These synthetic measurements used a release build on a busy Apple M5 Pro.
Each entry gives the median of five alternating pairs after one warm-up
pair. Peak RSS includes the whole process. Repeating one split measures
timing variation; it tells us little about other datasets.

**Planning folds from counts.** With five folds and seed 42, the first
13% of groups had one positive and one negative. Each remaining group
had two negatives. The gap is the difference between the largest and
smallest validation positive counts. No training rows were materialized.

| Groups / rows | Policy | Gap | Time ms (range) | Peak MiB |
| --- | --- | ---: | ---: | ---: |
| 500 / 1,000 | Rows | 6 | 0.136 (0.119–0.829) | 1.98 |
| 500 / 1,000 | Classes | 0 | 0.145 (0.133–1.586) | 1.98 |
| 65,536 / 131,072 | Rows | 63 | 40.1 (30.7–97.2) | 11.64 |
| 65,536 / 131,072 | Classes | 2 | 43.4 (30.8–109.8) | 12.72 |

**Fitting three binary outcomes.** We kept both rows for each sensor
together, with 16,384 training and 4,096 validation rows. Of those
validation rows, 4,096 had week-2 labels, 3,093 had week-5 labels and
2,059 had week-9 labels. Each fit used four epochs, seed 42, one thread,
width 32, one block and batches of 256. The shared model selected epoch
2 on week 5. The separate models selected epochs 4, 3 and 4 respectively.

| Fits | Time ms (range) | Peak MiB | Week 2 loss ↓ | Week 5 loss ↓ | Week 9 loss ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Three sequential | 739 (679–1,284) | 10.84 | .34544 | .45819 | .42771 |
| One shared | 315 (259–336) | 10.98 | .34603 | .45724 | .42878 |

Time includes feature fitting through model export. For sequential fits
we summed times and took the largest process peak in each trial. Sharing
saved time here. The primary loss fell slightly; both auxiliary losses
rose slightly. See the [measurements and reproduction commands](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/pull/27#issuecomment-8136483008).

## Nonnegative amounts

Set `schema.target_transform: log1p` for point regression. Supply original
amounts, including zero, in every CSV. TabRivet applies `ln_1p` before
fitting either standard or robust scaling on training rows. Training,
validation RMSE, stopping and `min_delta` use unscaled log units for
comparisons. The network learns on the affine-scaled labels. Both Huber
settings are rejected because an amount cutoff changes with the level.

Serving, `evaluate`, weighted scores and outer fold metrics use amount
units. Shared and independent ensemble members are averaged in unscaled
log units before one `exp_m1`. For your own ensemble, request
`predict_log1p_batch` and apply `TargetTransform::Log1p.inverse(mean)?`.
Zero represents zero amount. A negative inverse or overflow returns an
error; predictions are never clipped. Interval calibration currently
requires identity units. The transform is saved in the model schema and
checked on warm starts and resume.

## Known starting values

For a meter reading, set `schema.target: end` and
`schema.offset_column: start`. The starting reading must be known when
making the prediction. Supply it on every row of training, validation and
prediction CSVs. Keep it separate from features, target and weight columns.
Only point regression with the identity transform supports offsets.

TabRivet subtracts `start` from `end` in `f64` before packing the correction
as `f32` and fitting its training scale. Shuffling moves the correction with
its features. After unscaling and averaging, TabRivet adds the starting
reading once. Validation, `min_delta`, exported predictions and evaluation
use final readings, including the original target variation for R².

Use `Predictor::predict_with_offset(row, start)` for one reading. Both
`Predictor` and `Ensemble` accept `predict_with_offsets(&[(row, start), ...])`.
For one shared member use `predict_member_with_offsets(member, rows)`.
CSV inference automatically reads the saved column. In-memory prediction
methods without an offset argument reject these models. Interval calibration
is unavailable.

## Pausing work

Press **Ctrl+C** during training to request a checkpoint at the next batch
boundary. On Unix, SIGTERM also requests a pause. Give the process time to
finish the current update, any end-of-epoch validation and the checkpoint
write. For a repeatable budget add `--max-steps 100` to train or resume.
The number counts additional updates in the current process. During the
initial input check, interruption cancels the check. No optimizer step has
been taken. A hard process termination can lose the updates since the most
recent complete save.

With [row weights](row-weights.md), an all-zero batch advances the input
cursor. It counts toward `rows_this_invocation` and `skipped_zero_batches`,
but not `updates`, `--max-steps` or `checkpoint_steps`. The skip count
is cumulative and omitted from JSON when zero. An interrupt on a skipped
batch saves the cursor without logging a loss or learning rate. A skipped
last batch still ends the epoch and triggers validation. Changing the
column setting or a single weight in the file requires a new run.

The `--epochs` option sets a total limit and can only extend it. It preserves
early-stopping history. If patience was already exhausted, use a fresh
fine-tuning run to train further.

## Checkpoint files and recovery

For a fit inside a tuning search, use [`tune --resume`](tuning.md#finish-a-search-in-stages)
on the search directory. It checks the plan and continues with the right
trial and seed. Use `resume` for a standalone training run.

| File | Meaning |
| --- | --- |
| `config.toml` | Resolved settings and absolute local input paths, also for YAML experiments |
| `metrics.jsonl` | Structured start, checkpoint, epoch, resume and stop events |
| `latest.safetensors` | Current weights, optimizer moments, input hashes, cursor, best state and validation history |
| `previous.safetensors` | Prior committed training state, available after rotation |
| `best.safetensors` | Validation-selected inference bundle, available after the first checkpoint that includes a completed epoch |
| `run.lock` | Local writer lock, released by the operating system when the process exits |
| `tuning.json` | Search fits only: ties the current and fallback checkpoints to the planned trial and seed |
| `result.json` | Completed search fits only: selected metrics, epochs, input identities, time and best model hash |

The trainer writes temporary files in the run directory and replaces completed
files atomically. On resume it checks the cursor, update count, validation
scores, early stopping history and optimizer state. If the latest checkpoint
is unreadable, inconsistent or an inference bundle was put in its place,
it tries the previous generation and reports `recovered_previous`.
An incompatible config or changed input hash stops recovery. Copies on the same
disk do not protect against disk loss. Back up the complete paused run, the input
files and the toolchain version to a separate trusted location.

By default, each validation pass commits a checkpoint. With a [longer
interval](config.md#set-the-checkpoint-interval), `best.safetensors`
updates only when a checkpoint commits an improved model. For example,
if epoch 2 wins and epoch 5 is the next save, epoch 5 exports the weights
from epoch 2. Progress lines and `metrics.jsonl` still record every epoch.
`checkpointed` tells you which epoch boundaries wrote a checkpoint.
After a hard stop, use the saved cursor rather than the last log line.
`preview-stopping` rejects a log where recovery rolled back a logged epoch.

Use `tabrivet inspect runs/a/latest.safetensors` to verify a file and view
its progress. [Compare the best and latest weights](bundles.md#best-model-or-checkpoint)
before picking a file for deployment. Compare `content_sha256` across runs to check whether the
TabRivet header and all named tensor bytes match. SafeTensors may order its
metadata keys differently, so a whole-file checksum can differ. Protect
run directories. Absolute paths, feature names and statistics can reveal
information about the data.

## Reproducibility

For each epoch, the reader fills at most `batch_size × shuffle_batches`
rows in a [packed block](scale.md#size-a-shuffle-block), shuffles their
positions with a deterministic local generator, then expands one minibatch
at a time. A saved position describes the block's starting byte, starting
row and number of shuffled records consumed. Reopening a run seeks to that
block and reconstructs the same permutation. This is a bounded shuffle. It
cannot mix records from different blocks. [Rankers](ranking.md) shuffle
complete queries instead of rows. The next offset excludes any row read
ahead for the following query.

For ungrouped inputs, [preview the row IDs](packing.md#inspect-your-own-schedule)
for a physical batch with `check --preview-batch 1 --epoch 1`.
For ranking, `check --preview-query 1 --epoch 1` shows the
[whole query and ordered comparisons](rank-pairs.md#preview-your-own-query).

Exact replay tests hold engine, device, thread count, inputs and toolchain constant.
`--device cpu` or another explicit backend can move a resumed run. Expect
small floating-point differences across devices, thread counts or batch
shapes. See [PyTorch reproducibility guidance](https://docs.pytorch.org/docs/2.15/notes/randomness.html).

## Reading logs

Standard output contains the final JSON report. Progress goes to standard
error. Pass `--quiet` to silence routine progress. A checkpoint records the
most recent batch loss and the rate of rows processed since training began
in this process. Regression training loss uses normalized labels. Validation
RMSE and MAE use the original units. [Lower is better for both](metrics.md#numbers-and-counts).
The reported training interval excludes
input preflight. Use a process timer for end-to-end runtime.

`saves.checkpoints` and `saves.exports` count recovery checkpoints and
best model exports in this invocation's training loop. `saves.elapsed_seconds`
includes both writes and rotation of the previous checkpoint. It is part
of `elapsed_seconds`. Both clocks exclude initial setup and resume repairs.

To measure the scan separately, run `cargo tabrivet check` with the recipe
path. It reports `elapsed_seconds` for inspection and the process peak RAM.
For a new [robust target scale](config.md#choose-a-target-scale), it also
reports training quartiles and temporary disk bytes. A frozen `--from`
profile skips quartile fitting.

**Peak RAM ↓** appears in the progress lines and the final JSON:
`peak_rss_bytes` is the highest resident memory the process has used,
and `peak_rss_mib` is the same value in MiB. That includes the input
scan, model, optimizer, workers and checkpoint buffers. `metrics.jsonl`
records the byte count at checkpoints, completed epochs and stops.

Each CLI `resume` starts a new process. For a single job split across
processes, take the **largest** peak, not the sum. In a notebook or Rust
application, `report.memory` includes earlier work in the same process.
Use separate processes to [compare fits](evaluation.md#peak-ram).

If a hard stop interrupts a log write, resume preserves complete events and
repairs the last line. A `log_repaired` event records how many bytes of an
incomplete entry were discarded. The checkpoint determines where to resume.
After recovery from a previous generation, logs can show replayed updates.
