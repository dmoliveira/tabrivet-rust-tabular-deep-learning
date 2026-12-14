# Reproducible CPU comparisons

[Benchmark charts](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/evaluation.html) · [Interactive timings](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/latency.html) · [Metric definitions](../docs/metrics.md)

**↓ Lower is better** for error, latency and memory. **↑ Higher is better**
for accuracy, F1 and throughput. Compare only the same task, data split and
batch size.

## Reproduce a report

All benchmark commands and workers are Rust programs. From the repository
root, start with the offline Iris example:

```sh
cargo xtask verify
cargo xtask compare --task binary
```

`verify` checks the published process records, summaries, chart files and historical
container results. `compare` fits TabRivet, checks predictions and creates
a new `runs/compare.*/` directory. Open its `report.html` offline. Without
`--xgboost`, the quality chart and table label the archived XGBoost scores
from `native-response-2026-12-13`. Only locally timed workers appear on
the latency chart. Validation inputs must match the archived SHA-256.

## Live XGBoost

For a model comparison always include the official **XGBoost gbtree**
baseline. Supply its 3.4.1 shared library (`libxgboost.so`,
`libxgboost.dylib` or `xgboost.dll`) and make its runtime dependencies
available to the loader. The optional `xgb` Rust binding needs libclang
at build time. Only the separate `trees` worker loads that library.
Replace `PATH` with the library filename.

```sh
cargo xtask compare --xgboost PATH --trials 3 --batches 1x20000 32x5000 512x2000
cargo xtask verify runs/compare.EXAMPLE
```

The first run prepares and verifies [Bike Sharing](../docs/evaluation.md)
unless you select `--task binary` or `--task multiclass`. Use
`--task regression` for Bike alone. Run on a quiet host and record the
CPU (`--cpu "Apple M5 Pro"`), OS, toolchain and revision. The driver
checks the runtime version, hashes the library, rotates the worker order
and checks the raw samples before producing an interactive report.

| Option | Use |
| --- | --- |
| `--quality-only` | Select and score models without timing. |
| `--include-test` | Also score the reserved split after selection. Requires fresh fits with `--xgboost`. |
| `--reuse runs/compare.EXAMPLE/pairs` | Validate and reuse frozen inputs, models and references. Use pairs fitted with `--xgboost` for live comparisons. |
| `--standalone` | Time the inference-only build on the same model. |
| `--previous PATH` | Also time a previous Rust `response` executable saved outside the build tree. |
| `--batches 1x10000 32x5000` | Pass rows per call × timed calls. Use 1–1024 rows and 1,000–1,000,000 calls. |
| `--output NEW_DIRECTORY` | Keep all results in a named fresh directory. |

For the held-out quality comparison, train fresh models and omit timings:

```sh
cargo xtask compare --xgboost PATH --quality-only --include-test
```

The report shows test and validation separately. For each metric, read
the median of three seeds, then check the range below it. The **same**
Iris accuracy can hide different log loss because the probability assigned
to a true label matters even when both models guess correctly.

For example, build an earlier `response` with `cargo build --locked
--release --example response`, save that executable and record its revision.
After a change, run:

```sh
cargo xtask compare --xgboost PATH --reuse runs/compare.EXAMPLE/pairs --previous /path/to/old-response
```

Reuse is for inference changes. Retrain to compare learning or selection.
Use trusted workers and fixtures. The reader accepts the original NPY v1
float64 references from the December runs as well as new CSV and JSON files.

## Read the evidence

| File | Contents |
| --- | --- |
| `pairs/` | Per-seed weights, validation inputs, labels, reference outputs and hashes for fresh fits. |
| `manifest.json` | Hardware label, toolchain, versions, worker hashes, selected epochs or rounds, scores and trial settings. |
| `samples.jsonl.gz` | Every timed request in nanoseconds, in call order, grouped by process. |
| `timings.csv` | One row per process, model size, RSS and largest prediction difference. |
| `summary.csv` | Median of each per-process statistic and the observed p99 range. |

The last three files are for timing runs. `cargo xtask verify DIRECTORY`
recomputes the results from compressed samples and checks the complete
task × seed × trial × batch × worker matrix. Keep raw runs outside Git.

### Selection and quality

Both models see the same feature order and validation rows. Use one CPU
thread per fit. Tree settings: CPU histogram gbtree, learning rate 0.05,
up to 2,000 rounds, patience 50. Slice off the patience rounds before
saving. Use validation loss for selection, then compute both models'
metrics with the same Rust functions. The budgets differ.

| Dataset | Splits and seeds | Recipe |
| --- | --- | --- |
| Iris | 90 train, 30 validation, 30 test. Seeds 7, 41, 42. | Binary and multiclass, four measurements. Up to 50 epochs, patience 8. Log loss, accuracy, macro F1. |
| Bike Sharing | 13,003 train, 2,208 validation, 2,168 test. Seeds 7, 41, 2026. | Chronological, 61 inputs, width 64, one block. Up to 80 epochs, patience 10. RMSE and MAE in rentals per hour. |

See [splits and attribution](../docs/evaluation.md). Never use the held-out
test as a tuning objective. For rankings, use identical query groups.

### Timing

- Run one fresh process for each model, seed, batch size and trial. One
  caller advances by a full request and wraps around validation rows.
  Measure model loading and the first call separately, then warm up 50 times.
- Time owned predictions, including normalization and decoding for TabRivet.
  The Rust XGBoost binding builds a fresh `DMatrix` for each call to avoid
  caching predictions. This differs from the earlier native dense API.
  No CSV parsing, process startup, networking or serialization enters
  warm latency. Peak RSS on macOS and Linux uses `getrusage` on one child.
- Report warm p50, p95 and p99, throughput, memory, model size and quality.
  Percentiles use nearest rank `ceil(p × calls)` per process; p99.9 needs at
  least 10,000 samples. Throughput includes the entire loop, including
  releasing results. Give each process equal weight.
- After timing, check every validation row at the actual batch size. Reject
  changed classes, non-finite scores and differences above 0.000002 in
  probability or 0.001 rentals. Run `cargo test -p xtask compare::` for
  statistics and output checks.

## Large inputs and Linux memory limits

```sh
cargo xtask replay --rows 1000000 --threads 4 --width 128
cargo xtask replay --rows 10000000 --cgroup DIR
cargo xtask compare --task regression --xgboost PATH --batches 512x2000 --cgroup DIR
```

`replay` generates data, trains continuously, pauses and resumes a second
run, then verifies both state digests and validation metrics. Allow over
31 GB of space for a billion rows. See [scaling](../docs/scale.md).

The optional `--cgroup` requires an **already delegated Linux cgroup v2
directory** under `/sys/fs/cgroup` with CPU and memory controllers enabled.
It creates a fresh child scope per measured process, sets one CPU, disables
swap and checks the kernel limits. Training gets 256 MiB; inference gets
64 MiB. Build, fitting for comparison and fixture generation stay outside
the cap. The Rust supervisor joins the scope before launching the worker.
Check `*.time.json` or `timings.csv` for peak bytes and memory events.
Cgroup accounting includes file cache and differs from process RSS.

## Published records

The [native test and validation comparison](results/native-quality-2026-12-14.json)
at `c58dc89` used the Rust CPU trainer and live XGBoost. The archived
manifest adds the date, revision and protocol to the run output. `pairs[].quality`
is validation, `pairs[].test` is the reserved test. They use the selected
epoch or round listed for each model in that pair.
An independent refit on the same machine reproduced all nine pairs’
scores and predictions. For SafeTensors compare `content_sha256` from
`cargo tabrivet inspect PATH` across fits: metadata key order can change
the file hash without changing the model.

<p align="center">
  <img src="../docs/assets/benchmark-bike.svg" alt="Bike Sharing test RMSE: 71.03 vs 83.63 rentals per hour. MAE: 49.03 vs 58.24. TabRivet first.">
  <img src="../docs/assets/benchmark-iris.svg" alt="Iris test log loss, TabRivet vs XGBoost: binary 0.1440 vs 0.2154, multiclass 0.1400 vs 0.2634.">
</p>

The [native Rust timing run](results/native-response-2026-12-13.json) and
[earlier LibTorch run](results/response-2026-12-13.json) used XGBoost's
direct dense API. Compare their [interactive charts](../docs/latency.md)
within each run. Historical [Iris](results/iris-2026-12-13.csv) and
[Bike](results/bike-2026-12-13.csv) test tables used LibTorch. The latter
also includes CatBoost and LightGBM. Historical Linux measurements used
Docker under x86-64 emulation on Apple Silicon for
[inference](results/limited-inference-2026-12-13.json) and
[training](results/limited-2026-12-13.json).

`cargo xtask charts --write` renders the six benchmark SVGs from the
quality manifest, [native timing summary](results/native-response-2026-12-13-summary.csv)
and [training replay CSV](results/native-replay.csv). `cargo xtask charts`
checks them without writing. Both run offline. Every panel starts at zero
and uses one linear scale. The [tuning plot](../docs/tuning.md) is a separate
experiment.
