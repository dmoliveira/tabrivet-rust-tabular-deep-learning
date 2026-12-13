# Local comparison protocol

Always include **XGBoost with boosted decision trees** (`booster="gbtree"`)
in TabRivet model comparisons, including classification, regression and
ranking. Use the same input features, splits, seeds and scoring metrics.
Report both results side by side and disclose training budgets. CatBoost,
LightGBM and other baselines can be added alongside XGBoost.

Always include **warm p50, p95 and p99 per request**, rows per second
and model size. For deployment comparisons, include load time, time to
first prediction, peak process memory and the quality scores of the timed
models. State the hardware, thread budget, caller count and batch sizes.

## Run the comparison

Use `cargo run --locked --no-default-features --example verify` to
recompute the published summaries in Rust. To measure your own trained
model on a local CSV, use [`tabrivet benchmark`](../docs/predict.md#in-process-latency).

### External reference environment

The separate live comparison against third-party tree libraries needs uv
and a little-endian Mac or Linux machine. The historical LibTorch comparison
(`make compare` or `make compare-quick`) also needs `make bootstrap-torch`
and a [C++20 training toolchain](../docs/install.md).
The benchmark-only XGBoost worker compiles in C++17 mode. The benchmark
downloads the pinned Python reference packages, verifies an XGBoost
3.4.1 header against its SHA-256 and prepares Bike Sharing. Python drives
the optional benchmarks. TabRivet training and prediction work without it.

| Command | Work performed |
| --- | --- |
| `make compare` | LibTorch, standalone Rust and XGBoost validation quality, three timing trials per seed and batch sizes 1, 32 and 512 |
| `make compare-quick` | Same fits, one trial of 10,000 single-row requests per seed |
| `make compare-quality` | Validation scores without the timing workers |
| `make compare-memory PAIRS=…` | Standalone Rust and XGBoost inference under a 64 MiB Linux limit |
| `make test-bench` | Tests for percentiles, throughput, pairing, predictions and report calculations |
| `make verify-bench` | Verify both generations of checked-in process records and the Linux container results in Rust |

Open `report.html` in the new `runs/compare.*/` directory. It works offline.
The run also saves the following evidence locally.

| File | Contents |
| --- | --- |
| `iris.csv`, `bike.jsonl` | Each seed's validation metrics, including the optional Bike Sharing competitors |
| `pairs/` | Selected artifacts, float32 inputs and reference outputs for all nine pairs |
| `manifest.json` | Platform, toolchain, clock resolution, trial settings, hashes, selected epochs and rounds |
| `samples.jsonl.gz` | Every timed request in nanoseconds, in call order, grouped by process |
| `timings.csv` | One row per process with latency, throughput, model bytes, RSS and largest prediction difference |
| `summary.csv` | Median of each per-process statistic plus the lowest and highest process p99 |

Run `python3 benchmarks/verify.py runs/compare.EXAMPLE` with the actual
run directory to recompute every percentile and throughput from the raw
samples. The repository keeps compact process records and summaries.
Keep raw samples, inputs and model files in your local run directory.

### Iterate with fixed inputs

To compare a candidate with earlier Rust code, use `make response` on the
earlier revision and copy `target/release/examples/response` to a trusted
local path outside the build tree. Keep its native libraries available.
After the change, use `make compare PREVIOUS_RESPONSE=/path/to/old-response`.
The previous worker is optional. XGBoost is always included.

To rerun without retraining, point `PAIRS` at the `pairs/` directory from a
previous fit. Both commands skip dataset preparation, check the saved
files against their hashes and reuse the original validation scores.
Keep that directory for future comparisons. Use only trusted local
models, manifests and executables.

```sh
make compare-quick PAIRS=runs/compare.EXAMPLE/pairs
make compare PAIRS=runs/compare.EXAMPLE/pairs PREVIOUS_RESPONSE=/path/to/old-response
```

For custom trial counts and batch sizes, invoke the script directly.

```sh
make response
uv run --python 3.12 benchmarks/paired_latency.py --standalone \
  --reuse runs/compare.EXAMPLE/pairs --trials 3 \
  --batches 1x20000 32x5000 512x2000
```

Each size is written as rows per call followed by `x` and timed calls.
You can add `--previous /path/to/old-response` and `--output NEW_DIRECTORY`.
Record the two Git revisions separately. The manifest identifies the
actual worker files by hash. Reuse a frozen pair to measure inference
changes. Retrain to assess changes to learning or model selection.

### What the clock covers

- Each worker runs in a fresh process per task, seed, model, batch size
  and trial. Rotate the starting model across the runs. Use one CPU
  thread and one caller issuing requests without overlap. Close other
  heavy workloads and compare several trials on the same machine.
- Both workers receive the same validation features in the same order.
  Each call advances by one batch. The sequence wraps for requests that
  cross the end of the validation rows, including batches larger than Iris.
  No held-out labels are used for timing.
- The Rust worker uses `Predictor::predict` or `predict_batch`. The default
  build includes its fitted normalization, missing indicators and decoding.
  Standalone uses the same weights with the pure Rust CPU kernel. The
  XGBoost worker calls the [native dense C API](https://xgboost.readthedocs.io/en/stable/c.html)
  on the [selected tree rounds](https://xgboost.readthedocs.io/en/stable/prediction.html).
  Both return owned predictions, including class IDs and probabilities.
  Input buffers and native array descriptors are ready before each clock.
- Loading measures model construction after process startup. First
  prediction measures the first call at the specified batch size.
  Both are separate from 50 warmups and the measured loop. Filesystem
  caches are left intact. No process-launch, CSV parsing, serialization,
  HTTP, queueing or network time enters the prediction percentiles.
- Sort nanosecond samples per process and take the one-based rank
  `ceil(p × calls)`. Also report mean, p90, maximum and p99.9 when at
  least 10,000 calls were measured. Throughput uses the whole timed loop,
  including clock reads, loop overhead and releasing outputs. Peak RSS
  includes runtime libraries, buffers and validation. It comes from
  `/usr/bin/time -l` on macOS or GNU `time -v` on Linux if installed.
- After timing, verify every validation prediction at that batch size
  against the Rust CSV or XGBoost estimator result. Reject a changed
  class, non-finite result or absolute difference above 0.000002 in
  probabilities or 0.001 rentals. The tolerances allow float32 reductions
  in a different order. Do not publish a comparison that fails this check.

[Measured latency, memory and interpretation](../docs/latency.md)

## Iris classification

```sh
make release
uv run --python 3.12 benchmarks/iris_reference.py
```

The default run scores validation data. Add `--include-test` to reproduce
the held-out scores once the recipes are fixed. Both models use the same
four measurements and the 90/30/30 training, validation and test split.
Neither label is an input. Use seeds 7, 41 and 42, including the original
example seed. Choose the best epoch or round by validation log loss.
TabRivet keeps the example settings of up to 50 epochs with patience 8.
XGBoost uses up to 2,000 rounds, learning rate 0.05 and patience 50.
Score both probability matrices with the same log loss, accuracy and macro
F1 functions. Each fit uses one CPU thread. The output is CSV.

## Bike Sharing regression

Freeze these settings before asking for test scores. This optional Python
script runs the competitors and calls the Rust CLI as a separate process.
Python is unnecessary for TabRivet training, inference and its required tests.

```sh
make bootstrap
make bike
uv run --python 3.12 benchmarks/bike_reference.py
```

Use the 13,003 training records and 2,208 validation records prepared by
`examples/bike.rs`. Run each estimator with seeds 7, 41 and 2026 on the same
61 input features, on CPU with one compute thread. All select by validation
RMSE. Each tree library has a ceiling of 2,000 rounds, learning rate 0.05
and early stopping after 50 rounds without improvement. Use its own remaining
defaults. TabRivet uses the checked-in 64-wide, one-block recipe with up to
80 epochs and patience 10. It standardizes columns from the training data
and adds a missing flag for each feature. Report each seed and median RMSE
and MAE on the original rental counts.

Once the settings are fixed, add `--include-test` to also score the final
2,168 rows. No estimator sees those labels during fitting. Treat this result
as one historical test period, not a tuning objective. Further tuning calls
for new validation windows or a different independent benchmark. This protocol
does not equalize training time or perform a hyperparameter sweep.

[Source, attribution and splits](../docs/evaluation.md)

## Native checks

- [Default Rust engine](results/native-response-2026-12-13.json): the
  [162 process records](results/native-response-2026-12-13.csv) and
  [summary](results/native-response-2026-12-13-summary.csv) used the
  native release CLI and `response` worker built with default features.
  The external driver used the three-trial settings above with two workers
  (omit `--standalone`). The recorded engine labels describe the Rust build.
  The remaining December 13 comparisons below used LibTorch for training.
- [Iris scores](results/iris-2026-12-13.csv) pair both classifiers with
  XGBoost by task, seed and split.
- [Bike Sharing scores](results/bike-2026-12-13.csv) cover every seed,
  model, validation window and test window used above.
- [Paired inference timings](results/response-2026-12-13.csv) contain every
  process. See the [summary](results/response-2026-12-13-summary.csv) and
  [run manifest](results/response-2026-12-13.json).
- [Earlier synthetic measurements](results/inference-2026-12-13.csv) used
  generated inputs and a single model. They are archived separately.

## Low-memory inference

On x86-64 Linux with Docker and cgroup v2, use the frozen pairs from
`make compare` or `make compare-quick`. Substitute the actual directory.

```sh
make compare-memory PAIRS=runs/compare.EXAMPLE/pairs
```

This builds the two inference workers outside the memory limit. Each
worker loads one Bike Sharing model in a fresh container with one CPU,
64 MiB of memory, no swap, read-only mounts and no networking. After 50
warmups it makes 2,000 calls of 512 rows each, cycling through the same
2,208 validation rows. It also checks every prediction against the saved
reference. The JSON includes model and input hashes, peak cgroup memory
and memory events. Cgroup memory can include the shell and cached file
pages, so compare it separately from process RSS.

The [recorded run](results/limited-inference-2026-12-13.json) used
Linux x86-64 emulation on Apple Silicon. For this setup,
`LINUX_WORKERS=/path/to/workers` supplies prebuilt Linux binaries
`response` and `trees` plus the pinned wheel's `xgboost/lib/libxgboost.so.3`
and `xgboost.libs/` in that directory. Use trusted local builds only.

## Low-memory training

On x86-64 Linux with Docker, cgroup v2 and a CPU build, run the following
from the checkout. The fixture and output directories must be new. The
build and fixture generation run outside the memory cap.

```sh
make bootstrap
make build
cargo run --release --locked --example scale -- data/limited --rows 10000000
mkdir -p runs
sh benchmarks/limited.sh data/limited runs/limited
```

The script mounts the binary, native libraries and input directory read-only
in a pinned Linux environment. It runs without container networking or swap,
with one CPU and 256 MiB of memory. It compares the verified headers and
content hashes of both the final checkpoint and the best model. Read
`peak-bytes.txt` and `memory-events.txt` alongside the reports. The script
uses a debug build by default. Set `TABRIVET_LINUX_BIN` and `LIBTORCH`
to supply a different matching x86-64 Linux executable and runtime.
See the [recorded result](results/limited-2026-12-13.json).

## Generated training workloads

Run `make replay` to compare one continuous run with a paused run on one
million rows. `make replay ROWS=1000000000` exercises the same code at one
billion rows and needs over 31 GB of free disk. Each command keeps its
inputs and outputs in a new `runs/replay.*/` directory.

[Recorded runs](results/scale-2026-12-13.csv) include multiple revisions of
the native trainer on the same Mac. Use the revision column when comparing
results. See [the scaling chapter](../docs/scale.md) for hardware and limits.

| Field | Meaning |
| --- | --- |
| `mode` | A single process or a pause followed by a separate resume process |
| `wall_s` | Sum of measured process wall times, including preflight, excluding fixture creation and time between processes |
| `training_s` | Sum of the CLI training intervals, including validation and saves, excluding initial data checks |
| `max_rss_bytes` | Largest per-process peak RSS from macOS `/usr/bin/time -l` |
| `pause_*`, `rows_at_pause` | First invocation in a resumed trial. Blank for a continuous run. |
| `last_process_*` | The only process in a continuous run or the resume process in a split run |
| `train_sha256`, `validation_sha256` | SHA-256 of each exact CSV file |
| `*_content_sha256` | Verified state digest from `tabrivet inspect`, independent of container metadata key order |

For a direct single-process measurement, run the standalone command from
the scaling chapter under the platform timer. Use identical build options,
training seed, thread count, data and backend to test exact replay.
