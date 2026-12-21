# HIGGS · full-scale CPU pilot

Frozen before scoring. Compare held-out signal ranking at three fixed budgets.
One fresh process per engine, sequential, seed 42, one compute thread, shared
host, no warm-up or repeats. No tuning or equal-compute claim. A faster run
with lower ROC-AUC is a tradeoff, not a matched-quality speedup.

Verify Bench Atlas UCI 280 `uci-280-csv-gz` bytes and SHA-256 against metadata.
Decode headerless rows once in file order. Require finite float32,
binary first column, clip all 28 predictors to [-8, 8], no other scaling.
First 10 million fit, next 500,000 validation, last 500,000 test. Preserve
the source split without deduplication; no event grouping information.

* TabRivet `matrix::classifier::Config`: two classes, ReLU 32, fan-in 28,
  online AdaGrad 0.03, one globally shuffled epoch, validation at epoch end.
  The [original worker](#observations) used CSR. The current pilot uses
  [dense rows](#compare-pilot-layouts). Both skip exact zeros in column order.
* XGBoost 3.4.1: CPU hist, binary logistic, depth 6, eta 0.1, up to 60
  rounds, patience 20 on validation logloss. QuantileDMatrix with training
  cuts for validation; test with best prefix via dense inplace prediction.
* sklearn MLP: ReLU (64, 32), Adam defaults, batch 512. One `partial_fit`
  per successive 100,000 fit rows, shuffle within blocks only. No selection.

Fit wall seconds cover `fit`, `train` (including validation where used) or
the partial-fit loop. Inference is one 500,000-row probability call on
prepared test inputs, rows divided by elapsed seconds. Rust `Instant` and
Python `perf_counter`; exclude imports, decoding, pipes, matrix preparation
(including XGBoost quantization) and scoring from both clocks. Worker peak
RSS in bytes includes input and preparation, excludes the coordinating
Python process; proc-memstat for Rust, getrusage for Python.

Check class-1 probabilities against the source labels: ROC-AUC ↑ (ties
half), accuracy ↑ at p ≥ 0.5 and mean natural log loss ↓ (float64 epsilon).
Cross-check sklearn against rank sums, counts and direct log likelihood.
Reject wrong counts, invalid scores, metric disagreements or RSS ≥ 10 GiB.

Replay from checkout with the release `atlas_higgs` executable, a local
Bench Atlas checkout with the pinned gzip, and Python with NumPy, pandas,
SciPy, sklearn and XGBoost:

```sh
mkdir -p runs
cargo build --release --locked --example atlas_higgs
python -B benchmarks/atlas_higgs/evaluate.py "${BENCH_ATLAS:-../BenchAtlas}" \
  target/release/examples/atlas_higgs --scratch-parent runs
```

Use an existing, private local scratch directory. The [bounded replay](memory.md)
decodes blocks of 100,000 rows. The pilot rewinds a temporary 1,276,000,000-byte
file for each worker. The original in-memory pilot below used a pipe. Both
handoffs sit outside the fit and inference clocks. The dense follow-up writes
its three CSVs directly from blocks, with no extra binary file.

To check the handoff before comparing results, use a full Git checkout
and a new scratch directory. This one-time check needs room in memory
for the original decoded table.

```sh
mkdir runs/higgs-check
git show 81a7af8:benchmarks/atlas_higgs/evaluate.py > runs/higgs-check/original.py
python -B benchmarks/atlas_higgs/check_decode.py "${BENCH_ATLAS:-../BenchAtlas}" \
  runs/higgs-check/original.py
```

## Reproduce the bounded comparison

[Full results and costs](memory-scores.md) · [Aggregate JSON](memory.json).
The dense job's highest group sample fell from **2,551 to 1,221 MiB**,
but it took **368 s** instead of **296 s**. The dense model and all
500,000 predictions matched. The three pilot workers reproduced the
original correct counts. Check the report without the data with
`python3 -B benchmarks/atlas_higgs/memory.py`.

Use the [pinned Python environment](../bench_atlas/README.md#rebuild-the-workers)
and the [full pass build](../bench_atlas/cycles/README.md#replay) at
`81a7af8` for the Rust workers. Set `ATLAS_BIN` to that release directory.
Run `memory.py` from this checkout with the bounded Python drivers
introduced before `82c5d54` and the original decoder extracted above.
`ATLAS_XGBOOST` must point to the library in the same
3.4.1 installation as the Python package. Run on a quiet macOS or Linux
host with at least 6 GiB free disk, using a new private output directory:

```sh
export PYTHONPATH="$PWD/runs/atlas/xgb${PYTHONPATH:+:$PYTHONPATH}"
"$PY" -B benchmarks/atlas_higgs/memory.py --collect runs/higgs-bounded \
  --original runs/higgs-check/original.py --atlas "$BENCH_ATLAS" \
  --previous runs/atlas/5e70b7e/target/release
python3 -B benchmarks/atlas_higgs/memory.py --input runs/higgs-bounded/memory.json
```

The collector runs the decoder check, pilot and dense fit in sequence,
sampling the process group against 4,608 MiB and reserving 1,024 MiB of
disk. It verifies the original split and the dense CSV, model and test
prediction digests. The pilot verifies metrics and counts without saving
individual predictions.

## Compare pilot layouts

The native pilot now reads dense rows directly. In [four alternating
pairs](layout-scores.md), median worker peak RSS fell from **2,411.53
to 1,338.09 MiB**. The models matched on all 994 parameters, both losses
and every test probability. Fit medians were 14.91 and 14.90 s; the
500,000-row calls took 123.48 and 123.91 ms. The [decision](layout.md)
was about worker memory. XGBoost and sklearn can still set the peak for
the three-engine job. The [four-epoch CSV model](#dense-follow-up) uses
a different trainer.

Run `python3 -B benchmarks/atlas_higgs/layout.py` to check the
[measurements](layout.json) and regenerate the tables in memory. For a
new comparison, use the [pinned environment](../bench_atlas/README.md#rebuild-the-workers),
Rust 1.100.1, the standard allocator and fresh private directories on
macOS arm64. The reference came from [pass 003](../bench_atlas/cycles/003.md).
The measured worker and collector used `40742e3` with the six files
below from `9254867`. The collector explicitly selects `--layout csr`
and `--layout dense`, independent of the no-argument default.

```sh
set -e
base="$PWD/runs/atlas"
ref="$base/higgs-reference"
src="$base/higgs-layout"
mkdir -m 700 "$ref" "$src"
git archive c52ed6f | tar -x -C "$ref"
git archive 40742e3 | tar -x -C "$src"
git archive 9254867 -- src/matrix/classifier.rs src/matrix/classifier/rows.rs \
  src/matrix/classifier/scoring.rs src/matrix/classifier/tests.rs \
  benchmarks/atlas_higgs/main.rs benchmarks/atlas_higgs/layout.py | tar -x -C "$src"
cargo build --locked --release -j1 --manifest-path "$ref/Cargo.toml" \
  --target-dir "$ref/target" --example atlas_higgs
cargo build --locked --release -j1 --manifest-path "$src/Cargo.toml" \
  --target-dir "$src/target" --example atlas_higgs
"$PY" -B "$src/benchmarks/atlas_higgs/layout.py" --atlas "$BENCH_ATLAS" \
  --reference "$ref/target/release/examples/atlas_higgs" \
  --worker "$src/target/release/examples/atlas_higgs" --collect "$base/higgs-pairs"
python3 -B benchmarks/atlas_higgs/layout.py --input "$base/higgs-pairs/layout.json"
```

Allow at least 3 GiB free beyond the builds. The collector checks the
gzip and the decoded scratch file, replays nine processes sequentially
and verifies the file again. Keep the output directory private. The
first launch stopped at preflight. Host pressure interrupted the second
during the test build (147.66 s, 1,005.69 MiB sampled peak). The third
passed 19 training tests, but the launcher counted two opt-in tests as
required. The fourth verified that result, passed 11 inference tests,
three doctests, Clippy and the CSV fixture, then collected all nine runs.

## Compare CSV writers

The [six preparations](format-scores.md) matched all 3,083,879,418 bytes
of the dense split. The Rust writer saved 61.3% of median preparation
time in paired trials. Capturing its output in Python missed the
[memory limit](format.md): the combined peak estimate rose by 610 MiB
against an allowance of 64 MiB. The full pass therefore uses pandas.

Check the archived decision with `python3 -B benchmarks/atlas_higgs/format_study.py`.
For a fresh comparison, use the [pinned Python environment](../bench_atlas/README.md#rebuild-the-workers),
the previous `5e70b7e` CLI and `ATLAS_BIN` pointing to the `82c5d54` release
with `tabrivet` and `examples/atlas_native`. Build the formatter separately.
Use a fresh private directory and at least 6 GiB of free disk.

```sh
cargo build --locked --release -j1 --example atlas_higgs
"$PY" -B benchmarks/atlas_higgs/format_study.py --atlas "$BENCH_ATLAS" \
  --worker target/release/examples/atlas_higgs --previous runs/atlas/5e70b7e/target/release \
  --collect runs/atlas/higgs-format
python3 -B benchmarks/atlas_higgs/format_study.py --input runs/atlas/higgs-format/format.json
```

The collector first checks signed zeros, subnormals, rounding boundaries
and malformed blocks. Each trial rereads the gzip and round-trips all 110
blocks. Only the first Rust trial also trains and scores a model. Its fit,
scoring and serving clocks are outside the preparation time.

## Observations

| Worker | ROC-AUC ↑ | Accuracy ↑ | Log loss ↓ | Fit s ↓ | Test rows/s ↑ | Peak MiB ↓ |
|---|---:|---:|---:|---:|---:|---:|
| TabRivet CSR | 0.76467 | 0.69719 | 0.57918 | 48.28 | 1,963,781 | 2,410 |
| XGBoost | 0.80633 | 0.72693 | 0.53549 | 133.64 | 1,164,860 | 2,618 |
| sklearn MLP | 0.80877 | 0.72957 | 0.53018 | 30.11 | 4,715,485 | 2,590 |

[One run on an Apple M5 Pro](results.json). The MLP led on all three
quality measures and both clocks. TabRivet had the lowest worker RSS,
but trailed by 0.0441 ROC-AUC. This original pilot used CSR
on nearly dense data. The [separate streaming reference](../atlas_stream/)
fits another 500,000 rows and includes feature preparation in the clocks.

## Dense follow-up

On the same 500,000 test rows, a [dense residual network](dense.yaml)
reached **0.84156 ROC-AUC**, **75.76% accuracy** and **0.48865 log loss**.
The AUC difference was +0.07689 versus the CSR classifier, +0.03523 versus
XGBoost and +0.03278 versus the sklearn MLP. The [follow-up](dense.md)
used a known test and one seed. It changed the architecture, optimizer,
scaling and training budget together. It does not isolate the effect of
the dense representation.

The trainer streamed four passes over 10 million rows. The fourth epoch
had the lowest validation loss. Independently recomputing the 28 means and
population standard deviations from the fit rows reproduced the saved
values within 3 × 10⁻¹³. All 14 million normalized float32 test values
matched the exported matrix. Every test prediction matched across raw and
encoded inputs, and the two CLI revisions wrote identical prediction CSVs.

| Operation | Time | Peak RSS |
|---|---:|---:|
| Prepare and verify CSVs | 255.03 s | — |
| Train, validate and checkpoint | 160.68 s | 14.22 MiB |
| Encode the test set | 2.07 s | 2.81 MiB |
| Serve one prepared row, warm p95 | 1.500 µs | 2.81 MiB |
| Serve 64 prepared rows, warm p95 | 85.208 µs | Same process |

The [33.36 KiB model and request measurements](dense.json) use the
[supervised study clocks](../bench-atlas-protocol.md). The Rust trainer's
peak excludes the separate Python preparation process and its in-memory
array. The original pilot workers kept their inputs in memory. Their fit
times and memory peaks have different scopes.
