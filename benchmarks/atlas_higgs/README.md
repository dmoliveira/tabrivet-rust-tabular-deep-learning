# HIGGS · full-scale CPU pilot

Frozen before scoring. Compare held-out signal ranking at three fixed budgets.
One fresh process per engine, sequential, seed 42, one compute thread, shared
host, no warm-up or repeats. No tuning or equal-compute claim. A faster run
with lower ROC-AUC is a tradeoff, not a matched-quality speedup.

Verify Bench Atlas UCI 280 `uci-280-csv-gz` bytes and SHA-256 against metadata.
Decode headerless rows once in memory in file order. Require finite float32,
binary first column, clip all 28 predictors to [-8, 8], no other scaling.
First 10 million fit, next 500,000 validation, last 500,000 test. Preserve
the source split without deduplication; no event grouping information.

* TabRivet `matrix::classifier::Config`: two classes, ReLU 32, fan-in 28,
  online AdaGrad 0.03, one globally shuffled epoch, validation at epoch end.
  CSR omits exact zeros.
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
cargo build --release --locked --example atlas_higgs
python -B benchmarks/atlas_higgs/evaluate.py "${BENCH_ATLAS:-../BenchAtlas}" \
  target/release/examples/atlas_higgs
```

## Observations

| Worker | ROC-AUC ↑ | Accuracy ↑ | Log loss ↓ | Fit s ↓ | Test rows/s ↑ | Peak MiB ↓ |
|---|---:|---:|---:|---:|---:|---:|
| TabRivet CSR | 0.76467 | 0.69719 | 0.57918 | 48.28 | 1,963,781 | 2,410 |
| XGBoost | 0.80633 | 0.72693 | 0.53549 | 133.64 | 1,164,860 | 2,618 |
| sklearn MLP | 0.80877 | 0.72957 | 0.53018 | 30.11 | 4,715,485 | 2,590 |

[One run on an Apple M5 Pro](results.json). The MLP led on all three
quality measures and both clocks. TabRivet had the lowest worker RSS,
but trailed by 0.0441 ROC-AUC. This pilot uses a sparse online classifier
on nearly dense data. The [separate streaming reference](../atlas_stream/)
fits another 500,000 rows and includes feature preparation in the clocks.
