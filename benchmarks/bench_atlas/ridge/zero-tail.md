# Does skipping trailing zeros help wide ridge classifiers?

On [HAR](classification-scores.md) the Rust fit took 28.38 s and batch-64
p95 was 308.79 µs, versus 15.35 s and 44.75 µs for scikit-learn. On
ECG5000 the Rust solver and batch p95 were also slower. In the archived
**fit** inputs, the last 561 of 1,122 HAR columns and 140 of 280 ECG
columns are zero on every row. These are the two wide multiclass cases.
Cancer has 30 trailing zero columns out of 60. Bank has none out of 74.

## One change to test

Compare two Rust 1.100.1 release builds of `4adc0fc` on macOS AArch64.
Change only `src/matrix/ridge/fit.rs` and `src/matrix/ridge/classifier.rs`.
For dense classifiers with at least three classes and 128 columns:

* During fit, find the longest trailing run of columns that are exactly
  zero **on every fit row**. Skip those columns in the repeated centered
  projections and transpose products. Keep all coefficients, column
  positions, budgets, iteration limits, accumulation order and checks.
* At restoration, derive the scoring width from the last nonzero
  coefficient across **all** classes. Skip only the common zero suffix
  when scoring dense rows. Still require full-width input. Check signed
  zeros, all-zero models, a nonzero in the last row or last class,
  subnormal values, widths 127/128/129, incomplete groups of four,
  restored models, CSR parity and rejected budgets separately.

Keep binary fits, regression and sparse math as controls. No extra heap
storage, thresholding of small weights or new options.

## Paired comparison

Use the [classification inputs and recipe](classification.md) in the
same order: Cancer, HAR, Bank, ECG5000. Verify all 28 input hashes. Use
one thread and the same `atlas_ridge` worker for both builds. Run four
fresh pairs per task, starting with the baseline on Cancer and Bank and
the candidate on HAR and ECG5000. Reverse after each pair. Start a new
process for each fit, test export and serving replay. Keep all pairs
from the first complete run under the [pass guard](../cycles/README.md#replay);
do not combine interrupted runs.

Require both builds to match the [original Rust records](classification.json)
on all four tasks: identical serialized models, test and probe bytes,
iterations, solver residuals, workspace and scores. Recompute the
training residuals and verify the class decisions. Keep the 64 warm-ups,
512 timed singles and 128 timed batches of 64 per process. Count zeros
as unresolved, include them in nearest ranks and reject unresolved p95.
Report fit process wall, solver time, export wall, load plus first call,
single and batch p95 and fit and serving peak RSS. Include ranges.

## Decision before measurement

Use the median of the four within-pair savings (baseline minus candidate).
For **each** of HAR and ECG5000 require at least 10% of the baseline
median saved and at least three wins on **both solver time and batch
p95**. On **every** task reject median paired increases exceeding both
10% and 1 ms for solver or fit wall, 1 µs for single p95 or 10 µs for
batch p95. Reject median paired fit or serving peak growth above 1 MiB.
Adopt only if every check passes. This tests an implementation on known
inputs; no new quality claim or comparison to fresh LSQR clocks.
