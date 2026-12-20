# Can native ridge match the linear classifier on Cancer and HAR?

In the [original study](../scores.md), a ridge classifier led the scalar
network and XGBoost on Cancer and HAR. Test the same objective with
TabRivet's [matrix-free solver](../../../src/matrix/ridge/fit.rs). Include
Bank and ECG5000 as counterexamples: on each, at least one of those models
beat ridge. These are four known holdouts, not a model-selection exercise.

## Before fitting

| Task | Fit / validation / test | Classes | Primary ↑ |
|---|---:|---:|---|
| Cancer | 386 / 69 / 114 | 2 | Malignant ROC-AUC |
| HAR | 5,879 / 1,473 / 2,947 | 6 | Macro-F1 |
| Bank | 30,742 / 5,426 / 9,043 | 2 | Average precision |
| ECG5000 | 425 / 75 / 4,500 | 5 | Macro-F1 |

* Verify all 28 [encoded file hashes](../results.json) including labels
  and probes. Keep the [prepared](../../bench-atlas-protocol.md) and
  [ECG](../extras.md) splits, class indices and fit-only scalar channels.
  Fit once per repetition, no tuning, class weights or validation refit.
* Encode the positive class as +1 and the rest as −1. Fit only class 1
  for binary tasks and return `[-margin, margin]`. Otherwise fit one
  model per class in ID order. Use the largest margin, breaking ties
  toward the lower ID. Margins are not probabilities. No calibration.
* Minimize the sum of squared errors plus the squared coefficient norm
  (α = 1). Free intercept. Read float32 channels, compute in float64.
  Native conjugate gradients: relative residual ≤ 1e-10; independent
  scikit-learn 1.8.0 `RidgeClassifier`: LSQR with `tol=1e-12`. Maximum
  4,096 iterations per model. Cap native numeric fit buffers at 1 MiB
  beyond inputs. Generate each target on demand, without a row-by-class
  matrix. Check dense and CSR, ties, empty rows, rejected budgets and an
  analytical solution before dataset runs. These four timed tasks are dense.

## Checks and decision

Recompute the normal-equation residual from saved parameters for each
class, relative to that at zero slopes. Require ≤ 1.05e-10 for Rust and
≤ 1e-8 for LSQR. Require mean training error within 1e-10 of zero.
Within an engine require repeatable model and prediction digests, and
check the 129 probe rows against full exports (`atol=rtol=1e-10`).

Compare all 58,496 margins on 16,604 test rows. Require a maximum absolute
difference ≤ 1e-6 times max(1, largest absolute LSQR margin) per task,
identical predicted classes and a primary metric difference ≤ 1e-6.
Report any disagreement. Claim the gap closed only with parity on **all
four** tasks and higher native primary scores than **both** archived
three-seed means on **both** Cancer and HAR. Compare separately to the
old float32 linear control. Show accuracy, per-participant HAR macro-F1
summary and all ECG recalls, including the class with just one fit row.

Use three fresh pairs per task, in table order. Rust first on the first
pair for Cancer and Bank; LSQR first for HAR and ECG. Reverse after each
pair. Use the [ridge clocks and cost rule](protocol.md), including every
zero interval, and the [pass resource guard](../cycles/README.md#replay).
Show process wall, solver time, training and serving peaks, and warm
single and batch-64 p95. A cost reduction needs a lower median and two
of three paired wins. Python startup and calls count in process and
serving clocks respectively. Keep all individual data and clocks private.
