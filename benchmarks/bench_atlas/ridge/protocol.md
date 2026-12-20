# Can a small Rust linear model close the Energy gap?

Freeze before fitting. The [original study](../scores.md) found lower
errors for scikit-learn ridge than for the neural net or XGBoost on both
Energy targets. Those are two known outcomes on the same three held-out
geometries. Test an opt-in native ridge solver on **all eight regression
splits** in the three-seed study, including sparse MovieLens. Retain
losses and gains. No model or penalty selection on these tests.

* Use the [prepared](../../bench-atlas-protocol.md) and [additional](../extras.md)
  scalar channels. Verify all 64 matrix, target and probe files against
  `results.json`. Reuse fit-only encodings, split boundaries and original
  order. No new preprocessing, validation examples or target transformations.
* Minimize sum of squared residuals plus α times the squared coefficient
  norm. Free intercept. α = 10 for MovieLens and 1 otherwise, matching
  the original linear control. Inputs and targets are stored as float32;
  solve and predict in float64. Rust uses matrix-free conjugate gradients
  (relative normal residual ≤ 1e-10, 4,096 steps maximum). Independent
  control: scikit-learn 1.8.0 Ridge, LSQR, `tol=1e-12`, same step limit.
  The original float32 LSQR at 1e-5 is context only.
* Check every test prediction and all 129 exported probe scores. Reject
  non-convergence, missing or nonfinite scores, or a maximum absolute
  test difference above 1e-6 times max(1, largest absolute reference
  prediction). Within each model, compare probes to their full exports
  at `atol=rtol=1e-10`. Require absolute primary metric disagreement ≤
  1e-6 × max(1, reference error). These tolerances allow differing
  stopping criteria and floating-point reductions. Verify the normal
  residual independently on the training data and compare MAE and RMSE
  with scikit-learn. No quality claim if parity fails.
* Report RMSE ↓ (MAE ↓ for Bike) against the original three-seed mean
  for the scalar net and XGBoost 3.4.1. A lower error on **both** Energy
  tasks is required to say the gap closed there. Do not change defaults
  or count known-test comparisons as new generalization evidence.
* Run three paired repetitions per split, alternating first engine by
  split and pair, one thread, one fresh process per fit, export and
  serving replay. Repeat deterministic fits for timing only. Use the
  [original clocks](../../bench-atlas-protocol.md#correctness-and-cost),
  including Python startup in fit wall and Python calls in serving.
  Separately time just the two solver calls on prepared arrays. Record
  process peaks, medians and ranges; require at least two paired wins
  and a lower median to describe an observed cost reduction for a split.
  Keep models, rows, predictions and raw timings private.

**Clock clarification before the first dataset fit.** A synthetic three-column
query returned zero elapsed nanoseconds in some calls on Apple silicon.
Keep the original 512 single requests and 128 batch requests, including
zeros, with no retries or substitution. Report the zero counts and nearest
ranks. Require positive p95 for each size. A zero is an unresolved interval,
not a free request. Do not use these measurements to distinguish latencies
below one clock tick.
