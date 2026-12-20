# Do ramps still help after adding domain features?

Exploratory protocol, fixed before these fits. The [original study](scores.md)
and [expanded inputs](followup.md) used known holdouts. This checks whether
the two changes complement one another, without using the test to select
features, seeds or model sizes. Keep all results and existing defaults.

## One encoding change

Use the expanded Housing, random Concrete and grouped Concrete tables in
that order. Check ordered partitions, labels, expanded CSVs, input arrays,
recipes and selected models against the published follow-up. The two
Concrete splits use the same source; only the grouped test holds out
whole mixtures. Housing uses its original random split, not new regions.

* Reuse all expanded scalar fits: TabRivet `7ed8b30`, XGBoost 3.4.1 and
  ridge 1.8.0. Keep both native recipes on the original inputs for context.
* Fit nine TabRivet models with `7ed8b30` on the expanded tables. Take
  **only** `schema.piecewise_bins` from the original ramp recipe. This
  means 16 bins on the eight original numeric features. Keep all new
  ratios, spatial terms, binder and log age scalar. Refit preprocessing
  on the fit partition only. Keep width 64, one block, shuffle, schedule
  and patience; select the earliest minimum validation RMSE.
* Also train nine XGBoost 3.2.0 models with the [refit worker](refit.md)
  on the expanded scalar channels. Same depth, sampling, budget and
  selection rule as 3.4.1. Keep each tree model with its own runtime
  for timing. Compare all test predictions after cross-runtime reload.

Run seeds 42, 7 and 123 for each new recipe, one CPU thread per process.
Record validation RMSE, test RMSE and MAE, fit wall time, trainer peak RSS
and model size. Validate test scores independently. Check native encoded
inference against the original CSV rows and a second CLI (`6da4a14`).
The first complete run counts; preserve failures and resume missing work.

## Matched serving costs

Use the [width study's clock and verification](compact.md) on the first
64 expanded validation rows. Compare four deployments: TabRivet scalar,
TabRivet ramps (both served with `6da4a14`), in-place XGBoost 3.2.0 and
in-place XGBoost 3.4.1. For each split and seed use all four cyclic
orders starting with this order, followed by their reverses. Run the
288 workers sequentially, without other local benchmark jobs. One cold
request, 64 warm-ups per size, 512 rotating singles and 128 full batches
per process. Verify Rust outputs against the validation CSV and the
direct C API against DMatrix. Time encoded inference and output copies,
excluding feature construction, model loading and input reading.

Report median per-seed warm p95 and peak process RSS over orders, then
the median across seeds. Include batch p99 and paired changes. Compare fit
costs descriptively only: fits come from different runs. No speed claim
if validation outputs differ. Report a lower batch p95 against a given
tree version only if all three seed medians are lower.

## Decision

Lower error is better. For each split separately, ramps help if their
mean test RMSE falls and they win at least two of three same-seed pairs
against the expanded scalar network. Apply that rule independently
against each expanded tree version; closing the quality gap requires it
against **both**. Also show all individual errors, population SD, and
validation results even when they disagree with the test. These are
descriptive checks, not evidence on fresh data.
