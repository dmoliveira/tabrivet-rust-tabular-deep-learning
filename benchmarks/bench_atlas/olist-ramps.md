# Olist · can numeric ramps close the gap?

Freeze this comparison before fitting. Use the [four-week study](olist-wait.md)
with **both** waits as the reference, including its already scored test
period. The [fixed-date controls](olist-controls-scores.md) show why we
must keep both purchase and arrival cutoffs identical. No schedule search,
new features, histories or model selection from test results.

## One representation change

Use the same raw tables, row order, labels, categorical encoding, workers
and training budgets as [the scalar run](olist-wait.json). Check all
63,661 fit, 11,543 validation and 9,695 test rows against their hashes.
On **each** of Original and Route, request 16 intervals for **every**
numeric feature in `schema.piecewise_bins` (eight and eleven respectively).
This is the [existing Rust encoding](../../docs/piecewise.md), not a new
bin count chosen for Olist. Fit knots only on training rows. Equal
quantiles collapse. Check the realized layout and every ramp value against
an independent calculation from the raw numbers, including clipping.

Run TabRivet width 64 and XGBoost 3.4.1 at seeds 42 / 7 / 123 and one
scikit-learn 1.8.0 ridge per input set. Give all three the same Rust
encoding. Retain all 14 fits, failures and regressions. Use the first
minimum validation log loss (12 epochs or 200 rounds at most). Check
saved models under both Rust revisions and both XGBoost runtimes.

## Decisions and measurements

Primary: average precision (AP ↑), incorporating complete score ties.
Report each seed, mean and population SD. A gain requires a higher mean
and at least two paired seed wins. Compare each stochastic engine to its
scalar counterpart. For each input set compare ramp TabRivet to matched
ramp trees, its scalar trees, and the **Original scalar trees** (0.10982).
Closing the gap requires a native gain over its own scalar result and
all three tree comparisons. Do not count the same reference twice.
Report ROC-AUC, accuracy, probability log loss, and late orders found in
the first 96 reviews (descending scores, ties by test order).

Report median fit wall and peak RSS and the fitted channel counts.
Measure only the new ramp deployments together: optimized Rust and
in-place XGBoost 3.4.1, [same paired procedure](olist.md#decision-and-cost),
four alternating pairs per seed. Keep the first complete measurements.
Compare single and 64-row p95 and process peak RSS within these pairs.
Require lower medians on all three seeds for a consistent advantage on
each cost. No cross-run speed ratios. Report encoding separately from
model requests. This is exploratory evidence from one known test period.
