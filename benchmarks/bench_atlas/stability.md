# How much does the result depend on a few mixtures?

Retrospective, specified after the [expanded-input results](combined-scores.md)
and before calculating these diagnostics. Keep every model, checkpoint
and seed. Use only saved test predictions. No new fits, timing runs,
recipe selection or changes to the original quality rule.

## Comparisons

Use all three expanded tables: Housing, random Concrete and grouped
Concrete. Compare TabRivet ramps with scalar TabRivet and with XGBoost
3.2.0 and 3.4.1 separately. Also compare 3.4.1 against 3.2.0. Compute
**reference RMSE minus candidate RMSE**, so positive favors the
candidate. For each model take the square root of mean squared error
for each seed, then average the three errors (42, 7, 123). Never
average predictions. Keep USD and MPa separate.

Check input and prediction digests, ordered partitions and labels.
Reproduce every full-test RMSE within 1e-10. For Concrete, check the
mixture membership against fit and validation, including the counts of
exact matches with age from the [first sensitivity study](sensitivity.md).
All grouped test mixtures must be new. The random test remains a mix
of new and familiar mixtures. Housing uses a random test, not held-out
regions.

## Three checks

1. Repeat the [paired resampling method](sensitivity.md#vary-only-the-test-set)
   including its NumPy version, seeds and first-appearance order. Use
   2,000 draws per split of entire seven-ingredient mixtures (all ages)
   or quarter-degree tiles. Keep row weights within each occurrence
   and share every draw across all 12 fits on that split. Report the
   middle 95% of paired differences. As a control, recover the previous
   expanded scalar vs 3.4.1 difference and endpoints within 1e-9.
2. Remove each test unit once, keeping all other rows. Report the
   smallest and largest paired differences across those omissions, and
   how many omissions erase or reverse the full-test lead. Never drop
   a difficult case from the main score.
3. Give each test unit equal total weight. For each seed, average
   squared errors within each unit, then average those means across
   units before taking the square root. Report all four scores and
   paired differences. This changes the question: a mixture measured
   at five ages counts as much as one measured only once.

Report the checks separately. A range spanning zero does not establish
a stable ordering. Surviving one omission does not guarantee the same
ordering after several changes. Resampling addresses test composition
only; it cannot account for retraining, dependence between nearby tiles
or selection on a known test. Both Concrete splits reuse source rows.
