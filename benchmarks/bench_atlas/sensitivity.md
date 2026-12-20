# Would a different mix of test cases change the comparison?

20 December 2026. Retrospective analysis, specified after seeing the
[original scores](scores.md) and [width results](compact-scores.md) but
before computing the slices or resampling. Use the saved predictions.
No fitting, model choice, new timing runs or changes to the main table.

## Paired comparisons

Use all twelve prepared exports and grouped Concrete. Compare the
original TabRivet recipe against XGBoost and scikit-learn. Also compare
all six original ramp recipes against XGBoost and their scalar equivalent,
all five 32-unit recipes against XGBoost, and all four prepared follow-ups
with changed inputs against **their own** refitted trees. Keep every result.
Positive differences favor TabRivet: subtract the reference for scores
that go up, reverse the subtraction for errors. Use original metric units.

Check the ordered targets and each prediction file against the published
SHA-256 digests. Reproduce each complete test score within 1e-10 before
interpreting a comparison. Average scores over seeds 42, 7 and 123,
not predictions. The linear control has one fit.

## Vary only the test set

For each split draw as many units as it contains, with replacement.
Every occurrence contributes all its rows, including repeated cases.
Use identical draws for every engine, recipe and seed on a split.
Use 2,000 draws, NumPy 2.3.5 `default_rng(20261220 + i)`, with `i`
the zero-based split position in `evidence.BASE`. Number units by first
appearance in test order. Draw integer indices from zero up to the
unit count (exclusive). Keep the original fit, validation and test
boundaries. These are not 2,000 newly trained models.

| Test | Resampling unit |
|---|---|
| Cancer, Bank, Forest Cover, Fashion-MNIST | Row |
| Card fraud | 1,800-second block from the first test timestamp; ties stay together |
| HAR | Participant |
| 20 Newsgroups, IMDb | Identical sparse test vectors, including empty vectors |
| MovieLens | User, retaining all their test ratings |
| Bike | 168 consecutive observed hours from test start |
| Housing | Quarter-degree tile: floor of four times longitude and latitude |
| Concrete, both splits | Exact seven-ingredient mixture, ignoring age |

Keep short final time blocks. Recompute the metric on every draw.
Macro-F1 keeps all classes, with zero for an absent and unpredicted
class. For AP and ROC-AUC use complete score ties and exclude draws
missing either label for **all** models together. Count exclusions; no
redraw. Report the 2.5th and 97.5th percentiles of the paired differences
by linear interpolation. Do not infer a stable ordering when they span
zero.

The ranges describe sensitivity to test composition for these fixed
models. They omit training and model-selection uncertainty. There is no
multiple-comparison adjustment. Few participants or time blocks give
limited information. Adjacent blocks, tiles or ratings of the same movie
can still be related. Row samples cannot capture unseen geographic or
customer groups. Resampling cannot turn a known test into a fresh one.

## What did the random Concrete test measure?

Label each test row by whether its seven ingredients occurred in fit,
validation only, or neither. Fit and validation groups must be disjoint.
Within each slice report rows, distinct mixtures, exact eight-input
matches (including age) against fit or validation, and per-seed RMSE
for the five neural/tree deployments in the width study. Recombine
squared errors by row count **before** the square root and verify every
original RMSE. Check that every grouped-test mixture is new. The two
tests use different rows and fitted models; a contrast between them
cannot isolate a causal effect of holding out groups.
