# What does halving the hidden width cost?

20 December 2026 · exploratory, frozen before fitting. The earlier
[in-place measurements](direct.md) left two 64-row p95 gaps: Cancer and
random Concrete. Does a smaller model cut this cost without losing the
quality of its wider counterpart? Include grouped Concrete as a check on
new mixtures. The original tests have already been seen. These three
splits are two datasets. Do not choose a model from the test scores.

## Change one field

Use the [original study](../bench-atlas-protocol.md) at `7ed8b30`, including
the same release executables for both widths. This isolates the model
choice from the separate [width-64 kernel experiment](width64/protocol.md).
For Cancer, random Concrete, then grouped Concrete, run every original
neural recipe with **`model.width: 32` instead of 64**. One residual
block, scalar channels on all three splits, and also 16-bin ramps on
both Concrete splits. Use all seeds 42, 7, 123 in order, same shuffle,
optimizer, epoch limits and earliest minimum validation loss. No tuning,
refitting on validation, or changes to the existing checkpoints. Reuse
the original width-64, XGBoost 3.4.1 and linear scores.

Keep every fit. Verify ordered split digests, recipe equality apart from
width, checkpoint minima, exact encoded float32 inputs by representation,
raw versus encoded outputs, cross-revision prediction CSVs at 512 rows
(`5e70b7e`), class order and independently calculated scores as before.
Report test mean ± population SD and same-seed wins for ROC-AUC ↑
(Cancer) or RMSE ↓ (MPa, Concrete). Record fit wall, trainer peak RSS and
model size. Separate training runs only describe cost. The linear and
tree controls use the common scalar channels, not the ramp expansion.

## Fresh paired serving measurements

Use the **first 64 validation rows** in order for every deployment,
not the original test probes. Time full 64-row batches, not partial
batches. One Apple M5 Pro CPU thread, sequential fresh processes. Use
the original `atlas_native` and [C API](direct.cpp) workers, with the
same encoded inputs within each representation. Check the 129 exported
Rust outputs (cold, 64 individual, 64 batched) against a separate
validation score export and the raw CLI. Check every C API output against
the Rust DMatrix validation export. Mismatch invalidates the comparison.

For each split and seed, start with XGBoost in place, scalar 64, scalar
32, then where applicable ramps 64 and ramps 32. Run all cyclic rotations
in order, followed by the reverse of each rotation. Each engine appears
twice in each position. No other local benchmarks during timing. Retain
the first valid collection and describe failures. Each process makes a
cold call, 64 warm-ups per size, 512 timed rotating singles and 128 timed
batches. Include scoring and copying both probabilities or the regression
value to an owned float64 vector. Exclude preparation, load, I/O and
verification. Retain cold time, nearest-rank p50/p95/p99 per request,
process wall and peak serving RSS.

## Interpretation

First take the median per model over orderings, then the median over
seeds. For each recipe report the median of within-round batch p95
differences (first per seed, then over seeds), divided by the wider
model's median. A useful reduction requires ≥20% and a lower median
for all three seeds. A gap against trees is closed **on these probes**
only if all three seed medians are lower than the paired in-place tree
medians. Report single p95, batch p99 and peak serving RSS regardless.

Evaluate the cost separately from quality. Flag a quality loss when
mean ROC-AUC falls by more than 0.001 or mean RMSE rises by more than
1% relative to the matching width-64 recipe. These are descriptive
tolerances, not equivalence tests. Show negative results, the individual
seeds and both split definitions. No change to defaults or the original
leaderboard. A deployment decision needs new holdout data.
