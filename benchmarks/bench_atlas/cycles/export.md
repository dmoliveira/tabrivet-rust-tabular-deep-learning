# Does the faster warm batch also finish the test file sooner?

The [engine comparison](engines.md) times requests on 64 prepared rows.
For offline scoring, a user may instead start a worker once and save a
prediction for every row. Compare both clocks from the same fits. The
pass reports already include the times and scores. Set these comparisons
before counting reversals.

## Work and clocks

* Check every [full pass](README.md), including its ordered fit list,
  split fingerprints and process clocks. Account for all 227 test exports
  by track and engine. Keep the six numeric ramp variants and the five
  follow-up splits out of the 34 main comparisons.
* For each fit, use the first entry in the matching `clocks.score_serve_s`
  pair. This is the [whole score process](../collect.py), from launch to
  exit: runtime startup, loading the saved model, reading the prepared test
  matrix, scoring, and writing little-endian Float64 outputs. For each
  regression row count one value. For classification count one per class.
  Check against the test partition and class count in [results.json](../results.json).
* The [native and tree workers](../../native/bench_atlas/common.rs) score
  slices of at most 512 rows. XGBoost builds a DMatrix for each slice.
  The [sklearn process](../linear.py) scores the whole matrix at once.
  Keep these application-level differences. Contrast the export with
  [batch-64 p95](../README.md) in the separate warm serving process.
  Never scale a percentile up to an estimated file time.
* For **fit + export**, add the two process walls for the same model
  before taking medians. Exclude shared split preparation, encoding,
  metric checks, compatibility tests and the serving worker. Sum actual
  export times, not medians, for the pass accounting. Count repeated
  rows and values once per fit, not as independent observations.

## Decision

Compare TabRivet to each reference separately on each main split. Use
strictly lower median wall or p95 and strictly better mean primary score
in its published direction. A reversal requires a lead on one clock and
a loss on the other; ties never count. Show both directions and identify
splits where the same reversal occurs in **every** completed pass. Also
count leads on both quality and fit + export, and separately both leads
on **every matching seed** against XGBoost. sklearn has no matched seeds.

These comparisons describe serial runs on a shared host. They cannot
isolate prediction kernels, disk speed, cold caches or effects of process
startup. Repeat a suspected bottleneck in paired workers before changing
the default. Keep all workloads and report any missed checks.
