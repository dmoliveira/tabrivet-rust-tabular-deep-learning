# Do three independent fits earn their serving cost?

Freeze before averaging any test predictions. The [original study](../scores.md)
reports the **mean of three metrics**. A deployed ensemble makes one
prediction per row, then computes **one metric on those predictions**.
Compare the two on every main three-seed split with saved `Predictor`
models. Keep the single-model default and show all losses. These are
known tests, not a new model-selection split.

## Matched predictions

* Use the [original inputs and checkpoints](../results.json), including
  official tests, grouped Concrete, the two Energy targets and CSR
  MovieLens. Follow the main study order. Exclude 20 Newsgroups and IMDb
  (a different matrix classifier) and the one-seed scale screen. This
  gives **17 scalar splits**. Separately repeat the six existing ramp
  recipes: Bank, Forest Cover, Bike, Housing and both Concrete splits.
  Never choose the better encoding on test.
* Keep seeds **42, 7, 123** in that order, the original validation-selected
  checkpoints, and fit-only preprocessing. Verify the split, labels, test
  and probe arrays, 69 native model identities, fitted profiles and all
  120 archived prediction files. No new fits. Sum decoded regression
  values or class probabilities in float64, then divide by three. No
  logit pooling, clipping, voting or learned weights. Break class ties
  toward the smaller ID.
* Run `Ensemble::load` with `predict_transformed` or `predict_sparse` on
  all 23 native groups. Require **byte equality** to an independent
  reduction of the three exports on all 382,095 rows (1,994,822 values),
  including repeated splits. Also average the original XGBoost 3.4.1
  exports on each of the 17 scalar splits. The tree comparison is about
  quality at equal fit count, not equal training time.
* Recompute each archived member's primary score within 1e-12 absolute
  or relative tolerance. Use [the same metrics](../../bench-atlas-protocol.md)
  for the averages. Report primary score, classification log loss or
  regression MAE, as well as the spread across members. Count a win over
  the mean member metric only if better by more than 1e-12 in the stated
  direction. Require **at least 9/17 scalar wins** to call averaging a
  majority improvement. Count wins against the three-tree average
  separately. Splits share sources; these counts are descriptive.

## Paired serving

Use one Rust 1.100.1 release build on Apple silicon, one thread and one
fresh process at a time. Use the [pass guards](../cycles/README.md#replay)
with a 1,536 MiB group cap, 1,024 MiB disk reserve and 1,800 s deadline.
Compare resident `Predictor` against resident `Ensemble` on the first
64 encoded test rows. Visit all 23 groups in each of six blocks. Rotate
the single model through the three seeds twice; run single first when
the zero-based block plus group index is even. Each seed gets both orders.

Use the [common worker](../../native/bench_atlas/common.rs): separate
load and cold call, 64 warm-ups per size, 512 rotating singles and 128
batches of 64. Check the cold, individual and batch outputs exactly
against the respective full exports. Retain all 176,640 request clocks
and nearest-rank p50/p95/p99, including zeros. Reject incomplete groups,
reused clocks, unresolved p95 or any output drift.

Show medians and ranges, paired p95 ratios, worker peak RSS and load
cost. Sum the original three serial fit walls and model sizes; report
the largest individual fit peak. Do not add high-water marks. Measure
the serving trade-off without claiming a speedup or combining quality
and time into one score. Publish aggregate evidence only.
