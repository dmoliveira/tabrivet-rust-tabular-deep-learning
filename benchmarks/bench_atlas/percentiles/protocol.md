# ESC-50 · do training percentiles help on uneven feature scales?

The [original network](../scores.md#scale-screen--one-seed) classified
669 of 2,000 clips correctly. XGBoost classified 782. Both used the same
192 spectral summaries. In the fold 2 training split, the largest 12 of
1,200 values accounted for a median **57.5%** of the squared deviations
from the column mean across the 64 band means. The corresponding shares
were 37.4% for band standard deviations and 18.8% for maxima.

Test whether compressing the tails helps the network. Percentiles preserve
order but discard distances. Two unseen values may map to the same number.
These are known test folds. Freeze the comparison before transforming them.

## Matched inputs

* Rebuild all five [official folds](../sensors.md#esc-50--five-official-test-folds)
  from the pinned archive. For test fold N, validate on the next fold
  (5 wraps to 1) and fit on the other three. Require the original ordered
  IDs, labels and CSV hashes for all 1,200 / 400 / 400 clips per fold.
  Keep the four recording IDs shared across folds. Also score test clips
  whose recording ID appears in neither fit nor validation: **400, 398,
  398, 398 and 397**, respectively. Do not drop rows from training.
* **A** uses the original features. For **B**, sort the finite float32
  values of each column on fit only. Map `x` to
  `(# less than x + 0.5 × # equal to x) / 1,200` in float64, then
  round to float32. Ties include signed zeros. Values below and above
  the fit range map to 0 and 1. Check the Rust result for every cell
  against an independent reference, including validation and test.
* Apply the usual fit-only scalar normalization and missing indicators
  after either transform. Give both engines the same 384 channels.
  Require the original [seed 42](../results.json) recipe, A's encoded
  bytes, model digests, selected epochs or rounds, full predictions and
  test metrics. The 838 archived XGBoost validation losses keyed by
  `esc1` … `esc5` hash to
  `23cbf015cd8a1f666bc782fb90fd60d0bd0375861a67e5202955af8b3f3be923`
  in sorted compact JSON.

## Schedule and decision

Run folds 1 through 5. Within each fold run four pairs: TabRivet seed 42,
XGBoost 3.4.1 seed 42, then TabRivet seeds 7 and 123. Alternate `AB` and
`BA` by pair, reversing the starting order on even folds. Use the
[scale recipes](../scale.md): width 64, one block, at most 80 epochs
and patience 6, or 200 histogram rounds and patience 20. Select the
earliest minimum validation log loss. No refit, test selection or averaging
of predictions. The two extra seeds check native sensitivity only.

* **Native B versus A.** Require at least **two percentage points** more
  pooled accuracy, more correct predictions on at least four of five
  folds summed over seeds, and a gain on at least two of three seeds
  summed over folds. Require all three conditions on both the full test
  and the 1,991 clips with unseen recording IDs. Count ties as non-wins.
* **Native B versus trees.** Compare seed 42 only. Claim a lead only if
  native B has higher pooled accuracy and wins at least three folds
  against **each** tree input, on both sets of test clips.
* Report all folds, corrected and newly incorrect decisions, accuracy ↑,
  macro-F1 ↑ and log loss ↓. Folds share training clips and seeds reuse
  test clips. This is one audio dataset, not 15 independent evaluations.

Use fresh fit, score and serving processes, one thread, standard allocator
and [pass guards](../cycles/README.md#replay) with 1,536 MiB group RSS,
1,024 MiB free disk and a 2,400 s study limit. Keep all 40 fits, 16,000
test evaluations and 25,600 timed model calls. Check 129 outputs per
serving worker. Report fit wall and child CPU, model bytes, fit and
serving peak RSS, and warm p95 on 512 singles and 128 batches of 64
after one cold call and 64 warm-ups per size. Keep zero ticks and reject
unresolved p95. Measure the percentile table, preparation and 3,200
mapping calls separately. Model clocks use encoded inputs. Do not add
percentiles or infer an end-to-end speedup.
