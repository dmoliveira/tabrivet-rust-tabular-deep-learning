# Can the fold plan supply the evaluation weights?

16 December 2026 (Sydney), at `4198a14` before adding `--equal-groups`.
[Lesson 36](../notebooks/stops.ipynb) counts phone windows by participant,
then writes a copy of the training CSV with an extra `share` field.
The fold planner already counts each participant. Compare using its counts
directly against reading that explicit column. This is a workflow comparison
on known splits. There is no model or speed selection rule.

## Fixed inputs

Use the [grouped Motion design](cross-validation-protocol.md): the bundled
UCI Smartphone HAR windows, 5,962 rows for 17 people, split seed 42, five
folds. Only 1,390 windows from four other people choose checkpoints.
Keep all 36 inputs, preprocessing, row order, single-thread CPU settings
and training seeds 42, 7 and 123. Do not read the official test set.

* A: `--weight-column share`, the exact last field from lesson 36.
  Each value is the shortest round-tripping Rust decimal for `1.0_f64 / n`,
  where `n` is that subject's number of source windows.
* B: `--equal-groups`, original source with no extra column. Use the
  reciprocal of the source count for each held-out ID. Weights apply only
  to the additional scores, never to fitting or checkpoint selection.

| File | SHA-256 |
| --- | --- |
| `examples/motion/train.csv` | `d0636222a1f3983c40fa96b3c5c65bcee0a5250c5c5368189e9a56092d526ece` |
| Lesson 36 `people.csv` | `0d1ef164e555097f47941c6b8f426379db2e9e9716a4561831cfe7b318aa7f46` |
| `benchmarks/results/native-cross-validation.json` | `b0e0e0df70f47f1d791ce362d1070a9c3d9be396f172786d862539b125f736b3` |
| `benchmarks/results/native-folds.json` | `b9ce6c5ad8fa17b55a41841b91d89d35edcbd65eef7db506166a35aa3a6dad6e` |

## Score and verify

Require identical fold assignments, selected and completed epochs, model
content digests, selection metrics and unweighted scores against the
archived native runs. Check the actual routed input bytes for each arm.
Each matched pair must also agree exactly on all weighted scores and
weight summaries. One person's total weight is one; the pooled weight
is 17, and the five weights are 3, 3, 4, 3 and 4.

Independently score the earlier paired grouped exports of **both**
TabRivet and XGBoost 3.4.1, preserving their original row normalization,
first maximum and epsilon floor. Compute one six-class confusion matrix
and loss sum per subject. Normalize each by that subject's window count,
then combine. Report pooled log loss ↓, accuracy ↑ and macro F1 ↑ using
the combined counts, distinct from averaging 17 precomputed F1s. Also
check each fold and the average of five finalized scores. Use absolute
tolerance `1e-12` for scores and `1e-9` for effective rows. Keep counts
exact. Compare the three-seed mean scores, not averaged predictions.
No timing comparison to the historical models.

Test both paths with interleaved exact IDs, uneven groups, multiple
batches and each non-ranking objective. Check distinct numeric-looking
IDs, a constant fold, invalid inputs, an existing training weight column,
conflicting switches, interruption and ranking rejection. Preserve the
existing positive evaluation-weight range `[1e-6, 1e6]`; reject groups
above one million rows for the new mode before fitting.

## Cost of five fits

Use one release CLI and fresh serial processes. Exclude one AB warm-up
with seed 42. Keep six pairs in order **AB, BA, AB, BA, AB, BA** with
training seeds **42, 7, 123, 42, 7, 123**. No concurrent builds or other
benchmarks. Retain the first complete valid run, including slow pairs.
The A input is already prepared at launch. Exclude its creation time and
any post-run verification. Report separately:

* input and ten routed CSV bytes per command, apart from checkpoints
  and the common selection snapshot;
* end-to-end wall time ↓, internal CLI time before reporting ↓ and
  process peak RSS through exit ↓ in bytes and MiB;
* arm medians, median paired B minus A differences and strict win counts.
  Suppress paired memory comparisons if exit peaks are unavailable.

Retain all 14 reports, the worker identity, order and timings. Replay
must reject a changed cost or report bound to a different observation.
