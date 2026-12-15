# Does balancing the current section help predict the next one?

15 December 2026 (Sydney). Recorded after a training-count audit and
before any fits for this comparison. The [original MSNBC study](../docs/clicks.md)
already used this split. It is a reused benchmark, not a blind test.

**Question.** A visitor has read five pages. If we give each of the 17
current sections the same total training weight, do we do better on the
sixth click when we give each current section equal say in the score?
How does the answer change if each visitor gets equal say instead?

## Freeze the data

[MSNBC.com Anonymous Web Data](https://doi.org/10.24432/C5390X),
D. Heckerman, UCI, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Keep one example per visitor with at least six requests. The
[generator](../xtask/src/datasets/msnbc.rs) numbers nonempty sequences
from 1 before filtering. Take the first eight bytes of SHA-256 of the
big-endian u64 ordinal as a big-endian u64, modulo 100. Buckets 0–69
train, 70–84 validate, 85–99 test. Keep the existing CSV order; repeated
prefixes across visitors are legitimate. The CSVs omit visitor IDs.

| File under `examples/msnbc` | Rows | SHA-256 |
| --- | ---: | --- |
| `train.csv` | 172,530 | `c6657d6683e6666340d51d831ffe5d69d502edba2495e75e74f3b21e429866a4` |
| `validation.csv` | 37,053 | `ddf133d0005cba8e2d682938ded8e0ff28c300ea8a549863c7f7472370033489` |
| `test.csv` | 37,276 | `8d842d4085dfd0631a52ea91242d4122dd3cc889eb19488d15ee79ca971ef75c` |
| `sections.csv` | 17 | `8ce2a53d2451ae5637bc8fb5c27bd739cf9e31dac583cde690d7e868a9625e46` |

Predict `next` (zero-based). Use [next.yaml](../examples/msnbc/next.yaml):
four standardized counts with missing flags (`distinct`, `switches`,
`streak`, `last_count`) and five one-hot section IDs, `lag5` to `lag1`
oldest first. The 103 channels include two reserved slots per categorical
field. Fit on all physical training rows only. Pass these same float32
channels to XGBoost. No weights, IDs, future lengths or later requests
as features.

## Change one thing within each learner

Let `g = lag1` (the fifth request). Training counts `n_g` in class ID order:

```text
29826 18067 5922 13502 4856 12695 15321 21440 5676 5342 3333 9154 7239 17104 1941 401 711
```

Append two training-only columns, `unit` and `section_weight`, to the same
CSV for all fits. Derive them without looking at `next`.

- **Visitor**: no weight setting.
- **Section**: `section_weight = 172530 / (17 × n_g)`, computed in f64
  and rounded once to f32. No clipping or resampling. The total for each
  group is equal before rounding. Report Kish effective rows as a
  concentration diagnostic.
- **Unit control**: `unit = 1` for every visitor. At seed 42 check the
  validation history, selected step and predictions against Visitor.
  Investigate any discrepancy before interpreting the results.

Pair seeds **42, 7, 123** in that order. For each learner use Visitor
then Section at seeds 42 and 123, reverse at 7. Run the control separately.
Use fresh single-threaded CPU processes. No retuning, refitting, selection
among seeds or averaging probabilities.

| Learner | Fixed recipe | Earliest minimum unweighted visitor validation log loss |
| --- | --- | --- |
| TabRivet | Native Rust, width 32, one residual block, AdamW rate 0.003, decay 0.01, batch 512, 16 batches per shuffle block, no dropout, smoothing or class weights | Up to 16 epochs, patience 3 |
| XGBoost 3.4.1 | Official library via Rust, `gbtree`, CPU `hist`, `multi:softprob`, 17 classes, eta 0.05, `boost_from_average=1`, remaining tree defaults | Up to 2,000 rounds, patience 50, `mlogloss` as returned by the binding |

TabRivet divides the weighted loss by the weight sum **in each batch**.
Use identical f32 values as training DMatrix weights for XGBoost, which
weights gradients and Hessians across the training set. Equal total
section weights need not give equal influence on optimizer updates.
Keep validation and test unweighted. Save all selected models and
validation histories before running any predictions on test.

## Score and disclose costs

1. **Primary: section-average test log loss ↓** in nats. In each `lag1`
   group, average `−ln(max(p[next] / sum(p), f64::EPSILON))` over its
   visitors. Average all 17 means equally. Require every group. Report
   Section minus Visitor by seed and the mean paired difference within
   each learner. Negative favors Section.
2. Also report visitor-average log loss ↓ and top-three accuracy ↑,
   breaking probability ties by smaller section ID. Show group counts
   and per-group differences. If the two losses move in opposite
   directions, call it a tradeoff. Seeds reflect training variability on
   this one historical day, not independent visitor samples or evidence
   of causal lift.
3. Verify all 17 probabilities per prediction. Keep full files and selected
   models locally. Publish their checksums, the validation curves and an
   offline trace sufficient to recompute the scores: normalized true-class
   probability (f64) and three ordered class IDs per row, for both splits.
4. Measure process wall seconds and peak RSS in bytes for each fit and
   prediction export. Report MiB and medians across the three paired seeds,
   excluding the control. TabRivet reads CSV, fits transforms and saves
   checkpoints. XGBoost starts with precomputed matrices and saves the
   selected tree prefix. Prediction includes model loading, input, scoring
   and file output. Exclude builds, shared matrix preparation and offline
   scoring. These are descriptive costs with different I/O boundaries.
