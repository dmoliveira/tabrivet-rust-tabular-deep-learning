# Specialized reference study · frozen before fitting

Six complete Bench Atlas editions; local CPU, reference-only. Can these
baselines recover anomalies, track price direction, order censored survival
times and recover digit structure? No tuning, pooled leaderboard, native
parity or speed claims. Retain every trial; means and population SD across
seeds/folds, not confidence intervals. Higher quality is better except MSE.

* AnnThyroid and Shuttle: seeds 42, 7, 123. GroupShuffleSplit holds out 20%
  of distinct feature vectors per seed. Keep all natural contamination;
  IsolationForest, 100 trees, 256 samples/tree, auto offset, no scaling,
  negative score_samples. AP and prevalence on held-out rows. No y for
  grouping, fitting or thresholds.
* Electricity: supplied order, 1,000 warm-up then 44,312 predict-then-update
  steps. Compare previous direction against logistic SGD on eight numeric
  inputs (day / 7) and intercept, zero start, constant step 0.1, UP at
  zero. No future normalization. Report overall and mean full trailing
  1,000 accuracy, last, worst and steps from first worst back to at least
  first full window accuracy (null if absent). Descriptive recovery proxy,
  no inferred drift labels.
* Veterans: five shuffled event-stratified folds (42); inside each, z-score
  numeric features, reference-code categoricals. Cox PH Breslow ties,
  negative summed partial log likelihood + 0.5 squared coefficient norm,
  L-BFGS. Within-fold Harrell C, earlier event vs later follow-up or
  same-time censor, half credit for risk ties within 1e-8. Report pair counts.
* Digits: full-set standardized 64 columns, ten Lloyd clusters, k-means++
  vs random, seeds 0–29, four starts per fit (inertia selection), ARI.
* MNIST: first 60,000 train, last 10,000 test; float32 pixels / 255.
  Raw vs training-only randomized PCA 50 (four power iterations); ten
  Lloyd clusters, one k-means++ start each, max 100 iterations, seeds
  42, 7, 123 for both steps. Held-out ARI and PCA pixel reconstruction
  MSE. Neither digit track uses labels before external scoring.

Verify metadata SHA-256, revision, receipt, raw length and digest, shapes
and finite inputs. Independently recompute each score in memory. One timed
pass per trial including transforms in fit and prediction; stream includes
updates. Separate single-thread processes per dataset, lifetime high-water
RSS including imports, input and checks. Report failures; no replacing runs.
