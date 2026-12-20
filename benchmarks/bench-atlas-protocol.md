# Bench Atlas · prepared editions · 20 December 2026

**Question.** Where does the current native CPU recipe earn its cost against
histogram trees and a linear baseline? Can a better numeric representation
reduce the gap? Do existing models give the same answers across releases?
The unit is one task, not one row or seed. No pooled loss or universal speed
claim. This is a local quality study with descriptive timings, not the Atlas
five-repeat, multi-thread efficiency track.

## Freeze before fitting

Use all 12 Rust exports in [Bench Atlas at 0b742aa](https://github.com/dmoliveira/bench-atlas/tree/0b742aab4769b17891922229da1ce40b525a969d).
Pin `docs/profiles.json` to SHA-256 `260d2698139324537d4cf7d5b81667c1847413270818a87bd769d3d1d4609398`.
Check source, CSV and ordered ID digests, counts, disjoint IDs and HAR group
files. Never pool the two official text partitions, add unlabelled reviews
or score competition blind rows. Cache-only files and small parser samples
are not prepared tasks. Keep data, sidecars, answers and models local.

Keep the exported outer tests and order. Reserve 15% **of training** for
selection; use `RandomState(42)` via scikit-learn splitters. Keep original
order within each partition apart from a fixed seed-42 permutation of the
fit rows to mix time, subject and class runs before block shuffling.

| Task | Outer test | Inner validation | Primary test score |
| --- | --- | --- | --- |
| Cancer | stratified | stratified | ROC-AUC ↑, malignant = 1 |
| Bank | stratified, no duration | stratified | average precision ↑ |
| Cover | stratified, 7 types | stratified | accuracy ↑ |
| Fashion | official t10k | stratified | accuracy ↑ |
| Fraud | future, time ties intact | latest, ties move together | average precision ↑ |
| Bike | future, seven calendar inputs only | latest | MAE ↓, hourly rentals |
| Housing | random, dollars | random | RMSE ↓ |
| Concrete | random, MPa | group by seven ingredients, excluding age | RMSE ↓ |
| Movies | official u1, user and film as unordered categories | random | RMSE ↓, rating points |
| HAR | official unseen participants | whole participants | macro-F1 ↑ |
| Newsgroups | official by date, cleaned | stratified | macro-F1 ↑ |
| IMDb | official labelled | stratified | accuracy ↑ |

Also hold out 20% of Concrete **mixtures** with GroupShuffleSplit on the
1,030 rows sorted by source ordinal, then split remaining groups as above.
This separate challenge is not a thirteenth independent dataset. Record
exact input matches across each boundary. Report IMDb on the same test
predictions without previously seen texts and News without blank posts
alongside the full scores. Keep all classes in macro-F1. For HAR also
summarize scores by subject. Report prevalence, accuracy and log loss
where applicable; AP is precision weighted by recall increments, not
trapezoidal PR area. Lower errors, latency, model bytes and RAM are better.

## Matched comparisons

One fixed configuration per entry; no parameter search. CPU, one thread,
seeds 42, 7, 123 in order for stochastic models. Rotate model order where
dependencies allow. Use all fit rows, never refit on validation. Save the
earliest lowest validation log loss or RMSE; compare *each* selected model
on the test. Report means and population SD, never an oracle seed, test
winner ensemble or retrospective change to a recipe. Preserve failed
attempts, correct implementation errors and retain first valid results.

* TabRivet `7ed8b30`: scalar z-scores, missing flags, exact training-only
  one-hot, residual net width 64, one block, AdamW 0.003, weight decay 0.01,
  dropout 0.1, patience 6, cosine to 10% over the epoch limit. Batches
  64 below 2,000 fit rows, 256 otherwise, 16 batches per shuffle block.
  Caps: 80 epochs below 2,000, 30 below 50,000, 15 otherwise. Movies uses
  width 16, zero blocks and 12 epochs for the wide, two-hot table.
* XGBoost 3.4.1: identical TabRivet float32 channels, CPU `hist`, depth 6,
  learning rate 0.1, row and column sampling 0.9, 200 rounds, patience 20.
  Cap at 100 rounds on Cover and Fashion, 60 on the two text tasks.
  Use square error, binary logistic or multiclass soft probabilities.
* scikit-learn 1.8.0: deterministic ridge (α=1; 10 for Movies), LSQR
  tolerance 1e-5. Classify by ridge margins, not probabilities. One fit;
  report ranking and decisions, no fabricated log loss. For both texts
  use logistic regression, C=1, LBFGS, 300 iterations.
* Shared text input: sparse sublinear TF-IDF, ASCII `[a-z0-9_]{2,}`,
  training document frequency ≥2, smooth IDF, L2 rows, float32. TabRivet
  uses native CSR logistic AdaGrad, 16 epochs at 0.1. Keep empty documents.
  On Movies use sparse one-hot for both references; absent indicators
  take XGBoost's default branch.
* Separately compare the native net with 16 fitted quantile ramps per
  numeric column on Housing, Bike, Bank, Concrete (both splits) and
  Cover (first ten numeric columns). Same split, seeds and optimizer.
  Report every difference. A recommendation requires a lower mean error
  or higher mean score and wins on at least two of three seeds, with
  the latency and RAM tradeoff disclosed. This does not change defaults.

## Correctness and cost

Before interpreting differences, validate class order, row counts, finite
values, probability mass, binary orientation and ties. Compare the native
encoded route to raw CSV exports; replay saved models with `5e70b7e`.
Require exact CSV agreement across revisions with the same batch size.
For the in-memory route allow 1e-5 relative plus 1e-6 absolute error, and
check decisions. Compare exported scores with independent metric formulas.
Model disagreement is not a software bug. Investigate operation or version
disagreements on a minimal example before making a performance claim.

Use release workers in separate processes. Record fit wall including
startup, input reads and model save. The neural CLI also scans CSV,
fits preprocessing and writes recovery checkpoints; reference and CSR
workers start with encoded files. Record encoding separately; do not
interpret fit times as kernel speedups. Record process high-water RSS
in bytes separately for training and serving, including runtime libraries.
For in-process prediction preload the first 64 encoded test rows. Measure
one cold call, 64 warm-ups, then 512 rotating single-row requests and
128 requests of 64 rows after another 64 warm-ups. Use nearest-rank
p50/p95/p99 in microseconds **per request**. Consume outputs and check
against untimed exports. XGBoost constructs a fresh DMatrix per request
to prevent caching; these numbers do not measure its inplace API. Report
the Python boundary separately. No network or file I/O in the clock.
No latency winner if correctness fails; no inference from different hosts.
