# Can user–movie interactions improve rating predictions?

Freeze before fitting. The [original MovieLens 100K study](../scores.md)
uses only the user and item IDs. The scalar network averaged 0.95510
RMSE, ahead of ridge and XGBoost. Test whether a small dot product adds
information beyond user and movie biases. This is one known holdout,
not a prospective test or a reason to change the default trainer.

## Inputs and fit

* Keep the official `u1.base` / `u1.test` boundary and the original
  [68,000 / 12,000 / 20,000 split](../../bench-atlas-protocol.md).
  Verify all ordered CSVs, labels and the seven archived score files
  against [the study](../results.json). Require 100,000 distinct pairs.
  Ratings are integers 1–5. Map numeric IDs in ascending order from
  **fit only**: 943 users, 1,622 items. Keep the 29 validation and 36
  test rows with unknown items. No test users are cold.
* Estimate `fit mean + user bias + item bias + dot(user, item)`.
  Compare zero factors (bias only) with **24 factors**. Initialize
  biases to zero and active factors independently uniformly in
  [−0.15, 0.15). For unknown IDs omit that side's bias and the dot
  product. Never clip scores. Train on observed entries only.
* Use float64, 40 shuffled epochs, one update per rating. Step size
  `0.01 × 0.98^(epoch − 1)`. For each parameter add the step times
  `(rating − estimate) × derivative − 0.05 × parameter`, using the
  pre-update parameters on both sides. Keep the fit mean fixed.
  Separate the initialization and shuffle generators. Pair seeds 42,
  7 and 123 across both models. Start bias first, reverse for seed 7.
  Keep the **earliest minimum validation RMSE** per fit. No refit.
* Check an analytical update, ties, cold IDs and budget failures before
  the dataset run. Restore each selected model in a new process. Rebuild
  every validation and test prediction independently from its parameters
  in Python. Require finite scores, selection and metric agreement to
  absolute tolerance 1e-10 and exact copies of all serving probes.

## What counts as an improvement?

Require lower **test RMSE** than **both** bias only and the archived
scalar network on the three-seed mean and at least two of three
matching seeds against each. Show losses too. Report MAE, RMSE on
the known and cold movie slices, and the number of users whose mean
squared error decreased or increased against each control. Users
share movies and multiple ratings; these counts are descriptive.

Also report mean binary NDCG@10 per user over the **rated test items**
only, relevance `rating ≥ 4`, ties by ascending original item ID. Include
all 459 test users, assigning zero to the three with no relevant items.
This is not catalogue retrieval. Report the historical XGBoost 3.4.1
and sklearn ridge controls on exactly these rows and metrics.

## Cost

One single-threaded release process at a time under the
[pass guard](../cycles/README.md#replay), with a 2 MiB numeric fit
workspace limit excluding input rows and runtime overhead. Report
fit wall including input, validation, startup and saving; solver time,
model bytes, worker peaks and ranges. Separately restore for serving.
Use the first 64 mapped test pairs, one cold prediction and 64 warm-ups,
then 512 rotating single calls and 128 batches of 64. Check the cold
and first and last batch outputs. Retain zero intervals and nearest
rank p50/p95/p99. Do not infer sub-tick differences. Keep individual
IDs, scores, models and clocks private. Do not compare these mapped-ID
clocks as speedups over historical feature pipelines.
