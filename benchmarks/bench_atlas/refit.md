# Do upgrades change a fresh fit?

Protocol fixed before refitting. Earlier [runtime checks](README.md#how-to-compare-versions-and-costs)
loaded the **same** checkpoint in different runtimes. Here we train from
scratch on both sides of a version change. Reference = the original
[published study](results.json), reusing its fits, scores and traces.
The holdouts are known. No tuning, changes to the splits or model selection
based on test results. Report every result, including regressions.

## Inputs and schedule

Take every original split with complete local fit, validation and test
exports still on hand: Cancer, Bank, Newsgroups, IMDb, MovieLens, Bike,
Housing, Concrete (random and grouped), Adult, ECG, Energy (heat and
cooling), Ames, MolHIV and Olist. These 16 splits are a storage-based
subset, not an estimate for the full catalogue. Verify ordered partitions,
CSV, encoded arrays, labels, recipes and reference scores against the
published identities. Reuse the original train-only text vocabulary and
matrices. Do not include follow-ups. Use seeds 42, 7 and 123 except for
Olist (original seed 42 only). Keep one deterministic linear control.

* **TabRivet:** compare `5e70b7e` and `6da4a14` separately to `7ed8b30`.
  Refit 46 original and 15 piecewise models per revision. Use identical
  YAML for each CSV pair, refitting preprocessing. Use the same sparse
  logistic worker for the two text tasks. Check the selected SafeTensors
  content hash, not container bytes. Score the test matrices in the fitting
  runtime. Check CSV inference on the original rows against those scores,
  or replay the sparse checkpoint in the reference worker for text.
* **XGBoost:** refit 46 models with 3.2.0, comparing to 3.4.1. Change only
  the loaded library and version guard in the Rust worker. Keep the
  histogram, sampling, depth and round budgets. Check the selected slice
  and score it with both libraries. Different UBJ bytes alone do not show
  different predictions: the model embeds the library version.
* **scikit-learn:** refit 16 ridge or logistic models with 1.7.2, comparing
  to 1.8.0. Use the same Python, NumPy, SciPy, solvers, tolerances and
  encoded matrices. Compare coefficients and intercepts as arrays, iteration
  counts, and predictions using the same worker and numeric layout. Replay
  the refitted coefficients with the reference version as a separate check.

## Decision and measurements

For each of the 184 new fits, report whether **all test scores** have the
same byte digest, maximum absolute change, count of values outside
`1e-6 + 1e-5 × |reference|`, changed classes (first maximum), and the
original primary metric. Distinguish validation trajectory changes from
selected-epoch changes. Check earliest minimum on both traces (log loss
or RMSE); compare every recorded loss, including differences in length.
Record a change even when the model's primary metric stays constant.
Distinguish cross-runtime replay failures from retraining differences.
Investigate any divergence before attributing it to a particular cause.
An upgrade preserves **exact test predictions** on this subset only if
every paired file matches. Report task-level differences and keep the
direction explicit. Do not pool units across tasks or infer a ranking
from these comparisons.

Run release CPU workers with one compute thread each. Save fit wall time
and process peak RSS; these are observations from different runs on a
shared host, not paired speed trials. Response latency is measured in the
[separate serving comparisons](direct.md). A failed or incomplete
process is not a measurement. Retain the first complete fit and resume
only unfinished work. Publish aggregate records, never predictions,
trained parameters, row identifiers or data files.
