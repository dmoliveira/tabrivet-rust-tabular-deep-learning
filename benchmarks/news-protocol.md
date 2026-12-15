# News: frozen protocol before any model fitting

15 December 2026 AEDT. [UCI News Aggregator](https://doi.org/10.24432/C5F61C)
by Fabio Gasparetti, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Use the [pinned ZIP and chronological split](../xtask/src/datasets/news.rs).
Reject earlier story IDs and titles with token-set Jaccard ≥ 0.80 against
any earlier raw window. Within each window retain the earliest surviving
copy of each token sequence, breaking time ties in source order. Ordered
train/validation/test periods: March–May, June, July–August 2014 UTC.
Titles only, lowercase the full string then Unicode alphanumeric runs,
binary presence with DF >= 3 on kept training titles, lexicographic order,
empty rows retained. Train shape 253441 x 23104; expected vocabulary SHA-256
b5fea652510f9a0bbd7adfd8c7b76709607b2ff6db60d090d4a99a0095608e40.
Class order business, entertainment, health, technology. No use of test
titles for vocabulary or fitting. Stage or verify test only after validation.

* Unsmoothed training topic priors, highest prior for top one. Use f64
  counts and division for this analytic baseline.
* Online AdaGrad multinomial logistic regression, eta 0.10, initial zero.
* Online AdaGrad ReLU(32) MLP, eta 0.03, fixed fan-in 9 as in synthetic
  experiments. For both Rust learners: accumulator starts at 0.01, no
  regularization or weighting, 8 shuffled epochs, one thread. Earliest
  minimum validation log loss from logits (f64) selects epoch.
* Optional official XGBoost 3.4.1 CPU hist gbtree multiclass, identical
  sparse columns, absent words take missing branch. eta 0.2, depth 6,
  300 rounds maximum, patience 25, earliest min validation mlogloss,
  no row/column sampling, one thread. Retain all three seeds even if equal.
* Ordered seeds 42, 7, 123 in every family. No tuning. Keep both Rust
  designs and trees for test regardless of winner. Lowest mean per-headline
  exported validation log loss wins (first in order Logistic, ReLU, Trees
  on exact ties); keep seed 42 for a single example within each family.
  Predictions are after reloading the chosen artifacts, no final refit
  on validation data, no cross-seed averaging of probabilities. No changes
  based on test. For a collection with test, finish all validation fits
  before evaluating any test row.
* Primary score: mean over seeds of mean headline log loss, nats, lower
  better. Evaluate exported f32 probabilities, as f64, floor true-label
  probability at 1e-15. Secondary: equal-story log loss (mean of per-story
  means), accuracy, macro F1 over four classes (0 for empty denominator),
  actual-by-predicted confusion matrices, first maximum on ties. Expose
  large story effects and uncertainty by a paired story bootstrap, with
  20,000 replicates resampling whole stories with all seeds together,
  descriptive only. Report vocabulary coverage by active word counts.
* Measure each preparation, fit and inference export in a fresh process;
  report wall time and peak RSS in bytes/MiB, plus logical CSR versus
  hypothetical dense bytes, training scratch and model bytes. Keep raw
  titles, story IDs and artifacts local; archive compact predictions,
  ordinal story groups, labels, input identities, metrics and costs.
