# Would a longer sparse fit help on text?

In the [original comparison](../scores.md), validation log loss decreased
in every epoch for all six native text fits. All selected epoch 16, the
last one allowed. IMDb accuracy still trailed logistic regression by
0.272 percentage points. Test a larger budget and a lower-memory input
path separately. Keep the original recipe in the full-pass comparison.

| Corpus | Fit / validation / test | Columns | Stored fit values | Primary ↑ |
|---|---|---:|---:|---|
| IMDb | 21,250 / 3,750 / 25,000 | 41,883 | 2,895,567 | Accuracy |
| 20 Newsgroups | 9,616 / 1,698 / 7,532 | 35,992 | 887,405 | Macro-F1 over all 20 classes |

## Freeze before fitting

* Use the [original ordered partitions](../results.json) and fit-only
  [sublinear TF-IDF](../../bench-atlas-protocol.md#matched-comparisons).
  Keep the official tests, including overlaps and empty documents. Check
  the 30 matrix, label and probe hashes and both subset masks. Report the
  same scores on the 24,877 IMDb test reviews absent from the outer
  training split and the 7,317 nonblank News posts.
* Train the native CSR logistic classifier with AdaGrad at 0.1, shuffled
  once per epoch. Use one Rust 1.100.1 release on macOS AArch64. Compare
  **A**: existing staged reader, 16 epochs; **B**: direct CSR reader,
  16 epochs; **C**: direct CSR reader, 64 epochs. The direct reader
  decodes column and value blocks into the final sorted row storage.
  Check block boundaries, empty rows, short and trailing files, nonfinite
  values, invalid indices and fit budgets before the dataset runs.
* Visit IMDb then News in each of six blocks. Use seeds 42, 7, 123,
  42, 7, 123 and orders `ABC`, `BCA`, `CAB`, `CBA`, `ACB`, `BAC`.
  Each seed sees both orders of each pair. Keep all 36 fits, with
  separate processes for fitting, test export and serving. Repeats
  measure costs; they do not double the number of independent seeds.
* Select the earliest minimum validation log loss, without refitting.
  Require all three arms to reproduce the first 16 losses exactly. The
  SHA-256 of the six arrays in sorted compact JSON, keyed by `imdb-42`
  etc., is `bdd8cfad2c415a9e0a7a35f845c7679c5a48e2d3a6feced672b063699ad4b730`.
  A and B must reproduce the archived model content, predictions and
  metrics. Require identical curves, models and predictions across
  repeats. Check exported probabilities, scores and all 129 serving
  outputs after reloading each selected model.

## Decisions

**B versus A · fit memory.** On each corpus require lower worker peak
RSS in at least four of six pairs, a median paired saving of at least
6 MiB and at least 20% of A’s median peak. Reject if the median paired
fit wall increase exceeds both 0.1 s and 10% of A’s median wall.
Use the reader in later passes only if both corpora qualify.

**C versus B · quality.** Decide separately per corpus. Require a higher
mean primary test score and wins on at least two of three matching seeds,
both on the full test and on its subset. Show the selected epochs,
accuracy, macro-F1 and log loss, and counts of corrected and newly
incorrect decisions. Compare to the archived three-seed XGBoost 3.4.1
mean and scikit-learn 1.8.0 logistic regression on the same rows. These
are known holdouts and different fit budgets. Report any losses.

Use [the pass guards](../cycles/README.md#replay) with 1,024 MiB group
RSS, 1,024 MiB disk reserve and a 1,800 s study limit. Run one worker
and one compute thread at a time. Report fit wall including startup,
input and saving, child CPU time, model bytes, fit and serving peaks,
and median and range of warm p95. Retain all 512 singles and 128 batches
of 64 after a cold call and 64 warm-ups per size. Include zero ticks
and reject unresolved p95. Serving bypasses the fit reader.
