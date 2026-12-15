# Do three independent fits predict better than one?

16 December 2026 (Sydney), before implementing prediction averaging.
Freeze the example files at `d447d37a8e785c34bcb8b1b1fda4210f6cf594fc`.
**Primary comparison within each task:** the equal mean of three
TabRivet predictions versus the existing deployment choice, seed 42.
Test this inexpensive way to reuse fits made during a parameter search.
Training three independent networks still costs three fits.

## Three fixed recipes

| In order | Train / validation / test | Inputs | Primary ↓ | Secondary |
| --- | ---: | --- | --- | --- |
| [Airfoil](../examples/airfoil/regression.yaml) | 887 / 307 / 309 | Five quantities including log ratios, ten channels | RMSE in dB | MAE ↓, equal-sweep RMSE ↓ |
| [Spambase](../examples/spam/classifier.yaml) | 2,871 / 875 / 855 | 57 word, symbol and capital-run features, 114 channels | Binary log loss | Brier ↓, accuracy ↑, average precision ↑ |
| [Digits](../examples/digits/classifier.yaml) | 3,054 / 769 / 1,797 | 64 pixel counts, 128 channels | Ten-class log loss | Brier ↓, accuracy ↑, macro F1 ↑ |

Use each bundled train, validation and test CSV in file order. Fit
preprocessing on training alone, including missing flags. Use fresh CPU
runs of the exact YAML with only `training.seed` varied in **[42, 7,
123]** order. Keep the recipe thread budgets (1, 1, 2). Select each
member's earliest strictly best validation epoch by the existing
training rule, including its own patience. Use all three, even if one
looks poor. No feature search, tuning, weight fitting or calibration.
This is a comparison on previously studied splits.

Also fit the official **XGBoost 3.4.1** `gbtree` CPU worker at the same
seeds on the same fitted float32 matrices and labels. Use `hist`, one
thread, eta 0.05, boost from average, other tree defaults, 2,000 rounds
maximum, patience 50. Select by validation RMSE, log loss or multiclass
log loss respectively. Report identical prediction streams as repeats.
Average the tree exports separately as a reference. Keep a native-only
reproduction path.

## Compare predictions

1. Export all validation predictions. Sum original-unit predictions or
   **each** class probability in seed order in float64, then divide
   once. Lowest ID wins an exact probability tie. No majority voting,
   averaging of logits or refitting. Verify every TabRivet ensemble
   output against the independent sum of the three exact CSV exports.
2. Calculate the primary and secondary scores for each member and the
   ensemble. Show the mean of individual primary scores **separately**.
   As in [Numeric ramps](piecewise-protocol.md), use original decimal
   Airfoil targets for reporting and float32 labels for training checks.
   For log loss divide the true-class probability by the row sum and
   floor at `f64::EPSILON`. Use exported probabilities directly for
   Brier: class 1 squared error for spam, sum over ten classes for
   Digits. Use all tied groups for AP. Include all ten classes for F1.
3. Choose the ensemble on validation only if primary loss drops **≥1%**
   versus seed 42 and the first secondary (MAE or Brier) does not rise.
   Lock **every** choice, member, selected epoch/round and validation
   export digest across tasks before preparing test predictions. Keep
   held-out exports opt-in. Publish both options even on a miss.
4. Recommend the extra fits for quality on that dataset only if chosen
   on validation and the same two conditions hold on test. Report the
   comparisons against all three seeds, including regressions, and
   count the individual rows with lower/equal/higher absolute error or
   true-class log loss versus seed 42. No pooled score or claim of
   statistical significance. Keep deployment opt-in.

## Measure the extra work

Record model bytes and separate fresh-process fit and export wall time
and peak RSS through exit. Sum sequential fit times and bytes; take
the maximum fit peak, not the sum. Tree exports start from prepared
matrices. For the mean of tree predictions, report individual export
costs only; the reference reduction is outside the clock.

For each validation CSV, measure three native Rust CLI modes: **S**
ordinary seed-42 `predict`, **R** all three resident, **D** loading
one verified model at a time per batch. Same release binary, one CPU
thread, 512 rows per batch including the short tail. Use the original
file and a throughput case repeating its records **32 times**, one
header. No simultaneous benchmark or build. Require exact output bytes
against S or the checked mean for every repetition. Use a fresh process
and new output per measurement. One excluded warm-up per mode in S,R,D
order then six rounds: SRD, RSD, DSR, SDR, RDS, DRS. Keep all 126 records.

Report medians of prediction time ↓ (CSV read, scoring and atomic
write, including any reloads), end-to-end process wall time ↓ and
process peak RSS ↓ in bytes and MiB. Record initial load separately.
Leave unavailable peaks null. Compare within each round before taking
the median difference. Neither runtime nor memory selects a model.
