# Should every reading count equally?

16 December 2026 (Sydney). Plan at `069d086`, before implementing weighted
evaluation. Score the [ensemble study](ensemble-protocol.md) again with two
explicit definitions of the population. These previously studied splits
are diagnostics. Keep the original checkpoints and validation choices.

## One vote per row or per group

Use all 18 fits of TabRivet and XGBoost 3.4.1 `gbtree` in that study.
Keep their preprocessing, split assignments, row order and seeds 42, 7,
123. For each library also average the **predictions** in that order,
including every probability. Check all six exported native averages.
Pin the published files:

* `native-ensemble.json`: `a27221485c5cdeada1e2253d1f03d94c4b3a63ad932d78e912a7ebd759866f6b`
* `ensemble.csv.gz`: `0ebf0206737c95f0a7c8ca56e98b33d7379c50c9d7c3219c9313f04b59a2b28c`

| UCI data | Train / validation / test | Equal group | Primary ↓ | Other scores |
| --- | ---: | --- | --- | --- |
| Airfoil Self-Noise | 887 / 307 / 309 | 21 sweeps per scored split | RMSE in dB | MAE in dB ↓, R² ↑ |
| Spambase | 2,871 / 875 / 855 | 2 true classes | Log loss | Accuracy ↑, macro F1 ↑ |
| Optical Digits | 3,054 / 769 / 1,797 | 10 true classes | Log loss | Accuracy ↑, macro F1 ↑ |

Compare weight **1** with **1 / group size** computed separately within
each scored split. A sweep fixes angle, chord, velocity and displacement;
all measured frequencies in it share its vote. Class weights here are a
reporting choice using observed labels, not an estimate of future traffic.
All classes must occur. Keep the decimal targets and predictions in f64.
Calculate the error for each seed before averaging the three scores;
show that result separately from scoring a mean prediction. Compare the
seed-42 and mean predictions and the two libraries under both populations.
Report reversals, with no new model selection or adoption threshold.

For total weight W, use `sqrt(Σ w·error² / W)`, `Σ w·|error| / W`
and `1 − Σ w·error² / Σ w·(y − weighted_mean)²`. R² is null for
constant positive-weight targets. For classifiers choose the first
maximum. Require probabilities in [0, 1] summing to one within `1e-6`.
Use the exported values directly with a `1e-15` floor only for the
true class in log loss. This follows the SDK probability convention;
the earlier study divided by the row sum and used an epsilon floor.
Divide total weighted loss and correct weight by W. Average class F1
equally over **all** declared classes, using weighted true, predicted
and correctly predicted totals and zero for an empty denominator.
Report positive and zero counts, W and `W² / Σ w²` (Kish effective rows).

## Verification and costs

Reconstruct 48 prediction streams (three datasets × validation and test
× two learners × three seeds and one mean). Score each CSV twice with
the release inference-only Rust CLI. Check original file digests and
decimal ordering, counts, and all 96 reports against an independent
group-first calculation, tolerance `1e-10` absolute. In particular,
equal-class accuracy must equal mean recall, and equal-sweep RMSE must
match the original sweep calculation. Check the 18 direct weighted
native evaluations as well, using f32 labels, stable logits and restored
units. Explain differences from exported decimals. Record wall time ↓
and through-exit process peak RSS ↓ in bytes and MiB; distinguish inner
exported-score time from inference and process startup.

For a paired cost comparison, repeat each **validation** file 64 times
with one header, including the same weight column in both arms. Use the
same seed-42 native model or its prediction CSV repeated in lockstep.
Measure `evaluate` and `score-predictions` separately. In each case
compare ignoring the column (A) with reading it (B), one excluded AB
warm-up then six pairs in AB, BA, AB, BA, AB, BA order. Use batch size
512 and one CPU thread for inference. Check scaled counts and weights
and the same quality within `1e-6` absolute. Keep process medians,
paired median changes and win counts. Missing peaks stay null.

Use fresh serial processes, the same release `--no-default-features`
binary, no concurrent builds or benchmarks and the first complete
valid run. These are costs of reporting on fixed inputs, not training
costs or a speed contest between learners.

Test unit, scaled, zero and integer replication weights; invalid rows
and recovery; constant targets; missing classes; probability ties and
extreme logits; multiple batch boundaries; strict CSVs and mismatched
files. Verify that evaluation weights are explicit and independent of
training and checkpoint selection, including on Poisson and quantile
models. Ranking retains one vote per eligible query.
