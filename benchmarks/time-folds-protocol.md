# Does a month of readings beat the entire history?

17 December 2026, `e93ab35`. Frozen before implementing time folds or
fitting either policy. The [original forecast](../docs/energy.md) and
the persistence baseline are known. This checks repeated forecasts in
one home, not transfer to a new building.

## Fix the clock

Use only `examples/energy/train.csv`: **12,669** ten-minute targets,
18 January to 15 April 2016. Leave the original validation and test
CSVs closed. Luis Candanedo, [UCI Appliances Energy Prediction](https://doi.org/10.24432/C5VC8G),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The [extractor](../xtask/src/datasets/energy.rs) builds the lagged and
calendar inputs. At each origin, predict one ten-minute reading six
steps ahead. Readings become available immediately.

Use scikit-learn **1.8.0** `TimeSeriesSplit(n_splits=5, test_size=1008, gap=5)`
on the ordered rows. From the end of each returned training prefix take
1,008 rows for checkpoint selection. Leave another five rows out before
selection. **Expanding** trains on all remaining earlier rows.
**Rolling** trains on just the last 4,032 (28 days) of those rows.
The cap applies after removing selection and both gaps. Retain older
observations in the precomputed features. Never shuffle across a split.

| Fold | Expanding train | Rolling train | Selection | Evaluation |
| ---: | --- | --- | --- | --- |
| 0 | 0..6611 | 2579..6611 | 6616..7624 | 7629..8637 |
| 1 | 0..7619 | 3587..7619 | 7624..8632 | 8637..9645 |
| 2 | 0..8627 | 4595..8627 | 8632..9640 | 9645..10653 |
| 3 | 0..9635 | 5603..9635 | 9640..10648 | 10653..11661 |
| 4 | 0..10643 | 6611..10643 | 10648..11656 | 11661..12669 |

Indices start at zero and exclude the end. Verify strictly increasing
targets, nondecreasing origins and the last label at each boundary
equal to the next first origin. The weekly evaluation windows touch
but never overlap. Earlier evaluation rows can enter later fits.

Independent SHA-256 references from the original files and scikit-learn:

```text
310c8ad3dac70382efaad1641af16464791c0f9b1699489a0c20ed74213c429d  train.csv
824cdda5843a17c4dff953572cc617c16f572daf5606f92f3959844a9b959199  forecast.yaml
f3ac98831002bc35cf2ca013c0ce9c499f7a31c514418348a17aab6bd362d592  30 routed CSV digests
```

For the third hash concatenate the 30 raw 32-byte digests: Expanding
then Rolling, folds 0–4, train then selection then evaluation. Include
the header and preserve decoded fields, minimal CSV quoting, LF endings.
Separately verify ordinary two-way windows against the scikit-learn
splitter, including default sizes, gaps and capped training.

## Compare the forecasts

Run each policy and fold in the order above. Use the existing
[paired CPU worker](../xtask/src/compare/paired.rs) with seeds 42, 7,
123 in order per fold. Within a seed run TabRivet then XGBoost 3.4.1.
Use one compute thread. Fit preprocessing on that training subset
alone. Give both models the same 55 channels: ten standardized values
with missing flags and the two calendar categories. Exclude timestamps.

* **TabRivet:** [bundled YAML](../examples/energy/forecast.yaml),
  native CPU, width 48, one residual block, AdamW at 0.003, batches of
  128, 128 batches per shuffle block, at most 60 epochs, patience 8.
* **XGBoost:** CPU `gbtree`, `hist`, `reg:squarederror`, eta 0.05,
  at most 2,000 rounds, patience 50. Use the training-fitted matrices.
* **Persistence:** use `now_wh` unchanged. On the 5,040 evaluation rows
  the independent reference is RMSE **114.42341655**, MAE **53.95436508** Wh.

Keep the earliest strict minimum selection RMSE per fit. No tuning,
warm starts, refits or prediction averaging. Keep the first complete
valid comparison regardless of results. Preserve the original predictions,
input hashes, configurations, selections and process measurements.

**Primary:** mean over the three native seeds of the paired difference
in pooled RMSE ↓ (Rolling minus Expanding, Wh). First concatenate all
five weeks in order within a seed and policy, then compute RMSE.
Prefer the shorter history for this recipe only if mean pooled RMSE
drops by at least 1% of the Expanding mean, all three seeds improve and
mean pooled MAE ↓ does not rise. Otherwise retain Expanding as the
reference. Report both metrics per week and seed, the same comparison
for trees and persistence. Weeks share training data; no independent
replicate or significance claim.

Report median fit wall seconds ↓, peak resident MiB ↓ and saved bytes ↓
across 15 fits per policy and engine. Preserve unavailable RAM as null.
Native fit includes CSV preprocessing and checkpoints; the tree process
starts with prepared matrices and includes prediction export. These
boundaries differ. Use costs descriptively, without a speed threshold.
Replay against all 60 selection and evaluation exports and independently
verify every weekly and pooled score to `1e-9` Wh absolute.
