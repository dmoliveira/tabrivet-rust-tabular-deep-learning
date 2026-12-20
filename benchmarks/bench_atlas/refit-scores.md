# Does retraining change the predictions?

[Protocol](refit.md) · [Aggregates](refit.json) · [Replay](README.md#replay-version-changes)

184 fresh fits on the 16 splits with complete retained inputs. Original seeds 42,
7 and 123, except Olist (42) and the deterministic linear controls. The reference
fits come from the [original screen](scores.md). This subset shares source rows
between the two Concrete splits and between the two Energy targets.

| Refit | Reference | Fits | Same model | Same loss trace | Same selection | Exact test files | Test rows × fits |
|---|---|---:|---:|---:|---:|---:|---:|
| TabRivet 5e70b7e | 7ed8b30 | 61 | 61 | 61 | 61 | 61 | 346,631 |
| TabRivet 6da4a14 | 7ed8b30 | 61 | 61 | 61 | 61 | 61 | 346,631 |
| XGBoost 3.2.0 | 3.4.1 | 46 | 0 | 0 | 10 | 0 | 295,487 |
| scikit-learn 1.7.2 | 1.8.0 | 16 | 16 | — | — | 16 | 104,959 |

Model equality uses SafeTensors content digests, UBJ re-exports under one XGBoost
runtime (3.4.1), or equal coefficient and intercept arrays with matching dtypes.
Selection means the same earliest minimum validation epoch or round. Linear fits
have no selection step. Iteration counts matched on 16/16.

For each **new** model, a second scoring route reproduced the complete test output.
We compared CSV to encoded predictions for dense and mixed Rust models, replayed
the sparse text models under 7ed8b30, and loaded the older trees and linear arrays
under 3.4.1 and 1.8.0 respectively. We also verified the imported library versions,
rescored the refitted tree and linear checkpoints with both versions and independently
recreated each tree model’s first boosting round from its declared seed.

## XGBoost after retraining

Validation loss differed from round one on **46/46** pairs, and
the selected round changed on **36/46**. Of 952,159 individual
test outputs, 952,157 changed and 951,236 exceeded the tolerance below.
**7,525 of 209,444** classification decisions changed (3.59%).
Each row counts once per seed. Regression predictions have no class decision.

| Split | Score | 3.2.0 | 3.4.1 | 3.4.1 wins | Changed classes | Outside tolerance | Largest absolute change |
|---|---|---:|---:|---:|---:|---:|---:|
| Cancer | ROC-AUC ↑ | 0.99405 ± 0.00094 | 0.99361 ± 0.00122 | 1/3 | 2 | 682 | 0.236907 |
| Bank | AP ↑ | 0.46522 ± 0.00464 | 0.46631 ± 0.00239 | 2/3 | 325 | 54,228 | 0.320941 |
| 20 Newsgroups | Macro-F1 ↑ | 0.55541 ± 0.00208 | 0.55655 ± 0.00023 | 2/3 | 2,676 | 451,766 | 0.461404 |
| IMDb | Accuracy ↑ | 0.81341 ± 0.00095 | 0.81384 ± 0.00054 | 2/3 | 3,604 | 149,980 | 0.471298 |
| MovieLens 100K | RMSE ↓ | 1.06086 ± 0.00010 | 1.06074 ± 0.00026 | 2/3 | — | 59,919 | 0.377137 |
| Bike Sharing | MAE ↓ | 63.16788 ± 0.74186 | 63.29241 ± 1.22297 | 1/3 | — | 10,428 | 80.4899 |
| Housing | RMSE ↓ | 46,850.54 ± 119.10 | 46,908.15 ± 170.00 | 1/3 | — | 12,382 | 129248 |
| Concrete · random | RMSE ↓ | 5.61300 ± 0.25642 | 5.94398 ± 0.11264 | 1/3 | — | 618 | 6.79328 |
| Concrete · grouped | RMSE ↓ | 5.02309 ± 0.06072 | 5.19900 ± 0.12620 | 1/3 | — | 585 | 6.46486 |
| Adult | ROC-AUC ↑ | 0.92725 ± 0.00003 | 0.92702 ± 0.00011 | 0/3 | 743 | 97,109 | 0.370049 |
| ECG5000 | Macro-F1 ↑ | 0.53313 ± 0.00038 | 0.53290 ± 0.00287 | 2/3 | 146 | 67,469 | 0.485674 |
| Energy · heating | RMSE ↓ | 11.85641 ± 0.32120 | 12.84434 ± 1.23023 | 1/3 | — | 576 | 4.41958 |
| Energy · cooling | RMSE ↓ | 11.19350 ± 0.27548 | 12.06443 ± 1.11458 | 1/3 | — | 575 | 4.27883 |
| Ames · log price | RMSE ↓ | 0.13760 ± 0.00260 | 0.13882 ± 0.00258 | 0/3 | — | 876 | 0.246269 |
| MolHIV | ROC-AUC ↑ | 0.75701 ± 0.00640 | 0.75370 ± 0.00497 | 2/3 | 26 | 24,666 | 0.254653 |
| Olist | AP ↑ | 0.06899 | 0.07303 | 1/1 | 3 | 19,377 | 0.211627 |

Numbers are mean ± population SD. Wins pair the same seed. Outside tolerance counts
individual output values, including each probability column, with absolute difference
above `1e-6 + 1e-5 × |3.4.1 score|`. This measures change, not error against the target.

### Does the Concrete comparison depend on the tree version?

Retrospective comparison with the [previously measured 32-unit network](compact-scores.md).
No new width tuning. Lower RMSE in MPa is better.

| Split | Ramps 32 | XGBoost | Tree RMSE | Ramps 32 seed wins |
|---|---:|---|---:|---:|
| Concrete · random | 5.65120 | 3.2.0 | 5.61300 | 2/3 |
| Concrete · random | 5.65120 | 3.4.1 | 5.94398 | 3/3 |
| Concrete · grouped | 5.41756 | 3.2.0 | 5.02309 | 0/3 |
| Concrete · grouped | 5.41756 | 3.4.1 | 5.19900 | 1/3 |

For the original **3.4.1** comparison, the [paired test resamples](sensitivity-scores.md)
give the Ramps 32 advantage in MPa (tree RMSE minus network RMSE, middle 95% in brackets):
+0.29278 [-0.27092, +0.87114] on random rows and
-0.21857 [-1.28365, +0.77351] on unseen mixtures.
Both ranges include zero. These resamples used fixed models and do not cover 3.2.0.

## Isolating the sampling change

Post-hoc diagnostic. Fit one CPU histogram tree to a single column `x = y = [0, 1, 2]`,
seed 42, all columns. At 90% row sampling, root cover was **2 vs 3** (3.2.0 vs 3.4.1).
Here cover counts sampled rows, without identifying which rows were drawn.
The prediction at x = 2 changed by +0.0416667 (3.4.1 minus 3.2.0).
With all rows included, both root covers were three and the final prediction matched.

Next, vary one sampling parameter at a time on the 696 Concrete fit rows. For each
seed, compare all 128 **validation** predictions after each of five rounds. Both
90% settings together reproduced the corresponding saved tree prefixes in Python.

| Rows | Columns | Round-one cover, seed 42 (3.2.0 / 3.4.1) | Matching validation vectors |
|---:|---:|---:|---:|
| 100% | 100% | 696 / 696 | 15/15 |
| 90% | 100% | 617 / 631 | 0/15 |
| 100% | 90% | 696 / 696 | 0/15 |
| 90% | 90% | 617 / 631 | 0/15 |

XGBoost [changed how it manages random state](https://github.com/dmlc/xgboost/pull/12043)
and [serializes it](https://github.com/dmlc/xgboost/pull/12083). See the CPU sampling
paths in [3.2.0](https://github.com/dmlc/xgboost/blob/v3.2.0/src/tree/hist/sampler.cc#L22)
and [3.4.1](https://github.com/dmlc/xgboost/blob/v3.4.1/src/tree/hist/sampler.cc#L201).
A matched seed need not produce matched subsamples. These controls isolate a
difference on this host; they do not assign every score change to one upstream commit.

## Refit costs and test scores

One compute thread per process. Different jobs shared the host. Wall time includes
startup, reading and saving; peak RSS includes libraries. Dense Rust fits also read
CSV, fit preprocessing and write checkpoints. Costs are medians, not paired speed
comparisons. For response time see the [separate saved-tree study](direct.md).

### TabRivet 5e70b7e

| Split | Metric | Reference | Refit | Exact files | Fit s | Peak MiB |
|---|---|---:|---:|---:|---:|---:|
| Cancer | ROC-AUC ↑ | 0.99603 ± 0.00047 | 0.99603 ± 0.00047 | 3/3 | 0.799 | 11.17 |
| Bank | AP ↑ | 0.43658 ± 0.00254 | 0.43658 ± 0.00254 | 3/3 | 2.029 | 12.56 |
| Bank + ramps | AP ↑ | 0.43967 ± 0.00018 | 0.43967 ± 0.00018 | 3/3 | 2.472 | 13.17 |
| 20 Newsgroups | Macro-F1 ↑ | 0.67768 ± 0.00025 | 0.67768 ± 0.00025 | 3/3 | 0.793 | 30.09 |
| IMDb | Accuracy ↑ | 0.88588 ± 0.00037 | 0.88588 ± 0.00037 | 3/3 | 0.428 | 83.77 |
| MovieLens 100K | RMSE ↓ | 0.95510 ± 0.00016 | 0.95510 ± 0.00016 | 3/3 | 3.697 | 24.62 |
| Bike Sharing | MAE ↓ | 104.65051 ± 4.22533 | 104.65051 ± 4.22533 | 3/3 | 1.445 | 11.97 |
| Bike Sharing + ramps | MAE ↓ | 63.93685 ± 0.03575 | 63.93685 ± 0.03575 | 3/3 | 1.492 | 12.53 |
| Housing | RMSE ↓ | 60,731.11 ± 503.26 | 60,731.11 ± 503.26 | 3/3 | 1.580 | 12.12 |
| Housing + ramps | RMSE ↓ | 52,683.55 ± 189.03 | 52,683.55 ± 189.03 | 3/3 | 1.993 | 14.22 |
| Concrete · random | RMSE ↓ | 6.34477 ± 0.34180 | 6.34477 ± 0.34180 | 3/3 | 1.398 | 11.14 |
| Concrete · random + ramps | RMSE ↓ | 5.82916 ± 0.18665 | 5.82916 ± 0.18665 | 3/3 | 0.805 | 11.94 |
| Concrete · grouped | RMSE ↓ | 5.57926 ± 0.01355 | 5.57926 ± 0.01355 | 3/3 | 2.186 | 11.28 |
| Concrete · grouped + ramps | RMSE ↓ | 5.53044 ± 0.43893 | 5.53044 ± 0.43893 | 3/3 | 0.768 | 12.05 |
| Adult | ROC-AUC ↑ | 0.91015 ± 0.00020 | 0.91015 ± 0.00020 | 3/3 | 2.005 | 12.56 |
| ECG5000 | Macro-F1 ↑ | 0.42982 ± 0.02362 | 0.42982 ± 0.02362 | 3/3 | 0.230 | 12.94 |
| Energy · heating | RMSE ↓ | 5.27191 ± 0.68706 | 5.27191 ± 0.68706 | 3/3 | 0.385 | 10.72 |
| Energy · cooling | RMSE ↓ | 5.98539 ± 0.82902 | 5.98539 ± 0.82902 | 3/3 | 0.431 | 10.89 |
| Ames · log price | RMSE ↓ | 0.14191 ± 0.00032 | 0.14191 ± 0.00032 | 3/3 | 0.472 | 15.86 |
| MolHIV | ROC-AUC ↑ | 0.73295 ± 0.02046 | 0.73295 ± 0.02046 | 3/3 | 2.117 | 14.45 |
| Olist | AP ↑ | 0.04624 | 0.04624 | 1/1 | 1.821 | 11.92 |

### TabRivet 6da4a14

| Split | Metric | Reference | Refit | Exact files | Fit s | Peak MiB |
|---|---|---:|---:|---:|---:|---:|
| Cancer | ROC-AUC ↑ | 0.99603 ± 0.00047 | 0.99603 ± 0.00047 | 3/3 | 0.757 | 11.20 |
| Bank | AP ↑ | 0.43658 ± 0.00254 | 0.43658 ± 0.00254 | 3/3 | 2.106 | 12.52 |
| Bank + ramps | AP ↑ | 0.43967 ± 0.00018 | 0.43967 ± 0.00018 | 3/3 | 2.351 | 13.20 |
| 20 Newsgroups | Macro-F1 ↑ | 0.67768 ± 0.00025 | 0.67768 ± 0.00025 | 3/3 | 0.803 | 30.56 |
| IMDb | Accuracy ↑ | 0.88588 ± 0.00037 | 0.88588 ± 0.00037 | 3/3 | 0.425 | 83.86 |
| MovieLens 100K | RMSE ↓ | 0.95510 ± 0.00016 | 0.95510 ± 0.00016 | 3/3 | 3.697 | 23.62 |
| Bike Sharing | MAE ↓ | 104.65051 ± 4.22533 | 104.65051 ± 4.22533 | 3/3 | 1.517 | 11.78 |
| Bike Sharing + ramps | MAE ↓ | 63.93685 ± 0.03575 | 63.93685 ± 0.03575 | 3/3 | 1.461 | 12.56 |
| Housing | RMSE ↓ | 60,731.11 ± 503.26 | 60,731.11 ± 503.26 | 3/3 | 1.598 | 12.09 |
| Housing + ramps | RMSE ↓ | 52,683.55 ± 189.03 | 52,683.55 ± 189.03 | 3/3 | 2.043 | 14.19 |
| Concrete · random | RMSE ↓ | 6.34477 ± 0.34180 | 6.34477 ± 0.34180 | 3/3 | 1.352 | 11.08 |
| Concrete · random + ramps | RMSE ↓ | 5.82916 ± 0.18665 | 5.82916 ± 0.18665 | 3/3 | 0.757 | 11.91 |
| Concrete · grouped | RMSE ↓ | 5.57926 ± 0.01355 | 5.57926 ± 0.01355 | 3/3 | 2.224 | 11.25 |
| Concrete · grouped + ramps | RMSE ↓ | 5.53044 ± 0.43893 | 5.53044 ± 0.43893 | 3/3 | 0.756 | 11.97 |
| Adult | ROC-AUC ↑ | 0.91015 ± 0.00020 | 0.91015 ± 0.00020 | 3/3 | 1.953 | 12.45 |
| ECG5000 | Macro-F1 ↑ | 0.42982 ± 0.02362 | 0.42982 ± 0.02362 | 3/3 | 0.218 | 12.44 |
| Energy · heating | RMSE ↓ | 5.27191 ± 0.68706 | 5.27191 ± 0.68706 | 3/3 | 0.419 | 10.97 |
| Energy · cooling | RMSE ↓ | 5.98539 ± 0.82902 | 5.98539 ± 0.82902 | 3/3 | 0.442 | 10.88 |
| Ames · log price | RMSE ↓ | 0.14191 ± 0.00032 | 0.14191 ± 0.00032 | 3/3 | 0.465 | 15.08 |
| MolHIV | ROC-AUC ↑ | 0.73295 ± 0.02046 | 0.73295 ± 0.02046 | 3/3 | 2.086 | 14.33 |
| Olist | AP ↑ | 0.04624 | 0.04624 | 1/1 | 1.817 | 11.92 |

### XGBoost 3.2.0

| Split | Metric | Reference | Refit | Exact files | Fit s | Peak MiB |
|---|---|---:|---:|---:|---:|---:|
| Cancer | ROC-AUC ↑ | 0.99361 ± 0.00122 | 0.99405 ± 0.00094 | 0/3 | 0.042 | 13.17 |
| Bank | AP ↑ | 0.46631 ± 0.00239 | 0.46522 ± 0.00464 | 0/3 | 0.362 | 68.69 |
| 20 Newsgroups | Macro-F1 ↑ | 0.55655 ± 0.00023 | 0.55541 ± 0.00208 | 0/3 | 112.024 | 614.53 |
| IMDb | Accuracy ↑ | 0.81384 ± 0.00054 | 0.81341 ± 0.00095 | 0/3 | 23.992 | 1351.66 |
| MovieLens 100K | RMSE ↓ | 1.06074 ± 0.00026 | 1.06086 ± 0.00010 | 0/3 | 0.878 | 26.27 |
| Bike Sharing | MAE ↓ | 63.29241 ± 1.22297 | 63.16788 ± 0.74186 | 0/3 | 0.118 | 16.92 |
| Housing | RMSE ↓ | 46,908.15 ± 170.00 | 46,850.54 ± 119.10 | 0/3 | 0.285 | 21.42 |
| Concrete · random | RMSE ↓ | 5.94398 ± 0.11264 | 5.61300 ± 0.25642 | 0/3 | 0.037 | 10.73 |
| Concrete · grouped | RMSE ↓ | 5.19900 ± 0.12620 | 5.02309 ± 0.06072 | 0/3 | 0.054 | 12.02 |
| Adult | ROC-AUC ↑ | 0.92702 ± 0.00011 | 0.92725 ± 0.00003 | 0/3 | 0.840 | 102.92 |
| ECG5000 | Macro-F1 ↑ | 0.53290 ± 0.00287 | 0.53313 ± 0.00038 | 0/3 | 0.574 | 32.00 |
| Energy · heating | RMSE ↓ | 12.84434 ± 1.23023 | 11.85641 ± 0.32120 | 0/3 | 0.033 | 10.73 |
| Energy · cooling | RMSE ↓ | 12.06443 ± 1.11458 | 11.19350 ± 0.27548 | 0/3 | 0.033 | 10.48 |
| Ames · log price | RMSE ↓ | 0.13882 ± 0.00258 | 0.13760 ± 0.00260 | 0/3 | 0.262 | 36.80 |
| MolHIV | ROC-AUC ↑ | 0.75370 ± 0.00497 | 0.75701 ± 0.00640 | 0/3 | 0.845 | 131.36 |
| Olist | AP ↑ | 0.07303 | 0.06899 | 0/1 | 0.935 | 86.05 |

### scikit-learn 1.7.2

| Split | Metric | Reference | Refit | Exact files | Fit s | Peak MiB |
|---|---|---:|---:|---:|---:|---:|
| Cancer | ROC-AUC ↑ | 0.99769 | 0.99769 | 1/1 | 1.074 | 150.00 |
| Bank | AP ↑ | 0.40991 | 0.40991 | 1/1 | 1.329 | 183.89 |
| 20 Newsgroups | Macro-F1 ↑ | 0.66092 | 0.66092 | 1/1 | 4.398 | 391.73 |
| IMDb | Accuracy ↑ | 0.88860 | 0.88860 | 1/1 | 1.584 | 217.30 |
| MovieLens 100K | RMSE ↓ | 0.96206 | 0.96206 | 1/1 | 1.410 | 152.33 |
| Bike Sharing | MAE ↓ | 160.66313 | 160.66313 | 1/1 | 1.348 | 149.91 |
| Housing | RMSE ↓ | 69,951.94 | 69,951.94 | 1/1 | 1.345 | 152.05 |
| Concrete · random | RMSE ↓ | 9.74465 | 9.74465 | 1/1 | 1.416 | 151.23 |
| Concrete · grouped | RMSE ↓ | 9.73890 | 9.73890 | 1/1 | 1.323 | 150.28 |
| Adult | ROC-AUC ↑ | 0.89244 | 0.89244 | 1/1 | 1.361 | 203.42 |
| ECG5000 | Macro-F1 ↑ | 0.49873 | 0.49873 | 1/1 | 1.183 | 149.92 |
| Energy · heating | RMSE ↓ | 3.86639 | 3.86639 | 1/1 | 1.731 | 150.47 |
| Energy · cooling | RMSE ↓ | 4.19507 | 4.19507 | 1/1 | 1.438 | 150.59 |
| Ames · log price | RMSE ↓ | 0.15042 | 0.15042 | 1/1 | 1.128 | 152.50 |
| MolHIV | ROC-AUC ↑ | 0.73265 | 0.73265 | 1/1 | 1.143 | 221.22 |
| Olist | AP ↑ | 0.06558 | 0.06558 | 1/1 | 1.310 | 203.06 |
