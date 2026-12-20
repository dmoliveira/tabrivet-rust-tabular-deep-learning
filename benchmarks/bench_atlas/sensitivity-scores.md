# How much does the test sample matter?

[Method](sensitivity.md) · [Aggregates](sensitivity.json) · [Original scores](scores.md) · [Replay](README.md)

**Positive favors TabRivet**, including for errors: +2 MAE means two fewer units of error.
Each cell shows the difference in mean test scores and the middle 95% of paired bootstrap
differences. A range spanning zero leaves the ordering uncertain. These are descriptive
ranges for fixed models, not confidence guarantees for new fits or new populations.

## Original recipe

Within each split all engines and seeds use the same 2,000 resamples of whole test units.
Skip draws with one label for AP and AUC. The arrows refer to the underlying metric.

| Split | Metric | Units | Skipped | vs XGBoost | vs sklearn |
|---|---|---:|---:|---:|---:|
| Cancer | ROC-AUC ↑ | 114 rows | 0 | +0.00243 [-0.00258, +0.01007] | -0.00165 [-0.00600, +0.00056] |
| Bank | AP ↑ | 9,043 rows | 0 | -0.02973 [-0.04338, -0.01585] | +0.02667 [+0.00971, +0.04390] |
| Card fraud | AP ↑ | 16 half-hour blocks | 0 | +0.01569 [+0.00051, +0.02963] | +0.02344 [-0.00591, +0.07886] |
| Forest Cover | Accuracy ↑ | 116,203 rows | 0 | +0.04576 [+0.04410, +0.04754] | +0.15997 [+0.15761, +0.16254] |
| Fashion-MNIST | Accuracy ↑ | 10,000 rows | 0 | +0.00023 [-0.00393, +0.00450] | +0.07267 [+0.06653, +0.07857] |
| HAR | Macro-F1 ↑ | 9 participants | 0 | +0.00339 [-0.01004, +0.01829] | -0.02930 [-0.04496, -0.01695] |
| 20 Newsgroups | Macro-F1 ↑ | 7,284 distinct vectors | 0 | +0.12113 [+0.10894, +0.13452] | +0.01676 [+0.01021, +0.02415] |
| IMDb | Accuracy ↑ | 24,799 distinct vectors | 0 | +0.07204 [+0.06735, +0.07719] | -0.00272 [-0.00543, -0.00007] |
| MovieLens 100K | RMSE ↓ | 459 users | 0 | +0.10564 [+0.09243, +0.11891] | +0.00695 [+0.00261, +0.01146] |
| Bike Sharing | MAE ↓ | 21 blocks of up to 168 hours | 0 | -41.35810 [-49.72057, -30.74791] | +56.01262 [+50.96371, +60.23884] |
| Housing | RMSE ↓ | 307 quarter-degree tiles | 0 | -13,822.96 [-15,829.14, -11,508.40] | +9,220.83 [+6,034.26, +12,264.93] |
| Concrete · random | RMSE ↓ | 160 mixtures | 0 | -0.40079 [-1.16032, +0.35381] | +3.39988 [+2.38037, +4.37014] |
| Concrete · grouped | RMSE ↓ | 86 mixtures | 0 | -0.38027 [-1.01029, +0.21760] | +4.15964 [+2.99903, +5.20893] |

## Six original ramp comparisons

| Split | Metric | vs XGBoost | vs original TabRivet |
|---|---|---:|---:|
| Bank | AP ↑ | -0.02664 [-0.03947, -0.01364] | +0.00310 [-0.00952, +0.01503] |
| Forest Cover | Accuracy ↑ | +0.08905 [+0.08718, +0.09093] | +0.04329 [+0.04196, +0.04462] |
| Bike Sharing | MAE ↓ | -0.64444 [-4.26593, +4.38474] | +40.71367 [+34.21538, +46.20869] |
| Housing | RMSE ↓ | -5,775.40 [-7,156.64, -4,436.25] | +8,047.56 [+5,911.88, +9,803.84] |
| Concrete · random | RMSE ↓ | +0.11482 [-0.42718, +0.67446] | +0.51561 [-0.01999, +1.02328] |
| Concrete · grouped | RMSE ↓ | -0.33144 [-1.25986, +0.49989] | +0.04883 [-0.66631, +0.72685] |

## Exploratory comparisons on known tests

The 32-unit networks use the original tree controls. Expanded uses the refitted
trees with the [same extra inputs](followup.md). Ramps change the neural encoding.

| Split | Metric | Recipe | vs XGBoost |
|---|---|---|---:|
| Cancer | ROC-AUC ↑ | Scalar 32 | +0.00320 [-0.00194, +0.01221] |
| Bike Sharing | MAE ↓ | Expanded | +3.69747 [-4.41402, +11.40030] |
| Housing | RMSE ↓ | Expanded | -2,882.74 [-4,349.90, -1,691.59] |
| Concrete · random | RMSE ↓ | Scalar 32 | -0.90845 [-1.70073, -0.16069] |
| Concrete · random | RMSE ↓ | Ramps 32 | +0.29278 [-0.27092, +0.87114] |
| Concrete · random | RMSE ↓ | Expanded | -0.59764 [-1.23378, +0.00361] |
| Concrete · grouped | RMSE ↓ | Scalar 32 | -0.74027 [-1.35521, -0.12548] |
| Concrete · grouped | RMSE ↓ | Ramps 32 | -0.21857 [-1.28365, +0.77351] |
| Concrete · grouped | RMSE ↓ | Expanded | -0.59319 [-1.31192, +0.13683] |

## Which mixtures did the models see?

Mean RMSE ↓ in MPa across three seeds. A mixture ignores age. Exact matches also
require the same age. The grouped test uses a different split of the same 1,030 rows.

| Split | Mixture | Rows | Mixtures | Exact | XGBoost | Scalar 64 | Scalar 32 | Ramps 64 | Ramps 32 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Concrete · random | In fit | 125 | 90 | 8 | 5.67268 | 6.27908 | 6.95476 | 5.44526 | 5.19607 |
| Concrete · random | Validation only | 25 | 16 | 1 | 6.32015 | 5.87182 | 6.23541 | 6.23878 | 6.32647 |
| Concrete · random | New | 56 | 54 | 0 | 6.34612 | 6.67499 | 6.87820 | 6.41445 | 6.26849 |
| Concrete · grouped | New | 195 | 86 | 0 | 5.19900 | 5.57926 | 5.93927 | 5.53044 | 5.41756 |
