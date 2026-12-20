# Bench Atlas · scores and costs

[Study and replay](README.md) · [Per-fit evidence](results.json) · [Interactive chart](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/bench-atlas.html)

Scores are test means ± population SD across 42, 7 and 123. No ± means one fit.
Costs are medians over processes, including medians of the within-process percentiles.
RSS = lifetime process peak in MiB; training and serving use different processes.
Latencies are µs **per request**, p50 / p95 / p99. XGBoost creates a fresh DMatrix;
sklearn includes Python. Native dense training includes CSV and checkpoint I/O.
See the [protocol](../bench-atlas-protocol.md) before comparing times.
† A serving score exceeded tolerance; do not use a flagged measurement to claim a latency win.
ECG follow-up reuses the original controls. Dashes indicate unavailable measures.

[Paired changes](#paired-changes) · [Test slices](#who-was-scored) · [Cold start](#model-and-first-request) · [Preparation](#input-preparation) · [All 50 sources](#catalogue-coverage) · [In-place serving](#in-place-requests) · [HIGGS](#higgs-dense-follow-up)

## Which model led on the original exports?

Each of the 12 original tests counts once, using the primary score and
the original TabRivet recipe. This excludes ramps, grouped Concrete and
follow-ups. A higher mean need not be a reliable lead.

* **TabRivet · 5**: Card fraud, Forest Cover, Fashion-MNIST, 20 Newsgroups, MovieLens 100K.
* **XGBoost · 4**: Bank, Bike Sharing, Housing, Concrete · random.
* **sklearn · 3**: Cancer, HAR, IMDb.

On Fashion-MNIST the difference was smaller than the seed variation.
The [per-fit scores](results.json) show how the ordering changes.

Across all supervised splits, count each primary-score lead once per split.
These are not independent votes: for example, ESC-50 contributes five folds.

| Splits | TabRivet | XGBoost | sklearn |
|---|---:|---:|---:|
| Prepared exports and grouped Concrete | 5 | 5 | 3 |
| Additional three-seed tasks | 0 | 4 | 2 |
| Scale screen · one seed | 4 | 11 | 0 |
| All 34 splits | 9 | 20 | 5 |

## Prepared exports and grouped Concrete

| Task · metric | Engine | Score | Accuracy ↑ | Log loss ↓ | Fit s | Fit MiB | Serve MiB | 1 row µs | 64 rows µs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Cancer · ROC-AUC ↑ | TabRivet | 0.99603 ± 0.00047 | 0.97661 | 0.07391 | 0.732 | 11.72 | 2.80 | 1.375 / 1.500 / 1.542 | 75.959 / 85.792 / 146.000 |
| Cancer · ROC-AUC ↑ | XGBoost | 0.99361 ± 0.00122 | 0.95906 | 0.09635 | 0.070 | 14.28 | 6.81 | 16.292 / 20.208 / 48.833 | 114.209 / 140.791 / 207.625 |
| Cancer · ROC-AUC ↑ | Ridge | 0.99769 | 0.98246 | — | 1.654 | 146.17 | 145.64 | 30.291 / 44.250 / 146.541 | 34.917 / 103.000 / 132.833 |
| Bank · AP ↑ | TabRivet | 0.43658 ± 0.00254 | 0.89576 | 0.28794 | 1.396 | 12.41 | 2.81 | 1.000 / 1.084 / 1.167 | 57.417 / 58.292 / 60.625 |
| Bank · AP ↑ | TabRivet + ramps | 0.43967 ± 0.00018 | 0.89402 | 0.28647 | 2.273 | 13.36 | 2.86 | 1.208 / 1.375 / 1.459 | 68.709 / 74.000 / 87.125 |
| Bank · AP ↑ | XGBoost | 0.46631 ± 0.00239 | 0.89531 | 0.28049 | 0.753 | 66.11 | 7.77 | 14.333 / 17.041 / 22.958 | 132.667 / 139.458 / 193.083 |
| Bank · AP ↑ | Ridge | 0.40991 | 0.89329 | — | 2.709 | 181.41 | 145.22 | 17.834 / 19.375 / 28.000 | 19.875 / 23.000 / 24.708 |
| Card fraud · AP ↑ | TabRivet | 0.81504 ± 0.00480 | 0.99956 | 0.00277 | 12.535 | 12.78 | 2.81 | 1.375 / 1.500 / 1.875 | 76.375 / 135.458 / 197.917 |
| Card fraud · AP ↑ | XGBoost | 0.79934 ± 0.00534 | 0.99959 | 0.00251 | 7.153 | 280.11 | 7.06 | 16.125 / 23.291 / 69.125 | 150.875 / 408.875 / 1416.917 |
| Card fraud · AP ↑ | Ridge | 0.79159 | 0.99882 | — | 4.672 | 336.66 | 145.41 | 29.000 / 33.458 / 54.500 | 34.333 / 37.834 / 39.875 |
| Forest Cover · Accuracy ↑ | TabRivet | 0.85986 ± 0.00083 | 0.85986 | 0.34378 | 17.411 | 13.42 | 2.91 | 1.791 / 1.958 / 2.084 | 99.083 / 304.167 / 773.375 |
| Forest Cover · Accuracy ↑ | TabRivet + ramps | 0.90315 ± 0.00093 | 0.90315 | 0.24446 | 31.716 | 16.80 | 3.11 | 2.958 / 3.334 / 4.667 | 171.791 / 480.333 / 1136.583 |
| Forest Cover · Accuracy ↑ | XGBoost | 0.81410 ± 0.00179 | 0.81410 | 0.44658 | 83.678 | 914.64 | 16.81 | 69.625 / 229.125 / 824.708 | 1082.208 / 11600.208 / 21611.583 |
| Forest Cover · Accuracy ↑ | Ridge † | 0.69989 | 0.69989 | — | 6.358 | 874.39 | 145.23 | 29.417 / 37.209 / 113.375 | 41.042 / 43.500 / 105.541 |
| Fashion-MNIST · Accuracy ↑ | TabRivet | 0.88527 ± 0.00291 | 0.88527 | 0.33900 | 23.431 | 41.75 | 4.69 | 7.958 / 11.125 / 11.666 | 531.500 / 592.958 / 648.709 |
| Fashion-MNIST · Accuracy ↑ | XGBoost | 0.88503 ± 0.00085 | 0.88503 | 0.31383 | 464.063 | 2069.66 | 25.56 | 80.667 / 96.417 / 141.833 | 2149.583 / 2493.333 / 2632.417 |
| Fashion-MNIST · Accuracy ↑ | Ridge | 0.81260 | 0.81260 | — | 21.976 | 1374.31 | 145.84 | 30.667 / 72.916 / 124.500 | 73.041 / 128.833 / 169.084 |
| HAR · Macro-F1 ↑ | TabRivet | 0.93921 ± 0.00263 | 0.93983 | 0.20044 | 4.153 | 31.06 | 4.09 | 4.709 / 5.667 / 5.833 | 315.208 / 337.375 / 359.000 |
| HAR · Macro-F1 ↑ | XGBoost | 0.93581 ± 0.00154 | 0.93802 | 0.17311 | 32.772 | 430.17 | 13.66 | 44.167 / 52.625 / 68.917 | 751.250 / 912.958 / 1059.583 |
| HAR · Macro-F1 ↑ | Ridge | 0.96850 | 0.96810 | — | 5.816 | 245.39 | 145.06 | 18.750 / 21.208 / 24.334 | 39.708 / 40.459 / 42.583 |
| 20 Newsgroups · Macro-F1 ↑ | TabRivet | 0.67768 ± 0.00025 | 0.69003 | 1.23374 | 2.205 | 31.42 | 8.67 | 0.959 / 2.333 / 2.542 | 55.792 / 60.000 / 62.916 |
| 20 Newsgroups · Macro-F1 ↑ | XGBoost | 0.55655 ± 0.00023 | 0.56479 | 1.64810 | 209.553 | 598.27 | 19.03 | 128.750 / 222.333 / 1032.208 | 4946.792 / 14578.208 / 33994.750 |
| 20 Newsgroups · Macro-F1 ↑ | Logistic | 0.66092 | 0.67724 | 1.63518 | 10.135 | 390.89 | 156.20 | 566.375 / 1078.042 / 3258.083 | 818.708 / 3100.167 / 14075.959 |
| IMDb · Accuracy ↑ | TabRivet | 0.88588 ± 0.00037 | 0.88588 | 0.27421 | 0.948 | 85.41 | 6.47 | 0.417 / 1.459 / 1.875 | 21.667 / 45.458 / 140.333 |
| IMDb · Accuracy ↑ | XGBoost | 0.81384 ± 0.00054 | 0.81384 | 0.43158 | 56.961 | 1446.09 | 7.91 | 32.917 / 39.916 / 77.625 | 576.417 / 2146.542 / 2488.666 |
| IMDb · Accuracy ↑ | Logistic | 0.88860 | 0.88860 | 0.31999 | 5.456 | 217.16 | 146.17 | 41.584 / 127.583 / 375.834 | 52.458 / 144.875 / 272.292 |
| MovieLens 100K · RMSE ↓ | TabRivet | 0.95510 ± 0.00016 | — | — | 5.131 | 26.91 | 3.38 | 0.125 / 0.167 / 0.167 | 2.458 / 2.500 / 2.541 |
| MovieLens 100K · RMSE ↓ | XGBoost | 1.06074 ± 0.00026 | — | — | 1.353 | 27.05 | 7.83 | 16.791 / 18.833 / 25.167 | 231.417 / 291.125 / 339.834 |
| MovieLens 100K · RMSE ↓ | Ridge | 0.96206 | — | — | 1.620 | 149.17 | 145.70 | 13.209 / 14.125 / 17.541 | 13.250 / 13.584 / 15.667 |
| Bike Sharing · MAE ↓ | TabRivet | 104.65051 ± 4.22533 | — | — | 1.332 | 11.97 | 2.70 | 0.916 / 1.041 / 1.083 | 52.125 / 53.917 / 62.292 |
| Bike Sharing · MAE ↓ | TabRivet + ramps | 63.93685 ± 0.03575 | — | — | 1.257 | 12.59 | 2.73 | 1.000 / 1.125 / 1.208 | 58.667 / 62.250 / 69.959 |
| Bike Sharing · MAE ↓ | XGBoost | 63.29241 ± 1.22297 | — | — | 0.210 | 15.62 | 8.64 | 14.542 / 17.625 / 39.458 | 116.000 / 121.625 / 162.375 |
| Bike Sharing · MAE ↓ | Ridge | 160.66313 | — | — | 2.190 | 145.66 | 145.53 | 16.958 / 17.875 / 23.000 | 17.167 / 25.333 / 95.584 |
| Housing · RMSE ↓ | TabRivet | 60,731.11 ± 503.25960 | — | — | 1.247 | 11.77 | 2.70 | 0.708 / 0.792 / 0.834 | 42.500 / 45.084 / 56.834 |
| Housing · RMSE ↓ | TabRivet + ramps | 52,683.55 ± 189.03183 | — | — | 1.593 | 13.50 | 2.91 | 1.167 / 1.375 / 1.667 | 65.792 / 70.584 / 78.209 |
| Housing · RMSE ↓ | XGBoost | 46,908.15 ± 170.00157 | — | — | 0.527 | 23.88 | 9.36 | 13.417 / 14.000 / 15.541 | 139.291 / 148.334 / 171.125 |
| Housing · RMSE ↓ | Ridge | 69,951.94 | — | — | 2.114 | 146.94 | 145.44 | 13.084 / 13.708 / 16.000 | 13.458 / 14.125 / 15.917 |
| Concrete · random · RMSE ↓ | TabRivet | 6.34477 ± 0.34180 | — | — | 0.821 | 11.25 | 2.73 | 1.125 / 1.209 / 1.334 | 58.875 / 77.375 / 108.917 |
| Concrete · random · RMSE ↓ | TabRivet + ramps | 5.82916 ± 0.18665 | — | — | 0.617 | 12.41 | 2.89 | 1.500 / 1.667 / 1.917 | 81.208 / 85.416 / 154.083 |
| Concrete · random · RMSE ↓ | XGBoost | 5.94398 ± 0.11264 | — | — | 0.062 | 11.22 | 6.50 | 12.959 / 15.167 / 42.667 | 57.833 / 98.500 / 156.292 |
| Concrete · random · RMSE ↓ | Ridge | 9.74465 | — | — | 3.225 | 145.69 | 145.62 | 20.584 / 52.292 / 138.000 | 19.958 / 30.667 / 110.875 |
| Concrete · grouped · RMSE ↓ | TabRivet | 5.57926 ± 0.01355 | — | — | 1.397 | 11.09 | 2.72 | 0.875 / 1.000 / 1.042 | 52.375 / 54.250 / 66.709 |
| Concrete · grouped · RMSE ↓ | TabRivet + ramps | 5.53044 ± 0.43893 | — | — | 0.483 | 11.88 | 2.84 | 1.250 / 1.334 / 1.458 | 72.500 / 73.334 / 76.292 |
| Concrete · grouped · RMSE ↓ | XGBoost | 5.19900 ± 0.12620 | — | — | 0.106 | 12.53 | 7.33 | 11.250 / 11.667 / 12.000 | 76.541 / 81.750 / 114.750 |
| Concrete · grouped · RMSE ↓ | Ridge | 9.73890 | — | — | 2.419 | 145.94 | 145.91 | 19.167 / 20.041 / 25.083 | 19.500 / 20.000 / 20.333 |

## Additional three-seed tasks

| Task · metric | Engine | Score | Accuracy ↑ | Log loss ↓ | Fit s | Fit MiB | Serve MiB | 1 row µs | 64 rows µs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Adult · ROC-AUC ↑ | TabRivet | 0.91015 ± 0.00020 | 0.85793 | 0.31050 | 3.074 | 13.08 | 2.88 | 1.292 / 1.500 / 1.583 | 70.209 / 78.834 / 99.166 |
| Adult · ROC-AUC ↑ | XGBoost | 0.92702 ± 0.00011 | 0.87321 | 0.27735 | 1.097 | 101.20 | 8.75 | 23.250 / 26.667 / 43.000 | 242.667 / 287.791 / 337.459 |
| Adult · ROC-AUC ↑ | Ridge | 0.89244 | 0.84258 | — | 1.509 | 198.48 | 146.28 | 28.208 / 46.000 / 145.041 | 35.500 / 36.250 / 38.541 |
| ECG5000 · Macro-F1 ↑ | TabRivet | 0.42982 ± 0.02362 | 0.92237 | 0.32423 | 0.198 | 13.97 | 3.11 | 2.625 / 3.000 / 4.834 | 146.208 / 170.375 / 187.500 |
| ECG5000 · Macro-F1 ↑ | XGBoost | 0.53290 ± 0.00287 | 0.92719 | 0.25100 | 0.732 | 33.78 | 7.78 | 23.416 / 27.166 / 31.708 | 275.792 / 315.083 / 362.167 |
| ECG5000 · Macro-F1 ↑ | Ridge | 0.49873 | 0.92778 | — | 1.433 | 145.75 | 146.31 | 22.416 / 23.166 / 24.958 | 30.625 / 31.625 / 35.042 |
| Energy · heating · RMSE ↓ | TabRivet | 5.27191 ± 0.68706 | — | — | 0.245 | 11.17 | 2.70 | 1.000 / 1.125 / 1.167 | 58.667 / 59.750 / 63.334 |
| Energy · heating · RMSE ↓ | XGBoost | 12.84434 ± 1.23023 | — | — | 0.023 | 10.83 | 7.33 | 15.541 / 18.958 / 22.166 | 86.250 / 95.250 / 136.041 |
| Energy · heating · RMSE ↓ | Ridge | 3.86639 | — | — | 1.258 | 146.34 | 146.31 | 19.250 / 19.708 / 21.000 | 19.708 / 20.250 / 20.375 |
| Energy · cooling · RMSE ↓ | TabRivet | 5.98539 ± 0.82902 | — | — | 0.254 | 11.22 | 2.70 | 1.000 / 1.166 / 1.208 | 57.958 / 61.875 / 72.416 |
| Energy · cooling · RMSE ↓ | XGBoost | 12.06443 ± 1.11458 | — | — | 0.025 | 10.92 | 7.39 | 13.500 / 14.666 / 16.250 | 88.416 / 124.167 / 167.125 |
| Energy · cooling · RMSE ↓ | Ridge | 4.19507 | — | — | 1.433 | 145.42 | 145.27 | 19.500 / 26.125 / 56.417 | 19.791 / 20.584 / 23.750 |
| Ames · log price · RMSE ↓ | TabRivet | 0.14191 ± 0.00032 | — | — | 0.418 | 16.17 | 3.36 | 2.041 / 2.291 / 2.417 | 102.792 / 120.125 / 145.875 |
| Ames · log price · RMSE ↓ | XGBoost | 0.13882 ± 0.00258 | — | — | 0.347 | 37.88 | 7.97 | 20.625 / 24.167 / 35.916 | 285.917 / 309.083 / 339.708 |
| Ames · log price · RMSE ↓ | Ridge | 0.15042 | — | — | 1.436 | 148.03 | 146.20 | 25.000 / 29.875 / 109.000 | 31.084 / 38.875 / 144.584 |
| MolHIV · ROC-AUC ↑ | TabRivet | 0.73295 ± 0.02046 | 0.96977 | 0.12148 | 2.363 | 14.38 | 2.97 | 1.583 / 1.667 / 1.709 | 98.166 / 103.583 / 119.458 |
| MolHIV · ROC-AUC ↑ | XGBoost | 0.75370 ± 0.00497 | 0.97026 | 0.11949 | 1.101 | 123.88 | 7.72 | 18.708 / 23.208 / 122.541 | 182.750 / 334.333 / 789.959 |
| MolHIV · ROC-AUC ↑ | Ridge | 0.73265 | 0.96839 | — | 1.713 | 219.08 | 146.19 | 22.792 / 27.166 / 53.084 | 26.125 / 30.375 / 127.000 |

## Scale screen · one seed

| Task · metric | Engine | Score | Accuracy ↑ | Log loss ↓ | Fit s | Fit MiB | Serve MiB | 1 row µs | 64 rows µs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Home Credit · ROC-AUC ↑ | TabRivet | 0.75011 | 0.91917 | 0.24929 | 21.397 | 19.02 | 3.22 | 2.458 / 2.625 / 2.750 | 142.792 / 250.792 / 2846.375 |
| Home Credit · ROC-AUC ↑ | XGBoost | 0.76097 | 0.91956 | 0.24497 | 80.986 | 1709.47 | 9.62 | 26.875 / 31.792 / 71.042 | 464.875 / 996.125 / 4244.833 |
| Home Credit · ROC-AUC ↑ | Ridge | 0.74859 | 0.91927 | — | 8.163 | 1372.42 | 146.19 | 28.500 / 31.125 / 136.500 | 41.292 / 98.084 / 5367.167 |
| Santander · ROC-AUC ↑ | TabRivet | 0.85157 | 0.91148 | 0.23907 | 22.637 | 19.92 | 3.25 | 3.167 / 3.792 / 4.000 | 203.875 / 337.292 / 1557.375 |
| Santander · ROC-AUC ↑ | XGBoost | 0.87050 | 0.91260 | 0.23136 | 48.318 | 1337.28 | 10.30 | 31.375 / 38.334 / 42.500 | 479.917 / 4868.333 / 9956.000 |
| Santander · ROC-AUC ↑ | Ridge | 0.85963 | 0.90170 | — | 2.497 | 982.55 | 146.31 | 30.084 / 39.833 / 82.875 | 41.334 / 89.834 / 148.250 |
| Porto Seguro · Gini ↑ | TabRivet | 0.25823 | 0.96353 | 0.15293 | 23.420 | 15.55 | 3.23 | 1.750 / 1.875 / 2.084 | 100.500 / 277.542 / 9850.375 |
| Porto Seguro · Gini ↑ | XGBoost | 0.27668 | 0.96356 | 0.15204 | 36.886 | 2431.33 | 8.20 | 18.000 / 22.084 / 23.166 | 282.166 / 315.333 / 353.375 |
| Porto Seguro · Gini ↑ | Ridge | 0.26050 | 0.96355 | — | 14.198 | 1970.41 | 146.61 | 28.375 / 31.625 / 79.375 | 39.291 / 50.375 / 218.792 |
| IEEE-CIS · ROC-AUC ↑ | TabRivet | 0.84669 | 0.96931 | 0.11291 | 26.471 | 13.70 | 2.92 | 1.583 / 1.708 / 1.833 | 87.083 / 118.459 / 252.375 |
| IEEE-CIS · ROC-AUC ↑ | XGBoost | 0.88695 | 0.97332 | 0.09665 | 37.703 | 1062.45 | 9.59 | 27.500 / 34.458 / 72.834 | 351.000 / 5056.959 / 8342.875 |
| IEEE-CIS · ROC-AUC ↑ | Ridge | 0.77125 | 0.96649 | — | 8.702 | 942.70 | 146.22 | 28.333 / 90.333 / 313.458 | 36.708 / 230.833 / 501.917 |
| Rossmann · RMSPE ↓ | TabRivet | 0.19888 | — | — | 26.939 | 12.59 | 2.86 | 1.291 / 1.417 / 3.458 | 65.959 / 105.833 / 151.792 |
| Rossmann · RMSPE ↓ | XGBoost | 0.40451 | — | — | 17.985 | 1773.30 | 7.23 | 14.000 / 27.709 / 71.625 | 152.500 / 193.833 / 230.417 |
| Rossmann · RMSPE ↓ | Ridge | 0.48470 | — | — | 5.358 | 1247.22 | 146.45 | 25.000 / 70.417 / 333.500 | 31.500 / 73.041 / 115.583 |
| Olist · AP ↑ | TabRivet | 0.04624 | 0.94740 | 0.22353 | 3.248 | 12.38 | 2.75 | 1.167 / 1.333 / 1.416 | 69.917 / 71.458 / 116.875 |
| Olist · AP ↑ | XGBoost | 0.07303 | 0.94729 | 0.20624 | 1.899 | 82.12 | 8.45 | 22.250 / 27.333 / 29.583 | 197.958 / 254.125 / 345.750 |
| Olist · AP ↑ | Ridge | 0.06558 | 0.94740 | — | 2.560 | 200.02 | 145.84 | 29.792 / 65.833 / 193.041 | 31.958 / 38.041 / 73.417 |
| Yellow Taxi · MAE ↓ | TabRivet | 460.64851 | — | — | 82.771 | 11.86 | 2.78 | 1.542 / 1.750 / 13.625 | 81.292 / 155.875 / 280.166 |
| Yellow Taxi · MAE ↓ | XGBoost | 459.49557 | — | — | 91.264 | 2194.42 | 7.02 | 13.834 / 17.375 / 20.792 | 114.375 / 164.042 / 251.875 |
| Yellow Taxi · MAE ↓ | Ridge | 493.30886 | — | — | 12.592 | 1355.09 | 145.98 | 27.041 / 38.292 / 353.583 | 29.000 / 92.958 / 649.667 |
| RelBench churn · ROC-AUC ↑ | TabRivet | 0.64933 | 0.66887 | 0.61994 | 167.749 | 11.41 | 2.72 | 1.208 / 1.459 / 3.500 | 60.416 / 62.000 / 99.500 |
| RelBench churn · ROC-AUC ↑ | XGBoost | 0.64895 | 0.66705 | 0.62143 | 33.867 | 1001.67 | 6.81 | 12.750 / 15.042 / 34.542 | 69.083 / 107.583 / 151.500 |
| RelBench churn · ROC-AUC ↑ | Ridge | 0.63095 | 0.66049 | — | 2.833 | 1114.58 | 145.05 | 29.167 / 68.959 / 131.167 | 30.375 / 48.708 / 114.958 |
| CIFAR-10 · Accuracy ↑ | TabRivet | 0.53690 | 0.53690 | 1.31195 | 10.085 | 20.83 | 3.27 | 3.375 / 3.459 / 3.541 | 202.416 / 278.334 / 779.041 |
| CIFAR-10 · Accuracy ↑ | XGBoost | 0.48900 | 0.48900 | 1.51192 | 110.179 | 521.61 | 18.08 | 78.375 / 106.166 / 184.834 | 1003.584 / 3043.083 / 8933.667 |
| CIFAR-10 · Accuracy ↑ | Ridge | 0.40660 | 0.40660 | — | 8.545 | 401.45 | 146.42 | 28.959 / 29.834 / 31.625 | 44.916 / 45.834 / 46.375 |
| OGBN-Arxiv · Accuracy ↑ | TabRivet | 0.54085 | 0.54085 | 1.54251 | 19.258 | 17.33 | 3.16 | 3.167 / 3.500 / 3.833 | 206.042 / 259.417 / 493.541 |
| OGBN-Arxiv · Accuracy ↑ | XGBoost | 0.48337 | 0.48337 | 1.86092 | 187.113 | 605.52 | 35.86 | 275.208 / 539.875 / 1296.417 | 2492.084 / 4527.750 / 8959.000 |
| OGBN-Arxiv · Accuracy ↑ | Ridge | 0.46886 | 0.46886 | — | 7.923 | 564.23 | 146.30 | 31.125 / 33.750 / 41.958 | 44.584 / 59.041 / 206.708 |
| ESC-50 · fold 1 · Accuracy ↑ | TabRivet | 0.29750 | 0.29750 | 2.53187 | 0.775 | 16.61 | 3.33 | 3.959 / 4.250 / 4.417 | 241.416 / 323.167 / 744.875 |
| ESC-50 · fold 1 · Accuracy ↑ | XGBoost | 0.35500 | 0.35500 | 2.46842 | 42.259 | 106.70 | 40.89 | 373.125 / 605.167 / 1899.667 | 4366.125 / 14608.292 / 34593.750 |
| ESC-50 · fold 1 · Accuracy ↑ | Ridge | 0.25750 | 0.25750 | — | 3.508 | 154.78 | 146.34 | 32.709 / 134.250 / 6069.541 | 51.875 / 114.917 / 497.041 |
| ESC-50 · fold 2 · Accuracy ↑ | TabRivet | 0.32000 | 0.32000 | 2.59100 | 1.124 | 16.72 | 3.25 | 4.041 / 4.375 / 4.708 | 245.500 / 505.083 / 2079.583 |
| ESC-50 · fold 2 · Accuracy ↑ | XGBoost | 0.36500 | 0.36500 | 2.40556 | 45.922 | 74.00 | 46.25 | 427.709 / 638.125 / 1042.667 | 4812.333 / 8295.292 / 18073.583 |
| ESC-50 · fold 2 · Accuracy ↑ | Ridge | 0.26250 | 0.26250 | — | 3.720 | 153.39 | 145.89 | 35.292 / 343.250 / 1947.458 | 52.416 / 378.791 / 1802.166 |
| ESC-50 · fold 3 · Accuracy ↑ | TabRivet | 0.34750 | 0.34750 | 2.37376 | 1.312 | 17.50 | 3.31 | 4.708 / 5.250 / 16.916 | 288.292 / 483.667 / 698.917 |
| ESC-50 · fold 3 · Accuracy ↑ | XGBoost | 0.42000 | 0.42000 | 2.21697 | 59.575 | 92.98 | 56.38 | 1471.042 / 27423.375 / 87588.334 | 16751.625 / 99511.709 / 156091.584 |
| ESC-50 · fold 3 · Accuracy ↑ | Ridge | 0.23250 | 0.23250 | — | 19.309 | 152.31 | 145.38 | 33.666 / 78.916 / 247.584 | 53.041 / 154.250 / 1345.250 |
| ESC-50 · fold 4 · Accuracy ↑ | TabRivet | 0.34000 | 0.34000 | 2.38397 | 3.353 | 16.56 | 3.25 | 4.083 / 4.500 / 6.208 | 249.625 / 4146.125 / 7764.500 |
| ESC-50 · fold 4 · Accuracy ↑ | XGBoost | 0.42000 | 0.42000 | 2.07655 | 67.688 | 111.03 | 44.62 | 481.750 / 999.708 / 2425.000 | 5136.541 / 10386.083 / 15997.000 |
| ESC-50 · fold 4 · Accuracy ↑ | Ridge | 0.28250 | 0.28250 | — | 3.895 | 154.62 | 146.16 | 36.375 / 127.292 / 1150.791 | 55.666 / 152.875 / 341.500 |
| ESC-50 · fold 5 · Accuracy ↑ | TabRivet | 0.36750 | 0.36750 | 2.42252 | 2.155 | 17.92 | 3.28 | 4.041 / 4.750 / 4.875 | 241.291 / 310.417 / 331.000 |
| ESC-50 · fold 5 · Accuracy ↑ | XGBoost | 0.39500 | 0.39500 | 2.34655 | 67.643 | 123.30 | 56.12 | 562.916 / 723.875 / 960.000 | 5465.500 / 6480.208 / 8201.417 |
| ESC-50 · fold 5 · Accuracy ↑ | Ridge | 0.25000 | 0.25000 | — | 2.855 | 154.02 | 145.88 | 32.000 / 36.917 / 79.000 | 50.875 / 105.792 / 194.208 |

## Exploratory follow-up · known tests

| Task · metric | Engine | Score | Accuracy ↑ | Log loss ↓ | Fit s | Fit MiB | Serve MiB | 1 row µs | 64 rows µs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ECG5000 · Macro-F1 ↑ | TabRivet | 0.57400 ± 0.02042 | 0.93430 | 0.30681 | 0.413 | 13.83 | 3.14 | 3.458 / 3.708 / 4.333 | 196.667 / 770.875 / 3278.291 |
| ECG5000 · Macro-F1 ↑ | XGBoost | 0.53290 ± 0.00287 | 0.92719 | 0.25100 | 0.732 | 33.78 | 7.78 | 23.416 / 27.166 / 31.708 | 275.792 / 315.083 / 362.167 |
| ECG5000 · Macro-F1 ↑ | Ridge | 0.49873 | 0.92778 | — | 1.433 | 145.75 | 146.31 | 22.416 / 23.166 / 24.958 | 30.625 / 31.625 / 35.042 |
| Bike Sharing · MAE ↓ | TabRivet | 60.40174 ± 3.67932 | — | — | 1.985 | 12.73 | 2.83 | 1.167 / 1.292 / 1.375 | 63.209 / 73.750 / 124.875 |
| Bike Sharing · MAE ↓ | XGBoost | 64.09921 ± 1.02582 | — | — | 0.662 | 47.69 | 9.31 | 26.875 / 40.292 / 138.584 | 289.291 / 413.625 / 765.375 |
| Bike Sharing · MAE ↓ | Ridge | 93.39391 | — | — | 3.581 | 158.73 | 145.67 | 25.125 / 64.709 / 146.667 | 31.041 / 31.875 / 33.125 |
| Concrete · random · RMSE ↓ | TabRivet | 5.69887 ± 0.17625 | — | — | 0.491 | 11.50 | 2.72 | 1.167 / 1.292 / 1.416 | 62.875 / 70.584 / 204.250 |
| Concrete · random · RMSE ↓ | XGBoost | 5.10123 ± 0.05636 | — | — | 0.124 | 14.95 | 6.67 | 13.042 / 17.208 / 49.917 | 76.541 / 146.042 / 215.375 |
| Concrete · random · RMSE ↓ | Ridge | 6.38314 | — | — | 2.963 | 145.73 | 145.09 | 24.583 / 34.667 / 168.083 | 25.167 / 26.833 / 28.041 |
| Concrete · grouped · RMSE ↓ | TabRivet | 5.18729 ± 0.12435 | — | — | 1.066 | 11.36 | 2.70 | 1.167 / 1.375 / 14.583 | 63.292 / 114.583 / 325.667 |
| Concrete · grouped · RMSE ↓ | XGBoost | 4.59410 ± 0.13245 | — | — | 0.274 | 16.16 | 7.09 | 16.584 / 49.708 / 167.250 | 113.375 / 362.209 / 1160.459 |
| Concrete · grouped · RMSE ↓ | Ridge | 6.49875 | — | — | 4.923 | 145.66 | 146.58 | 25.292 / 87.584 / 444.250 | 27.625 / 196.792 / 1584.208 |
| Housing · RMSE ↓ | TabRivet | 46,756.47 ± 1,494.29 | — | — | 6.666 | 13.19 | 2.86 | 1.584 / 1.709 / 1.791 | 90.125 / 117.875 / 141.458 |
| Housing · RMSE ↓ | XGBoost | 43,873.73 ± 68.73361 | — | — | 4.454 | 49.77 | 9.55 | 26.667 / 41.625 / 128.750 | 340.625 / 1410.917 / 3535.833 |
| Housing · RMSE ↓ | Ridge | 65,059.21 | — | — | 4.123 | 158.72 | 146.05 | 26.000 / 101.708 / 269.500 | 32.875 / 54.875 / 140.667 |

## In-place requests

[CPU C API](direct.md) · [78 worker records](direct.json). Identical tree models and
probe rows to the prepared comparison. No DMatrix per request. Both versions
matched the original tree outputs on every call. Times are median µs per
request. The original paths and in-place paths ran under different host loads.
Do not infer a version speedup from this table.

| Task | XGBoost in-place | Peak MiB | Cold µs | 1 row p50 / p95 / p99 | 64 rows p50 / p95 / p99 |
|---|---|---:|---:|---:|---:|
| Cancer | 3.4.1 | 5.94 | 164.709 | 14.375 / 16.166 / 20.542 | 69.875 / 75.750 / 107.958 |
| Cancer | 3.2.0 | 5.67 | 162.750 | 18.375 / 22.875 / 68.250 | 72.709 / 113.458 / 173.500 |
| Bank | 3.4.1 | 6.83 | 103.792 | 16.333 / 18.041 / 39.958 | 118.167 / 142.041 / 211.417 |
| Bank | 3.2.0 | 6.59 | 162.292 | 39.500 / 43.750 / 103.917 | 122.125 / 181.000 / 210.708 |
| Card fraud | 3.4.1 | 6.16 | 98.541 | 14.916 / 16.042 / 20.583 | 108.625 / 209.375 / 451.458 |
| Card fraud | 3.2.0 | 5.97 | 258.958 | 30.458 / 53.292 / 133.375 | 110.417 / 207.083 / 259.166 |
| Forest Cover | 3.4.1 | 15.89 | 405.500 | 60.167 / 107.250 / 155.125 | 877.958 / 1368.083 / 1944.250 |
| Forest Cover | 3.2.0 | 15.70 | 668.041 | 240.792 / 458.625 / 933.375 | 916.833 / 1743.000 / 4023.541 |
| Fashion-MNIST | 3.4.1 | 22.00 | 423.958 | 87.833 / 200.250 / 521.959 | 1759.583 / 2048.542 / 2585.583 |
| Fashion-MNIST | 3.2.0 | 21.67 | 740.125 | 427.500 / 817.208 / 1351.958 | 1975.833 / 3566.959 / 5336.125 |
| HAR | 3.4.1 | 11.98 | 211.125 | 58.875 / 102.542 / 167.625 | 724.375 / 955.667 / 1083.833 |
| HAR | 3.2.0 | 11.84 | 408.375 | 104.083 / 200.708 / 253.917 | 740.875 / 972.417 / 1026.083 |
| 20 Newsgroups | 3.4.1 | 44.56 | 424.708 | 114.291 / 173.666 / 206.917 | 3148.333 / 3821.042 / 4134.750 |
| 20 Newsgroups | 3.2.0 | 44.42 | 718.750 | 372.417 / 549.917 / 645.500 | 3611.333 / 4843.000 / 5704.042 |
| IMDb | 3.4.1 | 39.12 | 125.750 | 25.500 / 28.667 / 39.833 | 619.042 / 768.333 / 819.792 |
| IMDb | 3.2.0 | 38.97 | 179.875 | 39.750 / 51.667 / 123.375 | 602.583 / 714.416 / 839.750 |
| MovieLens 100K | 3.4.1 | 8.09 | 118.083 | 19.417 / 29.000 / 52.958 | 217.209 / 319.709 / 368.875 |
| MovieLens 100K | 3.2.0 | 7.84 | 168.500 | 40.334 / 49.084 / 80.584 | 223.459 / 332.583 / 376.834 |
| Bike Sharing | 3.4.1 | 7.84 | 102.208 | 15.333 / 20.083 / 57.750 | 124.666 / 179.959 / 217.042 |
| Bike Sharing | 3.2.0 | 7.52 | 173.708 | 44.958 / 52.458 / 66.083 | 121.958 / 160.750 / 188.917 |
| Housing | 3.4.1 | 8.81 | 125.125 | 17.667 / 22.750 / 50.667 | 194.041 / 269.291 / 320.000 |
| Housing | 3.2.0 | 8.55 | 200.208 | 66.000 / 98.875 / 121.083 | 197.666 / 245.459 / 261.125 |
| Concrete · random | 3.4.1 | 5.62 | 81.292 | 9.292 / 10.000 / 30.541 | 38.125 / 46.583 / 71.166 |
| Concrete · random | 3.2.0 | 5.44 | 128.666 | 14.958 / 17.166 / 25.000 | 35.417 / 46.916 / 77.125 |
| Concrete · grouped | 3.4.1 | 6.47 | 85.917 | 11.542 / 12.792 / 15.458 | 74.375 / 88.417 / 109.250 |
| Concrete · grouped | 3.2.0 | 6.25 | 151.375 | 25.041 / 26.333 / 38.167 | 76.750 / 81.458 / 109.583 |

## HIGGS dense follow-up

Same 10,000,000 / 500,000 / 500,000 rows and seed 42. The [pilot](../atlas_higgs/)
timed training on prepared inputs and recorded peak RSS across the whole worker.
The [dense follow-up](../atlas_higgs/dense.md) used four passes and a known test.
Its fit includes CSV scans and checkpoint I/O; peak RSS covers the Rust trainer only.
Compare quality on the same test, not speed or memory at equal compute.

| Worker | ROC-AUC ↑ | Accuracy ↑ | Log loss ↓ | Fit s | Peak MiB |
|---|---:|---:|---:|---:|---:|
| TabRivet CSR | 0.76467 | 0.69719 | 0.57918 | 48.28 | 2,410.02 |
| XGBoost | 0.80633 | 0.72693 | 0.53549 | 133.64 | 2,618.02 |
| sklearn MLP | 0.80877 | 0.72957 | 0.53018 | 30.11 | 2,590.00 |
| TabRivet dense · exploratory | 0.84156 | 0.75755 | 0.48865 | 160.68 | 14.22 |

[Dense run](../atlas_higgs/dense.json): 255.03 s for preparation, 2.07 s for separate test encoding. Serving: 2.81 MiB peak, 195.250 µs load, 4.334 µs cold call. Warm p50 / p95 / p99 per request: 1.375 / 1.500 / 1.542 µs for one row, 74.125 / 85.208 / 108.833 µs for 64 rows.

## Paired changes

Each count compares the same three seeds on identical holdouts. The gate
requires a better mean and at least two wins against the original TabRivet.
Follow-ups are exploratory, after seeing the original scores. The last
column compares with trees on the corresponding input recipe (the original
trees for the ramp trials). A dash means no ramp trial.

| Task | Change | Original | Candidate | Gate | vs original | vs ramps | vs XGBoost |
|---|---|---:|---:|---|---:|---:|---:|
| Bank | Ramps | 0.43658 | 0.43967 | Pass | 2 | — | 0 |
| Forest Cover | Ramps | 0.85986 | 0.90315 | Pass | 3 | — | 3 |
| Bike Sharing | Ramps | 104.65051 | 63.93685 | Pass | 3 | — | 1 |
| Housing | Ramps | 60,731.11 | 52,683.55 | Pass | 3 | — | 0 |
| Concrete · random | Ramps | 6.34477 | 5.82916 | Pass | 2 | — | 1 |
| Concrete · grouped | Ramps | 5.57926 | 5.53044 | Pass | 2 | — | 1 |
| ECG5000 | Weights | 0.42982 | 0.57400 | Pass | 3 | — | 3 |
| Bike Sharing | Features | 104.65051 | 60.40174 | Pass | 3 | 2 | 3 |
| Concrete · random | Features | 6.34477 | 5.69887 | Pass | 3 | 3 | 0 |
| Concrete · grouped | Features | 5.57926 | 5.18729 | Pass | 3 | 2 | 0 |
| Housing | Features | 60,731.11 | 46,756.47 | Pass | 3 | 3 | 0 |

## Who was scored?

For binary classification, the positive share is also the AP of a tied score.

| Task | Fit positives | Validation positives | Test positives | Test share |
|---|---:|---:|---:|---:|
| Cancer | 144 | 26 | 42 | 36.842% |
| Bank | 3,596 | 635 | 1,058 | 11.700% |
| Card fraud | 381 | 36 | 75 | 0.132% |
| IMDb | 10,625 | 1,875 | 12,500 | 50.000% |
| Adult | 6,665 | 1,176 | 3,846 | 23.623% |
| MolHIV | 1,232 | 81 | 130 | 3.161% |
| Home Credit | 16,881 | 2,979 | 4,965 | 8.073% |
| Santander | 13,666 | 2,412 | 4,020 | 10.050% |
| Porto Seguro | 14,752 | 2,603 | 4,339 | 3.645% |
| IEEE-CIS | 14,001 | 2,598 | 4,064 | 3.441% |
| Olist | 5,317 | 34 | 510 | 5.260% |
| RelBench churn | 2,937,827 | 263,098 | 213,400 | 60.645% |

Same text predictions after filtering. HAR shows the mean across nine
subjects and range of subject scores across all runs. ECG labels use UCR order.

| Test slice | TabRivet | XGBoost | sklearn |
|---|---:|---:|---:|
| Nonblank news · macro-F1 · 7,317 | 0.69488 | 0.56885 | 0.67710 |
| Unseen reviews · accuracy · 24,877 | 0.88550 | 0.81410 | 0.88865 |
| HAR · subject macro-F1 | 0.93649 (0.8239–0.9903) | 0.93054 (0.8475–0.9970) | 0.96634 (0.9156–1.0000) |
| ECG · recall by class | 0.9883 / 0.9600 / 0.0116 / 0.1524 / 0.0152 → weighted: 0.9972 / 0.9367 / 0.4147 / 0.3352 / 0.0455 | 0.9978 / 0.9254 / 0.3450 / 0.2857 / 0.0000 | 0.9924 / 0.9566 / 0.2907 / 0.1257 / 0.0000 |

Adult · prespecified deployment seed 42, TabRivet. Intervals are marginal
95% Wilson intervals on errors, conditional on this model. Compare mean
predicted probability with observed share. Small groups have wide intervals.
See the JSON for other seeds and controls. No population weights.

| Group | Rows | Positive share | Mean probability | Brier ↓ | Error (95% interval) ↓ |
|---|---:|---:|---:|---:|---:|
| sex: Female | 5,421 | 10.88% | 10.22% | 0.0528 | 6.86% (6.22%–7.57%) |
| sex: Male | 10,860 | 29.98% | 29.18% | 0.1221 | 17.90% (17.19%–18.63%) |
| race: Amer-Indian-Eskimo | 159 | 11.95% | 10.27% | 0.0615 | 9.43% (5.80%–14.98%) |
| race: Asian-Pac-Islander | 480 | 27.71% | 26.22% | 0.1117 | 15.83% (12.84%–19.37%) |
| race: Black | 1,561 | 11.47% | 11.98% | 0.0590 | 8.14% (6.88%–9.60%) |
| race: Other | 135 | 18.52% | 12.89% | 0.0732 | 11.11% (6.85%–17.52%) |
| race: White | 13,946 | 25.03% | 24.21% | 0.1037 | 14.94% (14.35%–15.54%) |

## Model and first request

Saved KiB excludes the shared text vectorizer and the separately prepared input files.
Serialized formats differ: native SafeTensors, XGBoost UBJ, sklearn coefficient NPZ.
Load excludes process startup. Cold = first encoded single-row prediction after loading.

| Task | Engine | Model KiB ↓ | Load µs ↓ | Cold µs ↓ |
|---|---|---:|---:|---:|
| Cancer | TabRivet | 34.85 | 551.458 | 4.416 |
| Cancer | XGBoost | 108.30 | 4,905.291 | 192.000 |
| Cancer | Ridge | 0.74 | 845.125 | 258.375 |
| Bank | TabRivet | 37.38 | 173.250 | 4.042 |
| Bank | TabRivet + ramps | 51.50 | 208.334 | 4.875 |
| Bank | XGBoost | 369.13 | 4,338.917 | 123.167 |
| Bank | Ridge | 0.79 | 602.416 | 180.000 |
| Card fraud | TabRivet | 34.50 | 276.167 | 4.833 |
| Card fraud | XGBoost | 230.94 | 6,440.917 | 248.125 |
| Card fraud | Ridge | 0.74 | 1,371.500 | 362.417 |
| Forest Cover | TabRivet | 49.61 | 431.000 | 8.084 |
| Forest Cover | TabRivet + ramps | 88.50 | 473.916 | 11.875 |
| Forest Cover | XGBoost | 2,331.36 | 15,514.666 | 373.208 |
| Forest Cover | Ridge † | 3.48 | 1,260.042 | 388.833 |
| Fashion-MNIST | TabRivet | 461.13 | 1,393.875 | 12.000 |
| Fashion-MNIST | XGBoost | 3,607.91 | 12,675.417 | 309.042 |
| Fashion-MNIST | Ridge | 61.79 | 1,186.167 | 344.000 |
| HAR | TabRivet | 349.66 | 755.208 | 8.167 |
| HAR | XGBoost | 1,162.37 | 7,404.084 | 165.959 |
| HAR | Ridge | 26.82 | 668.209 | 175.500 |
| 20 Newsgroups | TabRivet | 3,153.01 | 8,941.333 | 10.667 |
| 20 Newsgroups | XGBoost | 2,524.32 | 16,728.417 | 620.250 |
| 20 Newsgroups | Logistic | 5,624.41 | 3,732.125 | 4,973.875 |
| IMDb | TabRivet | 725.68 | 8,711.084 | 5.667 |
| IMDb | XGBoost | 194.93 | 5,854.583 | 346.292 |
| IMDb | Logistic | 327.72 | 1,466.125 | 472.417 |
| MovieLens 100K | TabRivet | 192.35 | 731.209 | 1.667 |
| MovieLens 100K | XGBoost | 412.41 | 3,462.792 | 117.458 |
| MovieLens 100K | Ridge | 10.54 | 533.375 | 128.167 |
| Bike Sharing | TabRivet | 21.54 | 133.500 | 3.042 |
| Bike Sharing | TabRivet + ramps | 29.81 | 177.208 | 3.708 |
| Bike Sharing | XGBoost | 610.25 | 4,392.791 | 134.084 |
| Bike Sharing | Ridge | 0.56 | 615.583 | 173.584 |
| Housing | TabRivet | 24.06 | 115.875 | 2.584 |
| Housing | TabRivet + ramps | 55.89 | 179.084 | 3.333 |
| Housing | XGBoost | 856.96 | 3,757.125 | 102.875 |
| Housing | Ridge | 0.59 | 475.417 | 131.417 |
| Concrete · random | TabRivet | 22.10 | 225.584 | 4.417 |
| Concrete · random | TabRivet + ramps | 46.48 | 378.750 | 6.209 |
| Concrete · random | XGBoost | 104.64 | 4,069.167 | 146.292 |
| Concrete · random | Ridge | 0.57 | 755.959 | 204.333 |
| Concrete · grouped | TabRivet | 22.10 | 143.000 | 3.250 |
| Concrete · grouped | TabRivet + ramps | 45.96 | 187.458 | 3.833 |
| Concrete · grouped | XGBoost | 286.91 | 3,698.542 | 111.166 |
| Concrete · grouped | Ridge | 0.57 | 733.875 | 208.208 |
| Adult | TabRivet | 51.72 | 269.708 | 4.625 |
| Adult | XGBoost | 521.50 | 5,665.084 | 157.791 |
| Adult | Ridge | 1.00 | 886.542 | 260.875 |
| ECG5000 | TabRivet | 97.64 | 369.875 | 6.250 |
| ECG5000 | XGBoost | 245.16 | 5,673.292 | 154.750 |
| ECG5000 | Ridge | 5.99 | 750.459 | 212.084 |
| Energy · heating | TabRivet | 22.08 | 150.959 | 3.625 |
| Energy · heating | XGBoost | 274.15 | 4,449.334 | 141.000 |
| Energy · heating | Ridge | 0.57 | 697.833 | 187.041 |
| Energy · cooling | TabRivet | 22.08 | 149.875 | 3.625 |
| Energy · cooling | XGBoost | 298.50 | 4,185.667 | 123.041 |
| Energy · cooling | Ridge | 0.57 | 867.875 | 207.292 |
| Ames · log price | TabRivet | 128.73 | 435.625 | 6.541 |
| Ames · log price | XGBoost | 350.28 | 4,737.875 | 133.833 |
| Ames · log price | Ridge | 2.13 | 830.541 | 224.458 |
| MolHIV | TabRivet | 58.00 | 474.000 | 6.166 |
| MolHIV | XGBoost | 297.90 | 6,263.625 | 170.750 |
| MolHIV | Ridge | 1.07 | 950.167 | 231.417 |
| Home Credit | TabRivet | 124.15 | 511.500 | 10.416 |
| Home Credit | XGBoost | 716.60 | 7,307.416 | 189.042 |
| Home Credit | Ridge | 1.99 | 859.625 | 257.875 |
| Santander | TabRivet | 130.75 | 477.208 | 9.458 |
| Santander | XGBoost | 940.34 | 7,249.834 | 216.083 |
| Santander | Ridge | 2.07 | 907.875 | 299.958 |
| Porto Seguro | TabRivet | 95.13 | 485.334 | 8.084 |
| Porto Seguro | XGBoost | 430.12 | 4,631.917 | 145.125 |
| Porto Seguro | Ridge | 1.63 | 825.625 | 224.625 |
| IEEE-CIS | TabRivet | 51.86 | 340.541 | 44.709 |
| IEEE-CIS | XGBoost | 775.37 | 6,931.417 | 226.166 |
| IEEE-CIS | Ridge | 0.98 | 1,761.041 | 356.334 |
| Rossmann | TabRivet | 44.48 | 350.292 | 6.958 |
| Rossmann | XGBoost | 264.12 | 5,892.458 | 162.417 |
| Rossmann | Ridge | 0.90 | 1,113.750 | 306.375 |
| Olist | TabRivet | 29.67 | 262.291 | 5.000 |
| Olist | XGBoost | 562.88 | 5,325.167 | 157.834 |
| Olist | Ridge | 0.68 | 1,056.875 | 336.541 |
| Yellow Taxi | TabRivet | 31.81 | 410.542 | 5.875 |
| Yellow Taxi | XGBoost | 285.52 | 8,703.875 | 239.750 |
| Yellow Taxi | Ridge | 0.71 | 1,400.542 | 337.875 |
| RelBench churn | TabRivet | 19.82 | 176.292 | 4.250 |
| RelBench churn | XGBoost | 239.25 | 4,595.583 | 121.208 |
| RelBench churn | Ridge | 0.54 | 1,040.250 | 242.500 |
| CIFAR-10 | TabRivet | 128.21 | 505.000 | 8.084 |
| CIFAR-10 | XGBoost | 2,781.82 | 14,373.459 | 493.083 |
| CIFAR-10 | Ridge | 15.54 | 840.625 | 211.583 |
| OGBN-Arxiv | TabRivet | 100.39 | 442.542 | 9.708 |
| OGBN-Arxiv | XGBoost | 6,944.12 | 26,974.500 | 1,032.709 |
| OGBN-Arxiv | Ridge | 40.66 | 938.084 | 225.916 |
| ESC-50 · fold 1 | TabRivet | 138.94 | 429.292 | 9.042 |
| ESC-50 · fold 1 | XGBoost | 5,756.37 | 38,004.709 | 893.583 |
| ESC-50 · fold 1 | Ridge | 75.70 | 1,136.917 | 326.542 |
| ESC-50 · fold 2 | TabRivet | 138.95 | 631.542 | 10.750 |
| ESC-50 · fold 2 | XGBoost | 6,714.45 | 51,716.917 | 1,230.417 |
| ESC-50 · fold 2 | Ridge | 75.70 | 1,778.625 | 367.792 |
| ESC-50 · fold 3 | TabRivet | 138.97 | 641.417 | 10.667 |
| ESC-50 · fold 3 | XGBoost | 9,027.75 | 188,767.167 | 18,314.709 |
| ESC-50 · fold 3 | Ridge | 75.70 | 2,128.833 | 2,890.709 |
| ESC-50 · fold 4 | TabRivet | 138.96 | 497.292 | 12.125 |
| ESC-50 · fold 4 | XGBoost | 6,409.26 | 59,195.084 | 1,840.833 |
| ESC-50 · fold 4 | Ridge | 75.70 | 3,092.416 | 823.042 |
| ESC-50 · fold 5 | TabRivet | 138.95 | 421.333 | 8.209 |
| ESC-50 · fold 5 | XGBoost | 8,291.68 | 61,102.833 | 1,902.416 |
| ESC-50 · fold 5 | Ridge | 75.70 | 1,053.584 | 271.625 |
| ECG5000 · follow-up | TabRivet | 97.64 | 536.333 | 8.375 |
| ECG5000 · follow-up | XGBoost | 245.16 | 5,673.292 | 154.750 |
| ECG5000 · follow-up | Ridge | 5.99 | 750.459 | 212.084 |
| Bike Sharing · follow-up | TabRivet | 46.61 | 281.250 | 4.000 |
| Bike Sharing · follow-up | XGBoost | 706.61 | 8,622.209 | 297.750 |
| Bike Sharing · follow-up | Ridge | 0.94 | 967.959 | 260.875 |
| Concrete · random · follow-up | TabRivet | 26.10 | 318.000 | 4.708 |
| Concrete · random · follow-up | XGBoost | 135.89 | 5,291.583 | 188.958 |
| Concrete · random · follow-up | Ridge | 0.62 | 1,365.459 | 276.875 |
| Concrete · grouped · follow-up | TabRivet | 26.10 | 266.875 | 5.500 |
| Concrete · grouped · follow-up | XGBoost | 252.39 | 5,958.791 | 187.083 |
| Concrete · grouped · follow-up | Ridge | 0.62 | 12,529.042 | 459.375 |
| Housing · follow-up | TabRivet | 44.20 | 261.250 | 5.208 |
| Housing · follow-up | XGBoost | 855.64 | 11,051.459 | 257.708 |
| Housing · follow-up | Ridge | 0.87 | 1,381.458 | 494.209 |

## Input preparation

Read, check, split and export seconds; for texts includes fitting TF-IDF.
Encoding adds the standalone CSV → float32 worker times across fit, validation and test.
Ramps only need a separate test export. Neural training fits its own preprocessing.
Matches count test feature hashes also seen in fit or validation, without targets.
Follow-up seconds are additional to original preparation. Matches refer to the original inputs.

| Task | Inputs → channels | Missing | Matches | Prepare s | Encode s | Ramps test s |
|---|---:|---:|---:|---:|---:|---:|
| Cancer | 30 → 60 | 0 | 0 | 0.032 | 0.413 | — |
| Bank | 15 → 74 | 0 | 5 | 0.327 | 0.116 | 0.046 |
| Card fraud | 30 → 60 | 0 | 0 | 8.531 | 1.511 | — |
| Forest Cover | 54 → 108 | 0 | 0 | 4.193 | 3.402 | 1.236 |
| Fashion-MNIST | 784 → 1,568 | 0 | 0 | 7.206 | 6.550 | — |
| HAR | 561 → 1,122 | 0 | 0 | 6.342 | 0.984 | — |
| 20 Newsgroups | 1 → 35,992 | 0 | 226 | 3.403 | — | — |
| IMDb | 1 → 41,883 | 0 | 123 | 5.456 | — | — |
| MovieLens 100K | 2 → 2,569 | 0 | 0 | 0.149 | 0.129 | — |
| Bike Sharing | 7 → 14 | 0 | 540 | 0.054 | 0.054 | 0.016 |
| Housing | 9 → 23 | 207 | 0 | 0.155 | 0.077 | 0.022 |
| Concrete · random | 8 → 16 | 0 | 9 | 0.025 | 0.049 | 0.019 |
| Concrete · grouped | 8 → 16 | 0 | 0 | 0.017 | 0.042 | 0.012 |
| Adult | 14 → 127 | 6,465 | 26 | 0.386 | 0.136 | — |
| ECG5000 | 140 → 280 | 0 | 0 | 0.498 | 0.076 | — |
| Energy · heating | 8 → 16 | 0 | 0 | 0.051 | 0.024 | — |
| Energy · cooling | 8 → 16 | 0 | 0 | 0.046 | 0.025 | — |
| Ames · log price | 79 → 416 | 6,965 | 0 | 0.056 | 0.043 | — |
| MolHIV | 72 → 144 | 0 | 77 | 0.779 | 0.155 | — |
| Home Credit | 120 → 380 | 9,207,839 | 0 | 21.789 | 4.306 | — |
| Santander | 200 → 400 | 0 | 0 | 40.090 | 4.127 | — |
| Porto Seguro | 57 → 289 | 846,458 | 0 | 25.155 | 5.437 | — |
| IEEE-CIS | 54 → 123 | 12,158,645 | 0 | 18.716 | 3.010 | — |
| Rossmann | 12 → 102 | 0 | 0 | 7.874 | 4.898 | — |
| Olist | 9 → 45 | 0 | 0 | 2.743 | 0.222 | — |
| Yellow Taxi | 7 → 54 | 0 | 0 | 12.695 | 8.587 | — |
| RelBench churn | 4 → 8 | 0 | 344,026 | 132.185 | 3.717 | — |
| CIFAR-10 | 192 → 384 | 0 | 0 | 10.391 | 1.443 | — |
| OGBN-Arxiv | 128 → 256 | 0 | 96 | 25.472 | 1.835 | — |
| ESC-50 · fold 1 | 192 → 384 | 0 | 0 | 9.570 | 0.103 | — |
| ESC-50 · fold 2 | 192 → 384 | 0 | 0 | 16.808 | 0.116 | — |
| ESC-50 · fold 3 | 192 → 384 | 0 | 0 | 12.793 | 0.095 | — |
| ESC-50 · fold 4 | 192 → 384 | 0 | 0 | 57.442 | 0.146 | — |
| ESC-50 · fold 5 | 192 → 384 | 0 | 0 | 26.352 | 0.137 | — |
| ECG5000 · follow-up | 140 → 280 | 0 | 0 | 1.177 | 0.209 | — |
| Bike Sharing · follow-up | 8 → 111 | 0 | 540 | 0.139 | 0.131 | — |
| Concrete · random · follow-up | 15 → 30 | 0 | 9 | 0.052 | 0.050 | — |
| Concrete · grouped · follow-up | 15 → 30 | 0 | 0 | 0.055 | 0.050 | — |
| Housing · follow-up | 44 → 93 | 414 | 0 | 3.680 | 0.181 | — |

## Catalogue coverage

Bytes refer to the pinned local sources before unpacking. *Receipt* means
the source matched the local competition receipt, without an independent public pin.
Samples are checked separately and do not count as full sources.

| Dataset | Bytes | Verification | Evaluation |
|---|---:|---|---|
| [Breast Cancer Wisconsin](https://github.com/dmoliveira/bench-atlas/tree/0b742aab4769b17891922229da1ce40b525a969d/docs/datasets/cancer) | 51,284 | Pin + receipt | Three engines |
| [California Housing](https://github.com/dmoliveira/bench-atlas/tree/0b742aab4769b17891922229da1ce40b525a969d/docs/datasets/housing) | 1,423,529 | Pin + receipt | Three engines |
| [Concrete Strength](https://github.com/dmoliveira/bench-atlas/tree/0b742aab4769b17891922229da1ce40b525a969d/docs/datasets/concrete) | 34,444 | Pin + receipt | Three engines |
| [Bank Marketing](https://github.com/dmoliveira/bench-atlas/tree/0b742aab4769b17891922229da1ce40b525a969d/docs/datasets/bank) | 1,023,843 | Pin + receipt | Three engines |
| [Forest CoverType](https://github.com/dmoliveira/bench-atlas/tree/0b742aab4769b17891922229da1ce40b525a969d/docs/datasets/cover) | 11,251,206 | Pin + receipt | Three engines |
| [Credit Card Fraud](https://github.com/dmoliveira/bench-atlas/tree/0b742aab4769b17891922229da1ce40b525a969d/docs/datasets/fraud) | 69,155,672 | Pin + receipt | Three engines |
| [Fashion-MNIST](https://github.com/dmoliveira/bench-atlas/tree/0b742aab4769b17891922229da1ce40b525a969d/docs/datasets/fashion) | 30,878,645 | Pin + receipt | Three engines |
| [MovieLens 100K](https://github.com/dmoliveira/bench-atlas/tree/0b742aab4769b17891922229da1ce40b525a969d/docs/datasets/movies) | 4,924,029 | Pin + receipt | Three engines |
| [Bike Sharing](https://github.com/dmoliveira/bench-atlas/tree/0b742aab4769b17891922229da1ce40b525a969d/docs/datasets/bike) | 279,992 | Pin + receipt | Three engines |
| [House Prices](https://github.com/dmoliveira/bench-atlas/tree/0b742aab4769b17891922229da1ce40b525a969d/docs/datasets/ames) | 203,809 | Receipt | Three engines |
| [Home Credit Default Risk](https://github.com/dmoliveira/bench-atlas/tree/0b742aab4769b17891922229da1ce40b525a969d/docs/datasets/credit) | 721,616,255 | Receipt | Three engines |
| [Rossmann Store Sales](https://github.com/dmoliveira/bench-atlas/tree/0b742aab4769b17891922229da1ce40b525a969d/docs/datasets/rossmann) | 7,328,630 | Receipt | Three engines |
| [MSLR-WEB10K](https://github.com/dmoliveira/bench-atlas/tree/0b742aab4769b17891922229da1ce40b525a969d/docs/datasets/mslr) | — | — | Missing |
| [IEEE-CIS Fraud](https://github.com/dmoliveira/bench-atlas/tree/0b742aab4769b17891922229da1ce40b525a969d/docs/datasets/ieee) | 123,856,947 | Receipt | Three engines |
| [20 Newsgroups](https://github.com/dmoliveira/bench-atlas/tree/0b742aab4769b17891922229da1ce40b525a969d/docs/datasets/news) | 14,464,277 | Pin + receipt | Three engines |
| [Santander Transactions](https://github.com/dmoliveira/bench-atlas/tree/0b742aab4769b17891922229da1ce40b525a969d/docs/datasets/santander) | 262,272,082 | Receipt | Three engines |
| [Porto Seguro](https://github.com/dmoliveira/bench-atlas/tree/0b742aab4769b17891922229da1ce40b525a969d/docs/datasets/porto) | 80,247,571 | Receipt | Three engines |
| [Human Activity Recognition](https://github.com/dmoliveira/bench-atlas/tree/0b742aab4769b17891922229da1ce40b525a969d/docs/datasets/har) | 61,005,872 | Pin + receipt | Three engines |
| [IMDb Reviews](https://github.com/dmoliveira/bench-atlas/tree/0b742aab4769b17891922229da1ce40b525a969d/docs/datasets/imdb) | 84,125,825 | Pin + receipt | Three engines |
| [CIFAR-10](https://github.com/dmoliveira/bench-atlas/tree/0b742aab4769b17891922229da1ce40b525a969d/docs/datasets/cifar) | 170,052,171 | Pin + receipt | Three engines |
| [HIGGS](https://github.com/dmoliveira/bench-atlas/tree/0b742aab4769b17891922229da1ce40b525a969d/docs/datasets/higgs) | 2,816,407,858 | Pin + receipt | HIGGS pilot + dense |
| [M5 Forecasting](https://github.com/dmoliveira/bench-atlas/tree/0b742aab4769b17891922229da1ce40b525a969d/docs/datasets/m5) | 48,009,163 | Receipt | Reference only |
| [OTTO](https://github.com/dmoliveira/bench-atlas/tree/0b742aab4769b17891922229da1ce40b525a969d/docs/datasets/otto) | 2,080,714,974 | Receipt | Session replay |
| [Digits](https://github.com/dmoliveira/bench-atlas/tree/0b742aab4769b17891922229da1ce40b525a969d/docs/datasets/digits) | 57,523 | Pin + receipt | Reference only |
| [AnnThyroid](https://github.com/dmoliveira/bench-atlas/tree/0b742aab4769b17891922229da1ce40b525a969d/docs/datasets/thyroid) | 66,547 | Pin + receipt | Reference only |
| [ECG5000](https://github.com/dmoliveira/bench-atlas/tree/0b742aab4769b17891922229da1ce40b525a969d/docs/datasets/ecg) | 10,614,407 | Pin + receipt | Three engines |
| [OGBG-MolHIV](https://github.com/dmoliveira/bench-atlas/tree/0b742aab4769b17891922229da1ce40b525a969d/docs/datasets/mol) | 2,062,527 | Pin + receipt | Three engines |
| [RelBench Amazon](https://github.com/dmoliveira/bench-atlas/tree/0b742aab4769b17891922229da1ce40b525a969d/docs/datasets/rel) | 7,459,708,913 | Pin + receipt | Three engines |
| [Amazon Reviews 2023](https://github.com/dmoliveira/bench-atlas/tree/0b742aab4769b17891922229da1ce40b525a969d/docs/datasets/amazon) | 94,441,517 | Pin + receipt | Events |
| [Camelyon17](https://github.com/dmoliveira/bench-atlas/tree/0b742aab4769b17891922229da1ce40b525a969d/docs/datasets/cam) | — | Sample | Sample · parse only |
| [RCV1-v2](https://github.com/dmoliveira/bench-atlas/tree/0b742aab4769b17891922229da1ce40b525a969d/docs/datasets/rcv1) | 655,067,582 | Pin + receipt | Topic inference |
| [Energy Efficiency](https://github.com/dmoliveira/bench-atlas/tree/0b742aab4769b17891922229da1ce40b525a969d/docs/datasets/energy) | 76,321 | Pin + receipt | Three engines |
| [SIFT1M](https://github.com/dmoliveira/bench-atlas/tree/0b742aab4769b17891922229da1ce40b525a969d/docs/datasets/sift) | 525,128,288 | Pin + receipt | Vectors |
| [Electricity](https://github.com/dmoliveira/bench-atlas/tree/0b742aab4769b17891922229da1ce40b525a969d/docs/datasets/electricity) | 3,092,013 | Pin + receipt | Reference only |
| [Adult Census Income](https://github.com/dmoliveira/bench-atlas/tree/0b742aab4769b17891922229da1ce40b525a969d/docs/datasets/adult) | 620,237 | Pin + receipt | Three engines |
| [GloVe-100](https://github.com/dmoliveira/bench-atlas/tree/0b742aab4769b17891922229da1ce40b525a969d/docs/datasets/glove) | 485,413,888 | Pin + receipt | Vectors |
| [Shuttle](https://github.com/dmoliveira/bench-atlas/tree/0b742aab4769b17891922229da1ce40b525a969d/docs/datasets/shuttle) | 332,929 | Pin + receipt | Reference only |
| [Veterans Lung Cancer](https://github.com/dmoliveira/bench-atlas/tree/0b742aab4769b17891922229da1ce40b525a969d/docs/datasets/veterans) | 5,260 | Pin + receipt | Reference only |
| [MNIST](https://github.com/dmoliveira/bench-atlas/tree/0b742aab4769b17891922229da1ce40b525a969d/docs/datasets/mnist) | 127,888,265 | Pin + receipt | Reference only |
| [Criteo Uplift v2.1](https://github.com/dmoliveira/bench-atlas/tree/0b742aab4769b17891922229da1ce40b525a969d/docs/datasets/uplift) | 311,422,618 | Pin + receipt | Reference only |
| [NYC Yellow Taxi](https://github.com/dmoliveira/bench-atlas/tree/0b742aab4769b17891922229da1ce40b525a969d/docs/datasets/taxi) | 49,961,641 | Pin + receipt | Three engines |
| [Olist](https://github.com/dmoliveira/bench-atlas/tree/0b742aab4769b17891922229da1ce40b525a969d/docs/datasets/olist) | 44,717,580 | Pin + receipt | Three engines |
| [RetailRocket](https://github.com/dmoliveira/bench-atlas/tree/0b742aab4769b17891922229da1ce40b525a969d/docs/datasets/rocket) | 304,719,974 | Pin + receipt | Events |
| [BEIR / SciFact](https://github.com/dmoliveira/bench-atlas/tree/0b742aab4769b17891922229da1ce40b525a969d/docs/datasets/beir) | 2,816,079 | Pin + receipt | BM25 |
| [OGBN-Arxiv](https://github.com/dmoliveira/bench-atlas/tree/0b742aab4769b17891922229da1ce40b525a969d/docs/datasets/arxiv) | 83,058,288 | Pin + receipt | Three engines |
| [ESC-50](https://github.com/dmoliveira/bench-atlas/tree/0b742aab4769b17891922229da1ce40b525a969d/docs/datasets/esc) | 645,832,161 | Pin + receipt | Three engines |
| [Speech Commands](https://github.com/dmoliveira/bench-atlas/tree/0b742aab4769b17891922229da1ce40b525a969d/docs/datasets/speech) | — | Sample | Sample · parse only |
| [MVTec AD](https://github.com/dmoliveira/bench-atlas/tree/0b742aab4769b17891922229da1ce40b525a969d/docs/datasets/mvtec) | — | Sample | Sample · parse only |
| [COCO 2017](https://github.com/dmoliveira/bench-atlas/tree/0b742aab4769b17891922229da1ce40b525a969d/docs/datasets/coco) | — | Sample | Sample · parse only |
| [Criteo Click Logs](https://github.com/dmoliveira/bench-atlas/tree/0b742aab4769b17891922229da1ce40b525a969d/docs/datasets/click) | 97,084,253 | Pin + receipt | One shard · parse only |
