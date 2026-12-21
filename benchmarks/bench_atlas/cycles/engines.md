# TabRivet versus XGBoost and scikit-learn

In [pass 006](006.md), TabRivet had the better mean primary score on **14 of 34** main splits against XGBoost and **25** against sklearn. It beat both on **9**. TabRivet had lower batch-64 p95 on **34** splits against XGBoost and **4** against sklearn.

![Number of splits where TabRivet led on each measure. Counts appear below.](engines.svg)

The [main study](../scores.md) uses a fixed recipe per engine, including native sparse classifiers on text. This comparison excludes ramps and later experiments. The 34 splits include related targets and five folds of ESC-50. Repeating a pass measures the same tests again. Small differences may be sensitive to the [test sample](../sensitivity-scores.md).

## How often did TabRivet lead?

One count per split, with ties excluded. Compare mean test scores and median costs across each engine’s scheduled fits. **All six** requires the better score and lower values for all five costs on the same split. **Every seed** requires those six leads on each matching seed individually; sklearn has no paired seeds.

| Pass | Against | Score | Fit wall | Fit RSS | 1 row | 64 rows | Serve RSS | All six | Every seed |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [001](001.md) | XGBoost | 14 | 16 | 31 | 34 | 34 | 34 | 7 | 6 |
| [001](001.md) | sklearn | 25 | 13 | 34 | 34 | 3 | 34 | 1 | — |
| [002](002.md) | XGBoost | 14 | 17 | 31 | 34 | 34 | 34 | 7 | 6 |
| [002](002.md) | sklearn | 25 | 15 | 34 | 34 | 10 | 34 | 4 | — |
| [003](003.md) | XGBoost | 14 | 16 | 31 | 34 | 34 | 34 | 7 | 6 |
| [003](003.md) | sklearn | 25 | 14 | 34 | 34 | 8 | 34 | 3 | — |
| [004](004.md) | XGBoost | 14 | 17 | 31 | 34 | 31 | 34 | 7 | 6 |
| [004](004.md) | sklearn | 25 | 15 | 34 | 34 | 8 | 34 | 2 | — |
| [005](005.md) | XGBoost | 14 | 16 | 30 | 34 | 34 | 34 | 7 | 6 |
| [005](005.md) | sklearn | 25 | 15 | 34 | 34 | 5 | 34 | 3 | — |
| [006](006.md) | XGBoost | 14 | 16 | 33 | 34 | 34 | 34 | 7 | 6 |
| [006](006.md) | sklearn | 25 | 15 | 34 | 34 | 4 | 34 | 1 | — |

**All six against XGBoost on every seed in every pass:** Forest Cover, HAR, 20 Newsgroups, IMDb, CIFAR-10, OGBN-Arxiv. The [scale screen](../scale.md) has one seed per split; the other splits have three.

**Better mean but fewer seed wins in pass 006:** Fashion-MNIST (1/3). TabRivet led XGBoost on the mean primary score but won fewer than two seeds.

## Reading the cost columns

Each cost is **TabRivet as a percentage of the reference**: 50% means half the cost, 200% means twice the cost. Ratios divide medians, not individual requests. The two latency columns use warm p95 for one row and a batch of 64. RSS is peak resident memory for the fit or serving process. [Absolute seconds, microseconds and MiB](006.md#scores-latency-and-ram).

The neural CLI reads CSV and learns preprocessing. Native text and both controls start from encoded files. The tree worker constructs a DMatrix per request; the [in-place XGBoost C API](../scores.md#in-place-requests) has a different cost. sklearn timings include the Python boundary. These are measured paths on a shared host, not isolated library speedups.

Fit CPU uses [worker user plus system seconds](README.md#cpu-time-in-supervised-fits). Only fit wall enters the six-way count, so passes without CPU records remain comparable.

## Pass 006 · TabRivet versus XGBoost

Seed wins count strictly better primary scores for TabRivet on matching seeds. A mean can lead even when most seeds lose. The scale screen uses only seed 42.

| Split | Metric | TabRivet / XGBoost | Seed wins | Fit wall | Fit CPU | Fit RSS | 1 row | 64 rows | Serve RSS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Cancer | ROC-AUC ↑ | 0.99603 / 0.99361 | 3/3 | 1,550.4% | 172.4% | 77.9% | 6.35% | 43.6% | 41.1% |
| Bank | AP ↑ | 0.43658 / 0.46631 | 0/3 | 332.2% | 259.4% | 19.3% | 6.82% | 24.5% | 36.4% |
| Card fraud | AP ↑ | 0.81504 / 0.79934 | 3/3 | 256.2% | 250.0% | 4.47% | 4.97% | 27.9% | 39.4% |
| Forest Cover | Accuracy ↑ | 0.85986 / 0.81410 | 3/3 | 55.9% | 54.4% | 1.45% | 2.35% | 12.4% | 17.8% |
| Fashion-MNIST | Accuracy ↑ | 0.88527 / 0.88503 | 1/3 | 5.71% | 5.81% | 1.72% | 3.38% | 14.6% | 17.9% |
| HAR | Macro-F1 ↑ | 0.93921 / 0.93581 | 3/3 | 24.0% | 21.6% | 6.97% | 6.05% | 23.4% | 33.1% |
| 20 Newsgroups | Macro-F1 ↑ | 0.67768 / 0.55655 | 3/3 | 0.35% | 0.35% | 5.21% | 1.24% | 1.32% | 45.2% |
| IMDb | Accuracy ↑ | 0.88588 / 0.81384 | 3/3 | 1.18% | 1.12% | 5.79% | 1.51% | 8.50% | 83.5% |
| MovieLens 100K | RMSE ↓ | 0.95510 / 1.06074 | 3/3 | 398.4% | 355.0% | 89.3% | 0.79% | 0.90% | 43.0% |
| Bike Sharing | MAE ↓ | 104.65051 / 63.29241 | 0/3 | 1,238.1% | 606.2% | 75.0% | 3.84% | 25.6% | 31.7% |
| Housing | RMSE ↓ | 60,731.11 / 46,908.15 | 0/3 | 464.6% | 233.5% | 54.9% | 3.70% | 17.8% | 28.2% |
| Concrete · random | RMSE ↓ | 6.34477 / 5.94398 | 1/3 | 3,137.0% | 460.4% | 99.2% | 6.72% | 75.9% | 41.7% |
| Concrete · grouped | RMSE ↓ | 5.57926 / 5.19900 | 0/3 | 3,688.0% | 538.9% | 88.0% | 5.41% | 37.7% | 36.9% |
| Adult | ROC-AUC ↑ | 0.91015 / 0.92702 | 0/3 | 278.6% | 203.0% | 12.5% | 4.33% | 20.5% | 33.8% |
| ECG5000 | Macro-F1 ↑ | 0.42982 / 0.53290 | 0/3 | 40.5% | 9.34% | 37.2% | 8.74% | 34.0% | 40.2% |
| Energy · heating | RMSE ↓ | 5.27191 / 12.84434 | 3/3 | 1,251.1% | 243.9% | 102.0% | 4.37% | 35.1% | 37.5% |
| Energy · cooling | RMSE ↓ | 5.98539 / 12.06443 | 3/3 | 1,554.9% | 216.9% | 99.9% | 5.75% | 41.8% | 36.9% |
| Ames · log price | RMSE ↓ | 0.14191 / 0.13882 | 0/3 | 139.4% | 51.4% | 36.4% | 6.66% | 22.5% | 40.2% |
| MolHIV | ROC-AUC ↑ | 0.73295 / 0.75370 | 1/3 | 301.0% | 259.0% | 11.7% | 6.06% | 26.6% | 38.5% |
| Home Credit | ROC-AUC ↑ | 0.75011 / 0.76097 | 0/1 | 76.6% | 75.2% | 1.02% | 6.26% | 19.2% | 34.6% |
| Santander | ROC-AUC ↑ | 0.85157 / 0.87050 | 0/1 | 49.9% | 49.1% | 1.36% | 6.93% | 27.1% | 32.9% |
| Porto Seguro | Gini ↑ | 0.25823 / 0.27668 | 0/1 | 70.5% | 70.1% | 0.61% | 6.32% | 33.2% | 39.3% |
| IEEE-CIS | ROC-AUC ↑ | 0.84669 / 0.88695 | 0/1 | 104.6% | 102.3% | 1.24% | 2.88% | 16.6% | 30.8% |
| Rossmann | RMSPE ↓ | 0.19888 / 0.40451 | 1/1 | 143.0% | 141.0% | 0.71% | 6.18% | 32.5% | 39.0% |
| Olist | AP ↑ | 0.04624 / 0.07303 | 0/1 | 191.5% | 170.0% | 14.8% | 4.25% | 25.5% | 32.5% |
| Yellow Taxi | MAE ↓ | 460.64851 / 459.49557 | 0/1 | 142.9% | 143.4% | 0.54% | 7.47% | 66.0% | 39.2% |
| RelBench churn | ROC-AUC ↑ | 0.64933 / 0.64895 | 1/1 | 358.4% | 356.3% | 1.17% | 6.22% | 67.1% | 39.4% |
| CIFAR-10 | Accuracy ↑ | 0.53690 / 0.48900 | 1/1 | 19.4% | 18.2% | 3.61% | 3.53% | 12.2% | 17.8% |
| OGBN-Arxiv | Accuracy ↑ | 0.54085 / 0.48337 | 1/1 | 10.7% | 10.3% | 2.68% | 2.43% | 10.2% | 8.87% |
| ESC-50 · fold 1 | Accuracy ↑ | 0.29750 / 0.35500 | 0/1 | 4.02% | 1.59% | 15.8% | 0.78% | 5.68% | 9.26% |
| ESC-50 · fold 2 | Accuracy ↑ | 0.32000 / 0.36500 | 0/1 | 4.41% | 1.79% | 13.1% | 0.76% | 5.29% | 8.16% |
| ESC-50 · fold 3 | Accuracy ↑ | 0.34750 / 0.42000 | 0/1 | 4.07% | 1.67% | 11.9% | 0.48% | 3.92% | 6.04% |
| ESC-50 · fold 4 | Accuracy ↑ | 0.34000 / 0.42000 | 0/1 | 4.64% | 1.81% | 13.2% | 0.68% | 4.84% | 7.87% |
| ESC-50 · fold 5 | Accuracy ↑ | 0.36750 / 0.39500 | 0/1 | 4.77% | 1.88% | 11.6% | 0.51% | 3.94% | 6.62% |

## Pass 006 · TabRivet versus sklearn

Each [linear control](../linear.py) ran once. Text uses logistic regression, other classification tasks use ridge classification, and regression tasks use ridge regression.

| Split | Metric | TabRivet / sklearn | Fit wall | Fit CPU | Fit RSS | 1 row | 64 rows | Serve RSS |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Cancer | ROC-AUC ↑ | 0.99603 / 0.99769 | 68.1% | 7.48% | 7.69% | 3.60% | 173.5% | 1.93% |
| Bank | AP ↑ | 0.43658 / 0.40991 | 125.0% | 97.4% | 7.00% | 4.35% | 159.3% | 1.96% |
| Card fraud | AP ↑ | 0.81504 / 0.79159 | 522.6% | 511.9% | 3.76% | 1.31% | 59.8% | 1.92% |
| Forest Cover | Accuracy ↑ | 0.85986 / 0.69989 | 682.7% | 706.8% | 1.55% | 6.02% | 397.7% | 2.01% |
| Fashion-MNIST | Accuracy ↑ | 0.88527 / 0.81260 | 79.0% | 95.8% | 2.60% | 18.9% | 322.1% | 3.14% |
| HAR | Macro-F1 ↑ | 0.93921 / 0.96850 | 180.6% | 165.3% | 12.2% | 15.5% | 421.5% | 2.81% |
| 20 Newsgroups | Macro-F1 ↑ | 0.67768 / 0.66092 | 15.2% | 15.6% | 7.77% | 0.36% | 8.10% | 5.57% |
| IMDb | Accuracy ↑ | 0.88588 / 0.88860 | 27.1% | 29.6% | 39.4% | 1.40% | 86.3% | 4.31% |
| MovieLens 100K | RMSE ↓ | 0.95510 / 0.96206 | 319.5% | 286.2% | 15.7% | 0.80% | 7.75% | 2.31% |
| Bike Sharing | MAE ↓ | 104.65051 / 160.66313 | 103.7% | 48.6% | 8.16% | 3.86% | 197.9% | 1.87% |
| Housing | RMSE ↓ | 60,731.11 / 69,951.94 | 99.5% | 50.5% | 8.10% | 3.04% | 167.9% | 1.84% |
| Concrete · random | RMSE ↓ | 6.34477 / 9.74465 | 88.8% | 11.8% | 7.61% | 3.75% | 139.0% | 1.87% |
| Concrete · grouped | RMSE ↓ | 5.57926 / 9.73890 | 173.6% | 23.4% | 7.79% | 3.43% | 137.5% | 1.87% |
| Adult | ROC-AUC ↑ | 0.91015 / 0.89244 | 195.1% | 141.9% | 6.42% | 3.19% | 144.3% | 1.99% |
| ECG5000 | Macro-F1 ↑ | 0.42982 / 0.49873 | 19.6% | 4.52% | 8.65% | 5.09% | 188.5% | 2.14% |
| Energy · heating | RMSE ↓ | 5.27191 / 3.86639 | 18.8% | 2.93% | 7.61% | 2.59% | 231.6% | 1.87% |
| Energy · cooling | RMSE ↓ | 5.98539 / 4.19507 | 28.3% | 3.11% | 7.57% | 2.53% | 127.0% | 1.86% |
| Ames · log price | RMSE ↓ | 0.14191 / 0.15042 | 37.8% | 13.9% | 9.63% | 4.95% | 177.9% | 2.21% |
| MolHIV | ROC-AUC ↑ | 0.73295 / 0.73265 | 176.8% | 154.3% | 6.68% | 2.70% | 155.9% | 2.02% |
| Home Credit | ROC-AUC ↑ | 0.75011 / 0.74859 | 452.7% | 474.0% | 1.28% | 7.41% | 228.2% | 2.22% |
| Santander | ROC-AUC ↑ | 0.85157 / 0.85963 | 765.4% | 870.6% | 1.86% | 4.96% | 226.9% | 2.23% |
| Porto Seguro | Gini ↑ | 0.25823 / 0.26050 | 199.5% | 201.5% | 0.76% | 8.89% | 410.6% | 2.14% |
| IEEE-CIS | ROC-AUC ↑ | 0.84669 / 0.77125 | 437.8% | 432.5% | 1.39% | 1.78% | 128.5% | 2.01% |
| Rossmann | RMSPE ↓ | 0.19888 / 0.48470 | 572.1% | 613.3% | 1.01% | 4.98% | 308.1% | 1.97% |
| Olist | AP ↑ | 0.04624 / 0.06558 | 144.5% | 128.6% | 6.11% | 1.79% | 126.0% | 1.89% |
| Yellow Taxi | MAE ↓ | 460.64851 / 493.30886 | 585.8% | 624.3% | 0.88% | 7.41% | 515.1% | 1.91% |
| RelBench churn | ROC-AUC ↑ | 0.64933 / 0.63095 | 2,898.2% | 3,144.1% | 1.05% | 3.71% | 194.8% | 1.86% |
| CIFAR-10 | Accuracy ↑ | 0.53690 / 0.40660 | 169.7% | 159.9% | 4.65% | 8.16% | 310.0% | 2.24% |
| OGBN-Arxiv | Accuracy ↑ | 0.54085 / 0.46886 | 230.7% | 223.1% | 2.90% | 11.4% | 402.0% | 2.14% |
| ESC-50 · fold 1 | Accuracy ↑ | 0.29750 / 0.25750 | 45.7% | 18.5% | 11.1% | 9.24% | 277.6% | 2.25% |
| ESC-50 · fold 2 | Accuracy ↑ | 0.32000 / 0.26250 | 55.8% | 23.2% | 9.72% | 10.2% | 382.7% | 2.25% |
| ESC-50 · fold 3 | Accuracy ↑ | 0.34750 / 0.23250 | 58.9% | 24.3% | 9.76% | 9.09% | 408.4% | 2.25% |
| ESC-50 · fold 4 | Accuracy ↑ | 0.34000 / 0.28250 | 60.3% | 23.7% | 9.56% | 8.40% | 382.8% | 2.24% |
| ESC-50 · fold 5 | Accuracy ↑ | 0.36750 / 0.25000 | 69.1% | 27.4% | 9.19% | 9.65% | 375.6% | 2.25% |

See the [probe differences](006.md#fresh-fits-versus-the-published-baseline). The out-of-tolerance scores did not change a class decision.

[Full-pass history](trends.md) · [Rebuild from the numbered measurements](README.md#generate-and-verify-a-report)
