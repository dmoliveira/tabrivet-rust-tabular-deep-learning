# TabRivet versus XGBoost and scikit-learn

In [pass 004](004.md), TabRivet had the better mean primary score on **14 of 34** main splits against XGBoost and **25** against sklearn. It beat both on **9**. TabRivet had lower batch-64 p95 on **31** splits against XGBoost and **8** against sklearn.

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

**All six against XGBoost on every seed in every pass:** Forest Cover, HAR, 20 Newsgroups, IMDb, CIFAR-10, OGBN-Arxiv. The [scale screen](../scale.md) has one seed per split; the other splits have three.

**Better mean but fewer seed wins in pass 004:** Fashion-MNIST (1/3). TabRivet led XGBoost on the mean primary score but won fewer than two seeds.

## Reading the cost columns

Each cost is **TabRivet as a percentage of the reference**: 50% means half the cost, 200% means twice the cost. Ratios divide medians, not individual requests. The two latency columns use warm p95 for one row and a batch of 64. RSS is peak resident memory for the fit or serving process. [Absolute seconds, microseconds and MiB](004.md#scores-latency-and-ram).

The neural CLI reads CSV and learns preprocessing. Native text and both controls start from encoded files. The tree worker constructs a DMatrix per request; the [in-place XGBoost C API](../scores.md#in-place-requests) has a different cost. sklearn timings include the Python boundary. These are measured paths on a shared host, not isolated library speedups.

Fit CPU uses [worker user plus system seconds](README.md#cpu-time-in-supervised-fits). Only fit wall enters the six-way count, so passes without CPU records remain comparable.

## Pass 004 · TabRivet versus XGBoost

Seed wins count strictly better primary scores for TabRivet on matching seeds. A mean can lead even when most seeds lose. The scale screen uses only seed 42.

| Split | Metric | TabRivet / XGBoost | Seed wins | Fit wall | Fit CPU | Fit RSS | 1 row | 64 rows | Serve RSS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Cancer | ROC-AUC ↑ | 0.99603 / 0.99361 | 3/3 | 1,508.3% | 160.1% | 80.0% | 6.78% | 47.4% | 41.2% |
| Bank | AP ↑ | 0.43658 / 0.46631 | 0/3 | 405.6% | 329.2% | 19.5% | 4.94% | 21.3% | 36.9% |
| Card fraud | AP ↑ | 0.81504 / 0.79934 | 3/3 | 338.2% | 310.2% | 4.44% | 6.60% | 27.0% | 39.6% |
| Forest Cover | Accuracy ↑ | 0.85986 / 0.81410 | 3/3 | 54.0% | 52.6% | 1.48% | 2.89% | 9.54% | 18.3% |
| Fashion-MNIST | Accuracy ↑ | 0.88527 / 0.88503 | 1/3 | 8.50% | 8.68% | 1.97% | 5.88% | 17.4% | 19.8% |
| HAR | Macro-F1 ↑ | 0.93921 / 0.93581 | 3/3 | 15.2% | 13.7% | 7.03% | 3.99% | 19.6% | 28.8% |
| 20 Newsgroups | Macro-F1 ↑ | 0.67768 / 0.55655 | 3/3 | 0.46% | 0.47% | 5.23% | 0.76% | 2.00% | 47.0% |
| IMDb | Accuracy ↑ | 0.88588 / 0.81384 | 3/3 | 1.53% | 1.51% | 5.96% | 2.27% | 6.51% | 80.7% |
| MovieLens 100K | RMSE ↓ | 0.95510 / 1.06074 | 3/3 | 401.6% | 343.2% | 94.9% | 0.72% | 0.68% | 42.5% |
| Bike Sharing | MAE ↓ | 104.65051 / 63.29241 | 0/3 | 1,238.5% | 707.9% | 73.8% | 3.91% | 21.3% | 31.6% |
| Housing | RMSE ↓ | 60,731.11 / 46,908.15 | 0/3 | 547.6% | 362.7% | 51.4% | 3.40% | 15.2% | 27.9% |
| Concrete · random | RMSE ↓ | 6.34477 / 5.94398 | 1/3 | 2,063.3% | 405.5% | 100.1% | 7.84% | 82.4% | 41.6% |
| Concrete · grouped | RMSE ↓ | 5.57926 / 5.19900 | 0/3 | 2,054.0% | 378.8% | 88.4% | 5.56% | 38.9% | 38.1% |
| Adult | ROC-AUC ↑ | 0.91015 / 0.92702 | 0/3 | 271.9% | 217.9% | 13.0% | 4.09% | 14.8% | 33.2% |
| ECG5000 | Macro-F1 ↑ | 0.42982 / 0.53290 | 0/3 | 14.8% | 7.81% | 42.7% | 6.67% | 157.7% | 39.1% |
| Energy · heating | RMSE ↓ | 5.27191 / 12.84434 | 3/3 | 880.6% | 210.0% | 102.4% | 4.92% | 35.1% | 38.0% |
| Energy · cooling | RMSE ↓ | 5.98539 / 12.06443 | 3/3 | 979.1% | 197.6% | 104.4% | 4.85% | 29.3% | 37.6% |
| Ames · log price | RMSE ↓ | 0.14191 / 0.13882 | 0/3 | 164.0% | 41.3% | 35.6% | 6.56% | 20.9% | 37.3% |
| MolHIV | ROC-AUC ↑ | 0.73295 / 0.75370 | 1/3 | 216.4% | 187.8% | 12.3% | 7.15% | 35.5% | 38.5% |
| Home Credit | ROC-AUC ↑ | 0.75011 / 0.76097 | 0/1 | 85.9% | 63.5% | 1.03% | 6.39% | 169.7% | 33.0% |
| Santander | ROC-AUC ↑ | 0.85157 / 0.87050 | 0/1 | 33.9% | 43.2% | 1.47% | 6.36% | 33.9% | 30.8% |
| Porto Seguro | Gini ↑ | 0.25823 / 0.27668 | 0/1 | 83.4% | 67.0% | 0.64% | 5.13% | 25.8% | 36.9% |
| IEEE-CIS | ROC-AUC ↑ | 0.84669 / 0.88695 | 0/1 | 95.8% | 103.6% | 1.29% | 2.77% | 114.7% | 31.0% |
| Rossmann | RMSPE ↓ | 0.19888 / 0.40451 | 1/1 | 136.0% | 146.9% | 0.65% | 6.52% | 22.3% | 39.7% |
| Olist | AP ↑ | 0.04624 / 0.07303 | 0/1 | 237.1% | 190.9% | 14.5% | 4.25% | 16.0% | 32.8% |
| Yellow Taxi | MAE ↓ | 460.64851 / 459.49557 | 0/1 | 249.1% | 227.6% | 0.56% | 5.11% | 24.4% | 38.9% |
| RelBench churn | ROC-AUC ↑ | 0.64933 / 0.64895 | 1/1 | 295.8% | 299.8% | 1.14% | 3.07% | 50.8% | 40.0% |
| CIFAR-10 | Accuracy ↑ | 0.53690 / 0.48900 | 1/1 | 15.7% | 15.4% | 3.97% | 2.15% | 10.7% | 17.4% |
| OGBN-Arxiv | Accuracy ↑ | 0.54085 / 0.48337 | 1/1 | 9.58% | 9.44% | 2.80% | 1.43% | 7.85% | 9.21% |
| ESC-50 · fold 1 | Accuracy ↑ | 0.29750 / 0.35500 | 0/1 | 4.34% | 2.43% | 16.3% | 0.68% | 4.80% | 8.54% |
| ESC-50 · fold 2 | Accuracy ↑ | 0.32000 / 0.36500 | 0/1 | 3.58% | 1.79% | 15.0% | 0.60% | 3.57% | 7.05% |
| ESC-50 · fold 3 | Accuracy ↑ | 0.34750 / 0.42000 | 0/1 | 3.36% | 1.62% | 11.7% | 0.53% | 4.39% | 5.76% |
| ESC-50 · fold 4 | Accuracy ↑ | 0.34000 / 0.42000 | 0/1 | 4.92% | 2.38% | 13.4% | 0.71% | 4.49% | 8.52% |
| ESC-50 · fold 5 | Accuracy ↑ | 0.36750 / 0.39500 | 0/1 | 4.17% | 1.73% | 12.3% | 0.54% | 4.29% | 6.50% |

## Pass 004 · TabRivet versus sklearn

Each [linear control](../linear.py) ran once. Text uses logistic regression, other classification tasks use ridge classification, and regression tasks use ridge regression.

| Split | Metric | TabRivet / sklearn | Fit wall | Fit CPU | Fit RSS | 1 row | 64 rows | Serve RSS |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Cancer | ROC-AUC ↑ | 0.99603 / 0.99769 | 70.5% | 7.49% | 7.92% | 3.91% | 146.7% | 1.91% |
| Bank | AP ↑ | 0.43658 / 0.40991 | 126.3% | 116.2% | 6.97% | 1.60% | 98.0% | 1.97% |
| Card fraud | AP ↑ | 0.81504 / 0.79159 | 574.8% | 598.2% | 3.72% | 2.27% | 47.6% | 1.90% |
| Forest Cover | Accuracy ↑ | 0.85986 / 0.69989 | 474.7% | 511.9% | 1.55% | 7.14% | 243.9% | 2.01% |
| Fashion-MNIST | Accuracy ↑ | 0.88527 / 0.81260 | 256.9% | 246.9% | 2.97% | 18.2% | 466.6% | 3.15% |
| HAR | Macro-F1 ↑ | 0.93921 / 0.96850 | 127.2% | 121.9% | 12.3% | 23.7% | 681.7% | 2.80% |
| 20 Newsgroups | Macro-F1 ↑ | 0.67768 / 0.66092 | 15.3% | 17.3% | 7.94% | 0.33% | 14.8% | 5.71% |
| IMDb | Accuracy ↑ | 0.88588 / 0.88860 | 31.4% | 32.5% | 38.6% | 3.42% | 115.6% | 4.35% |
| MovieLens 100K | RMSE ↓ | 0.95510 / 0.96206 | 213.2% | 238.5% | 17.9% | 0.63% | 19.1% | 2.32% |
| Bike Sharing | MAE ↓ | 104.65051 / 160.66313 | 78.3% | 49.3% | 8.22% | 3.62% | 166.3% | 1.86% |
| Housing | RMSE ↓ | 60,731.11 / 69,951.94 | 132.9% | 87.5% | 8.26% | 4.55% | 215.9% | 1.84% |
| Concrete · random | RMSE ↓ | 6.34477 / 9.74465 | 63.1% | 11.1% | 7.79% | 2.28% | 29.6% | 1.85% |
| Concrete · grouped | RMSE ↓ | 5.57926 / 9.73890 | 88.3% | 14.7% | 7.93% | 2.52% | 210.0% | 1.86% |
| Adult | ROC-AUC ↑ | 0.91015 / 0.89244 | 132.5% | 118.6% | 6.64% | 1.37% | 66.8% | 1.97% |
| ECG5000 | Macro-F1 ↑ | 0.42982 / 0.49873 | 4.01% | 3.11% | 9.88% | 3.99% | 1,974.1% | 2.16% |
| Energy · heating | RMSE ↓ | 5.27191 / 3.86639 | 15.6% | 3.15% | 7.72% | 2.60% | 139.6% | 1.87% |
| Energy · cooling | RMSE ↓ | 5.98539 / 4.19507 | 15.2% | 2.76% | 7.84% | 3.97% | 197.6% | 1.88% |
| Ames · log price | RMSE ↓ | 0.14191 / 0.15042 | 27.4% | 6.77% | 9.14% | 5.38% | 248.0% | 2.22% |
| MolHIV | ROC-AUC ↑ | 0.73295 / 0.73265 | 142.1% | 136.5% | 7.00% | 2.68% | 138.9% | 2.01% |
| Home Credit | ROC-AUC ↑ | 0.75011 / 0.74859 | 442.0% | 374.6% | 1.26% | 5.82% | 2,154.0% | 2.23% |
| Santander | ROC-AUC ↑ | 0.85157 / 0.85963 | 329.9% | 635.2% | 1.97% | 5.92% | 447.7% | 2.25% |
| Porto Seguro | Gini ↑ | 0.25823 / 0.26050 | 266.7% | 195.8% | 0.75% | 2.13% | 135.9% | 2.15% |
| IEEE-CIS | ROC-AUC ↑ | 0.84669 / 0.77125 | 406.2% | 509.5% | 1.44% | 3.75% | 776.4% | 2.00% |
| Rossmann | RMSPE ↓ | 0.19888 / 0.48470 | 730.2% | 632.8% | 0.92% | 2.42% | 216.7% | 1.97% |
| Olist | AP ↑ | 0.04624 / 0.06558 | 176.9% | 145.4% | 6.09% | 1.25% | 73.7% | 1.90% |
| Yellow Taxi | MAE ↓ | 460.64851 / 493.30886 | 1,133.6% | 1,032.5% | 0.90% | 3.43% | 216.0% | 1.88% |
| RelBench churn | ROC-AUC ↑ | 0.64933 / 0.63095 | 1,815.0% | 2,078.8% | 1.03% | 1.42% | 94.8% | 1.87% |
| CIFAR-10 | Accuracy ↑ | 0.53690 / 0.40660 | 120.6% | 132.0% | 5.07% | 8.48% | 442.9% | 2.22% |
| OGBN-Arxiv | Accuracy ↑ | 0.54085 / 0.46886 | 267.0% | 266.1% | 3.03% | 11.2% | 267.2% | 2.21% |
| ESC-50 · fold 1 | Accuracy ↑ | 0.29750 / 0.25750 | 59.0% | 33.5% | 11.5% | 11.5% | 425.6% | 2.23% |
| ESC-50 · fold 2 | Accuracy ↑ | 0.32000 / 0.26250 | 50.1% | 25.3% | 11.1% | 9.89% | 345.4% | 2.24% |
| ESC-50 · fold 3 | Accuracy ↑ | 0.34750 / 0.23250 | 47.6% | 23.0% | 9.64% | 10.5% | 406.2% | 2.24% |
| ESC-50 · fold 4 | Accuracy ↑ | 0.34000 / 0.28250 | 69.8% | 34.0% | 9.68% | 7.92% | 292.7% | 2.24% |
| ESC-50 · fold 5 | Accuracy ↑ | 0.36750 / 0.25000 | 53.7% | 22.3% | 9.59% | 11.9% | 475.7% | 2.24% |

See the [probe differences](004.md#fresh-fits-versus-the-published-baseline). The out-of-tolerance scores did not change a class decision.

[Full-pass history](trends.md) · [Rebuild from the numbered measurements](README.md#generate-and-verify-a-report)
