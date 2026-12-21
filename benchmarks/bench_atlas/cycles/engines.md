# TabRivet versus XGBoost and scikit-learn

In [pass 005](005.md), TabRivet had the better mean primary score on **14 of 34** main splits against XGBoost and **25** against sklearn. It beat both on **9**. TabRivet had lower batch-64 p95 on **34** splits against XGBoost and **5** against sklearn.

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

**All six against XGBoost on every seed in every pass:** Forest Cover, HAR, 20 Newsgroups, IMDb, CIFAR-10, OGBN-Arxiv. The [scale screen](../scale.md) has one seed per split; the other splits have three.

**Better mean but fewer seed wins in pass 005:** Fashion-MNIST (1/3). TabRivet led XGBoost on the mean primary score but won fewer than two seeds.

## Reading the cost columns

Each cost is **TabRivet as a percentage of the reference**: 50% means half the cost, 200% means twice the cost. Ratios divide medians, not individual requests. The two latency columns use warm p95 for one row and a batch of 64. RSS is peak resident memory for the fit or serving process. [Absolute seconds, microseconds and MiB](005.md#scores-latency-and-ram).

The neural CLI reads CSV and learns preprocessing. Native text and both controls start from encoded files. The tree worker constructs a DMatrix per request; the [in-place XGBoost C API](../scores.md#in-place-requests) has a different cost. sklearn timings include the Python boundary. These are measured paths on a shared host, not isolated library speedups.

Fit CPU uses [worker user plus system seconds](README.md#cpu-time-in-supervised-fits). Only fit wall enters the six-way count, so passes without CPU records remain comparable.

## Pass 005 · TabRivet versus XGBoost

Seed wins count strictly better primary scores for TabRivet on matching seeds. A mean can lead even when most seeds lose. The scale screen uses only seed 42.

| Split | Metric | TabRivet / XGBoost | Seed wins | Fit wall | Fit CPU | Fit RSS | 1 row | 64 rows | Serve RSS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Cancer | ROC-AUC ↑ | 0.99603 / 0.99361 | 3/3 | 857.4% | 140.2% | 79.4% | 4.54% | 34.5% | 41.3% |
| Bank | AP ↑ | 0.43658 / 0.46631 | 0/3 | 324.9% | 246.7% | 18.8% | 6.74% | 29.1% | 36.8% |
| Card fraud | AP ↑ | 0.81504 / 0.79934 | 3/3 | 229.9% | 223.5% | 4.37% | 6.87% | 36.7% | 39.3% |
| Forest Cover | Accuracy ↑ | 0.85986 / 0.81410 | 3/3 | 64.7% | 61.8% | 1.48% | 1.94% | 8.56% | 17.1% |
| Fashion-MNIST | Accuracy ↑ | 0.88527 / 0.88503 | 1/3 | 10.1% | 9.80% | 1.91% | 5.72% | 20.0% | 18.6% |
| HAR | Macro-F1 ↑ | 0.93921 / 0.93581 | 3/3 | 16.3% | 14.6% | 6.67% | 4.17% | 19.7% | 29.8% |
| 20 Newsgroups | Macro-F1 ↑ | 0.67768 / 0.55655 | 3/3 | 0.34% | 0.33% | 4.72% | 1.72% | 1.39% | 47.9% |
| IMDb | Accuracy ↑ | 0.88588 / 0.81384 | 3/3 | 1.80% | 1.90% | 5.79% | 4.44% | 8.38% | 76.8% |
| MovieLens 100K | RMSE ↓ | 0.95510 / 1.06074 | 3/3 | 384.5% | 362.3% | 103.2% | 0.83% | 0.88% | 42.9% |
| Bike Sharing | MAE ↓ | 104.65051 / 63.29241 | 0/3 | 1,522.1% | 743.3% | 75.3% | 5.13% | 26.6% | 32.2% |
| Housing | RMSE ↓ | 60,731.11 / 46,908.15 | 0/3 | 556.5% | 362.9% | 56.9% | 3.63% | 19.1% | 28.2% |
| Concrete · random | RMSE ↓ | 6.34477 / 5.94398 | 1/3 | 1,799.1% | 323.2% | 100.1% | 6.91% | 61.1% | 41.8% |
| Concrete · grouped | RMSE ↓ | 5.57926 / 5.19900 | 0/3 | 1,490.7% | 381.4% | 93.1% | 2.46% | 19.8% | 37.3% |
| Adult | ROC-AUC ↑ | 0.91015 / 0.92702 | 0/3 | 264.8% | 201.0% | 12.9% | 4.62% | 25.3% | 33.3% |
| ECG5000 | Macro-F1 ↑ | 0.42982 / 0.53290 | 0/3 | 17.7% | 8.17% | 42.6% | 7.86% | 28.3% | 40.5% |
| Energy · heating | RMSE ↓ | 5.27191 / 12.84434 | 3/3 | 525.7% | 198.7% | 102.6% | 5.98% | 31.9% | 36.7% |
| Energy · cooling | RMSE ↓ | 5.98539 / 12.06443 | 3/3 | 748.0% | 202.9% | 103.1% | 1.00% | 16.4% | 37.1% |
| Ames · log price | RMSE ↓ | 0.14191 / 0.13882 | 0/3 | 100.3% | 42.3% | 43.1% | 7.01% | 17.6% | 39.5% |
| MolHIV | ROC-AUC ↑ | 0.73295 / 0.75370 | 1/3 | 252.2% | 235.9% | 12.1% | 6.94% | 31.6% | 39.0% |
| Home Credit | ROC-AUC ↑ | 0.75011 / 0.76097 | 0/1 | 63.7% | 62.8% | 1.06% | 6.83% | 39.1% | 34.0% |
| Santander | ROC-AUC ↑ | 0.85157 / 0.87050 | 0/1 | 40.4% | 40.5% | 1.44% | 6.55% | 22.5% | 32.6% |
| Porto Seguro | Gini ↑ | 0.25823 / 0.27668 | 0/1 | 77.5% | 75.4% | 0.59% | 8.54% | 36.1% | 38.4% |
| IEEE-CIS | ROC-AUC ↑ | 0.84669 / 0.88695 | 0/1 | 124.6% | 121.4% | 1.26% | 4.96% | 28.8% | 30.6% |
| Rossmann | RMSPE ↓ | 0.19888 / 0.40451 | 1/1 | 138.7% | 137.5% | 0.70% | 6.07% | 25.5% | 39.4% |
| Olist | AP ↑ | 0.04624 / 0.07303 | 0/1 | 205.3% | 181.7% | 14.9% | 4.87% | 24.7% | 32.7% |
| Yellow Taxi | MAE ↓ | 460.64851 / 459.49557 | 0/1 | 150.1% | 195.0% | 0.54% | 2.27% | 28.5% | 38.3% |
| RelBench churn | ROC-AUC ↑ | 0.64933 / 0.64895 | 1/1 | 483.4% | 476.6% | 1.16% | 8.06% | 61.7% | 39.1% |
| CIFAR-10 | Accuracy ↑ | 0.53690 / 0.48900 | 1/1 | 18.4% | 17.3% | 3.61% | 4.23% | 13.9% | 18.1% |
| OGBN-Arxiv | Accuracy ↑ | 0.54085 / 0.48337 | 1/1 | 8.66% | 8.56% | 2.64% | 1.01% | 8.53% | 8.94% |
| ESC-50 · fold 1 | Accuracy ↑ | 0.29750 / 0.35500 | 0/1 | 4.37% | 2.08% | 14.6% | 0.80% | 5.61% | 8.96% |
| ESC-50 · fold 2 | Accuracy ↑ | 0.32000 / 0.36500 | 0/1 | 3.31% | 1.34% | 13.4% | 0.85% | 5.15% | 8.15% |
| ESC-50 · fold 3 | Accuracy ↑ | 0.34750 / 0.42000 | 0/1 | 3.82% | 2.00% | 13.1% | 0.46% | 3.36% | 5.39% |
| ESC-50 · fold 4 | Accuracy ↑ | 0.34000 / 0.42000 | 0/1 | 3.66% | 1.57% | 13.3% | 0.81% | 4.56% | 8.51% |
| ESC-50 · fold 5 | Accuracy ↑ | 0.36750 / 0.39500 | 0/1 | 2.48% | 1.19% | 20.2% | 0.40% | 3.53% | 5.90% |

## Pass 005 · TabRivet versus sklearn

Each [linear control](../linear.py) ran once. Text uses logistic regression, other classification tasks use ridge classification, and regression tasks use ridge regression.

| Split | Metric | TabRivet / sklearn | Fit wall | Fit CPU | Fit RSS | 1 row | 64 rows | Serve RSS |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Cancer | ROC-AUC ↑ | 0.99603 / 0.99769 | 38.5% | 5.94% | 7.72% | 2.86% | 59.1% | 1.90% |
| Bank | AP ↑ | 0.43658 / 0.40991 | 134.7% | 103.5% | 6.75% | 3.90% | 149.8% | 1.96% |
| Card fraud | AP ↑ | 0.81504 / 0.79159 | 469.5% | 462.0% | 3.68% | 4.87% | 234.4% | 1.90% |
| Forest Cover | Accuracy ↑ | 0.85986 / 0.69989 | 958.1% | 970.8% | 1.57% | 5.13% | 208.5% | 1.98% |
| Fashion-MNIST | Accuracy ↑ | 0.88527 / 0.81260 | 164.4% | 168.6% | 2.88% | 35.3% | 799.9% | 3.20% |
| HAR | Macro-F1 ↑ | 0.93921 / 0.96850 | 127.9% | 121.0% | 11.7% | 15.9% | 209.9% | 2.81% |
| 20 Newsgroups | Macro-F1 ↑ | 0.67768 / 0.66092 | 15.1% | 15.2% | 7.86% | 0.31% | 8.83% | 5.63% |
| IMDb | Accuracy ↑ | 0.88588 / 0.88860 | 38.2% | 38.1% | 38.6% | 4.51% | 120.4% | 4.23% |
| MovieLens 100K | RMSE ↓ | 0.95510 / 0.96206 | 231.8% | 229.8% | 18.4% | 0.50% | 17.4% | 2.32% |
| Bike Sharing | MAE ↓ | 104.65051 / 160.66313 | 115.9% | 55.1% | 8.06% | 4.09% | 185.1% | 1.86% |
| Housing | RMSE ↓ | 60,731.11 / 69,951.94 | 99.0% | 66.4% | 8.24% | 1.58% | 54.3% | 1.85% |
| Concrete · random | RMSE ↓ | 6.34477 / 9.74465 | 52.8% | 8.55% | 7.68% | 3.25% | 166.2% | 1.86% |
| Concrete · grouped | RMSE ↓ | 5.57926 / 9.73890 | 82.8% | 17.7% | 7.93% | 3.31% | 277.9% | 1.87% |
| Adult | ROC-AUC ↑ | 0.91015 / 0.89244 | 199.6% | 135.1% | 6.59% | 3.40% | 196.1% | 1.98% |
| ECG5000 | Macro-F1 ↑ | 0.42982 / 0.49873 | 6.31% | 3.35% | 9.70% | 6.29% | 282.3% | 2.15% |
| Energy · heating | RMSE ↓ | 5.27191 / 3.86639 | 11.3% | 2.77% | 7.67% | 3.39% | 173.4% | 1.87% |
| Energy · cooling | RMSE ↓ | 5.98539 / 4.19507 | 10.7% | 2.94% | 7.75% | 3.39% | 514.6% | 1.86% |
| Ames · log price | RMSE ↓ | 0.14191 / 0.15042 | 16.6% | 7.90% | 11.3% | 6.53% | 114.6% | 2.21% |
| MolHIV | ROC-AUC ↑ | 0.73295 / 0.73265 | 219.2% | 169.1% | 6.88% | 5.01% | 215.8% | 2.01% |
| Home Credit | ROC-AUC ↑ | 0.75011 / 0.74859 | 418.1% | 414.6% | 1.32% | 6.15% | 493.0% | 2.27% |
| Santander | ROC-AUC ↑ | 0.85157 / 0.85963 | 894.4% | 972.5% | 1.96% | 8.48% | 301.5% | 2.22% |
| Porto Seguro | Gini ↑ | 0.25823 / 0.26050 | 179.6% | 190.2% | 0.73% | 8.32% | 279.9% | 2.13% |
| IEEE-CIS | ROC-AUC ↑ | 0.84669 / 0.77125 | 582.8% | 605.7% | 1.43% | 2.71% | 261.7% | 1.98% |
| Rossmann | RMSPE ↓ | 0.19888 / 0.48470 | 510.5% | 520.4% | 0.99% | 4.12% | 190.0% | 1.95% |
| Olist | AP ↑ | 0.04624 / 0.06558 | 184.3% | 163.4% | 6.12% | 3.58% | 138.0% | 1.89% |
| Yellow Taxi | MAE ↓ | 460.64851 / 493.30886 | 394.3% | 534.9% | 0.88% | 3.03% | 199.4% | 1.89% |
| RelBench churn | ROC-AUC ↑ | 0.64933 / 0.63095 | 3,833.3% | 4,368.7% | 1.05% | 4.43% | 164.5% | 1.86% |
| CIFAR-10 | Accuracy ↑ | 0.53690 / 0.40660 | 159.4% | 151.7% | 4.64% | 9.01% | 201.2% | 2.22% |
| OGBN-Arxiv | Accuracy ↑ | 0.54085 / 0.46886 | 136.1% | 139.0% | 2.89% | 5.37% | 302.4% | 2.21% |
| ESC-50 · fold 1 | Accuracy ↑ | 0.29750 / 0.25750 | 55.6% | 26.5% | 10.1% | 9.33% | 375.5% | 2.25% |
| ESC-50 · fold 2 | Accuracy ↑ | 0.32000 / 0.26250 | 56.4% | 22.9% | 10.1% | 7.79% | 283.7% | 2.23% |
| ESC-50 · fold 3 | Accuracy ↑ | 0.34750 / 0.23250 | 68.1% | 36.1% | 10.7% | 9.24% | 297.2% | 2.21% |
| ESC-50 · fold 4 | Accuracy ↑ | 0.34000 / 0.28250 | 57.4% | 24.8% | 9.64% | 10.2% | 338.7% | 2.25% |
| ESC-50 · fold 5 | Accuracy ↑ | 0.36750 / 0.25000 | 18.9% | 10.4% | 9.42% | 1.33% | 85.5% | 2.26% |

See the [probe differences](005.md#fresh-fits-versus-the-published-baseline). The out-of-tolerance scores did not change a class decision.

[Full-pass history](trends.md) · [Rebuild from the numbered measurements](README.md#generate-and-verify-a-report)
