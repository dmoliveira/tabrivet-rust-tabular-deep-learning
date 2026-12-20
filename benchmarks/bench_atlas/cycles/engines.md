# TabRivet versus XGBoost and scikit-learn

In [pass 003](003.md), TabRivet had the better mean primary score on **14 of 34** main splits against XGBoost and **25** against sklearn. It beat both on **9**. TabRivet had lower batch-64 p95 on **34** splits against XGBoost and **8** against sklearn.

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

**All six against XGBoost on every seed in every pass:** Forest Cover, HAR, 20 Newsgroups, IMDb, CIFAR-10, OGBN-Arxiv. The [scale screen](../scale.md) has one seed per split; the other splits have three.

**Better mean but fewer seed wins in pass 003:** Fashion-MNIST (1/3). TabRivet led XGBoost on the mean primary score but won fewer than two seeds.

## Reading the cost columns

Each cost is **TabRivet as a percentage of the reference**: 50% means half the cost, 200% means twice the cost. Ratios divide medians, not individual requests. The two latency columns use warm p95 for one row and a batch of 64. RSS is peak resident memory for the fit or serving process. [Absolute seconds, microseconds and MiB](003.md#scores-latency-and-ram).

The neural CLI reads CSV and learns preprocessing. Native text and both controls start from encoded files. The tree worker constructs a DMatrix per request; the [in-place XGBoost C API](../scores.md#in-place-requests) has a different cost. sklearn timings include the Python boundary. These are measured paths on a shared host, not isolated library speedups.

## Pass 003 · TabRivet versus XGBoost

Seed wins count strictly better primary scores for TabRivet on matching seeds. A mean can lead even when most seeds lose. The scale screen uses only seed 42.

| Split | Metric | TabRivet / XGBoost | Seed wins | Fit wall | Fit RSS | 1 row | 64 rows | Serve RSS |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Cancer | ROC-AUC ↑ | 0.99603 / 0.99361 | 3/3 | 1,413.3% | 78.3% | 5.28% | 43.2% | 41.8% |
| Bank | AP ↑ | 0.43658 / 0.46631 | 0/3 | 345.2% | 19.0% | 5.73% | 26.6% | 36.6% |
| Card fraud | AP ↑ | 0.81504 / 0.79934 | 3/3 | 214.3% | 4.37% | 6.89% | 33.5% | 39.6% |
| Forest Cover | Accuracy ↑ | 0.85986 / 0.81410 | 3/3 | 42.8% | 1.50% | 1.62% | 11.8% | 17.2% |
| Fashion-MNIST | Accuracy ↑ | 0.88527 / 0.88503 | 1/3 | 8.84% | 2.01% | 4.51% | 13.1% | 18.0% |
| HAR | Macro-F1 ↑ | 0.93921 / 0.93581 | 3/3 | 18.2% | 7.87% | 6.42% | 22.9% | 33.8% |
| 20 Newsgroups | Macro-F1 ↑ | 0.67768 / 0.55655 | 3/3 | 0.51% | 4.78% | 1.75% | 1.46% | 48.9% |
| IMDb | Accuracy ↑ | 0.88588 / 0.81384 | 3/3 | 0.99% | 5.80% | 4.77% | 8.04% | 79.3% |
| MovieLens 100K | RMSE ↓ | 0.95510 / 1.06074 | 3/3 | 406.6% | 99.5% | 0.42% | 0.57% | 43.5% |
| Bike Sharing | MAE ↓ | 104.65051 / 63.29241 | 0/3 | 1,296.4% | 75.0% | 2.14% | 17.3% | 31.7% |
| Housing | RMSE ↓ | 60,731.11 / 46,908.15 | 0/3 | 380.0% | 50.9% | 2.61% | 14.7% | 28.4% |
| Concrete · random | RMSE ↓ | 6.34477 / 5.94398 | 1/3 | 2,129.0% | 100.3% | 7.99% | 67.6% | 40.9% |
| Concrete · grouped | RMSE ↓ | 5.57926 / 5.19900 | 0/3 | 2,096.5% | 92.0% | 4.37% | 39.4% | 37.8% |
| Adult | ROC-AUC ↑ | 0.91015 / 0.92702 | 0/3 | 230.5% | 13.0% | 3.71% | 15.1% | 33.1% |
| ECG5000 | Macro-F1 ↑ | 0.42982 / 0.53290 | 0/3 | 18.9% | 41.7% | 3.70% | 14.5% | 40.1% |
| Energy · heating | RMSE ↓ | 5.27191 / 12.84434 | 3/3 | 1,146.9% | 103.0% | 5.40% | 29.1% | 37.7% |
| Energy · cooling | RMSE ↓ | 5.98539 / 12.06443 | 3/3 | 913.9% | 103.9% | 5.21% | 40.9% | 37.4% |
| Ames · log price | RMSE ↓ | 0.14191 / 0.13882 | 0/3 | 124.5% | 42.9% | 5.67% | 19.8% | 39.0% |
| MolHIV | ROC-AUC ↑ | 0.73295 / 0.75370 | 1/3 | 285.9% | 12.3% | 6.09% | 19.8% | 39.0% |
| Home Credit | ROC-AUC ↑ | 0.75011 / 0.76097 | 0/1 | 61.3% | 1.11% | 6.44% | 3.82% | 32.7% |
| Santander | ROC-AUC ↑ | 0.85157 / 0.87050 | 0/1 | 75.1% | 1.46% | 1.95% | 5.89% | 31.2% |
| Porto Seguro | Gini ↑ | 0.25823 / 0.27668 | 0/1 | 72.8% | 0.68% | 5.88% | 6.82% | 36.8% |
| IEEE-CIS | ROC-AUC ↑ | 0.84669 / 0.88695 | 0/1 | 162.4% | 1.27% | 4.03% | 20.5% | 30.9% |
| Rossmann | RMSPE ↓ | 0.19888 / 0.40451 | 1/1 | 137.9% | 0.72% | 5.50% | 30.1% | 39.3% |
| Olist | AP ↑ | 0.04624 / 0.07303 | 0/1 | 192.5% | 14.5% | 4.18% | 19.1% | 31.8% |
| Yellow Taxi | MAE ↓ | 460.64851 / 459.49557 | 0/1 | 219.8% | 0.56% | 8.11% | 54.6% | 38.3% |
| RelBench churn | ROC-AUC ↑ | 0.64933 / 0.64895 | 1/1 | 294.5% | 1.14% | 6.33% | 65.7% | 38.5% |
| CIFAR-10 | Accuracy ↑ | 0.53690 / 0.48900 | 1/1 | 17.9% | 3.43% | 3.77% | 15.6% | 18.3% |
| OGBN-Arxiv | Accuracy ↑ | 0.54085 / 0.48337 | 1/1 | 9.45% | 2.82% | 1.08% | 9.06% | 8.65% |
| ESC-50 · fold 1 | Accuracy ↑ | 0.29750 / 0.35500 | 0/1 | 8.47% | 15.8% | 0.75% | 4.19% | 7.98% |
| ESC-50 · fold 2 | Accuracy ↑ | 0.32000 / 0.36500 | 0/1 | 4.26% | 12.8% | 0.55% | 4.43% | 7.49% |
| ESC-50 · fold 3 | Accuracy ↑ | 0.34750 / 0.42000 | 0/1 | 3.85% | 11.4% | 0.40% | 16.3% | 5.63% |
| ESC-50 · fold 4 | Accuracy ↑ | 0.34000 / 0.42000 | 0/1 | 2.62% | 13.7% | 0.54% | 3.54% | 7.46% |
| ESC-50 · fold 5 | Accuracy ↑ | 0.36750 / 0.39500 | 0/1 | 2.42% | 17.6% | 0.52% | 3.57% | 5.95% |

## Pass 003 · TabRivet versus sklearn

Each [linear control](../linear.py) ran once. Text uses logistic regression, other classification tasks use ridge classification, and regression tasks use ridge regression.

| Split | Metric | TabRivet / sklearn | Fit wall | Fit RSS | 1 row | 64 rows | Serve RSS |
|---|---|---:|---:|---:|---:|---:|---:|
| Cancer | ROC-AUC ↑ | 0.99603 / 0.99769 | 58.1% | 7.72% | 3.62% | 173.7% | 1.93% |
| Bank | AP ↑ | 0.43658 / 0.40991 | 115.0% | 6.80% | 5.88% | 205.6% | 1.96% |
| Card fraud | AP ↑ | 0.81504 / 0.79159 | 386.1% | 3.66% | 3.37% | 142.5% | 1.89% |
| Forest Cover | Accuracy ↑ | 0.85986 / 0.69989 | 695.4% | 1.59% | 4.72% | 282.1% | 1.99% |
| Fashion-MNIST | Accuracy ↑ | 0.88527 / 0.81260 | 161.1% | 3.03% | 33.0% | 579.0% | 3.15% |
| HAR | Macro-F1 ↑ | 0.93921 / 0.96850 | 164.9% | 13.9% | 15.9% | 422.0% | 2.83% |
| 20 Newsgroups | Macro-F1 ↑ | 0.67768 / 0.66092 | 32.9% | 7.94% | 0.25% | 4.08% | 5.61% |
| IMDb | Accuracy ↑ | 0.88588 / 0.88860 | 13.7% | 38.9% | 4.42% | 72.6% | 4.24% |
| MovieLens 100K | RMSE ↓ | 0.95510 / 0.96206 | 229.1% | 18.2% | 1.12% | 10.2% | 2.36% |
| Bike Sharing | MAE ↓ | 104.65051 / 160.66313 | 95.8% | 8.30% | 1.38% | 95.2% | 1.87% |
| Housing | RMSE ↓ | 60,731.11 / 69,951.94 | 92.3% | 8.24% | 0.80% | 37.6% | 1.87% |
| Concrete · random | RMSE ↓ | 6.34477 / 9.74465 | 56.6% | 7.88% | 2.65% | 131.4% | 1.86% |
| Concrete · grouped | RMSE ↓ | 5.57926 / 9.73890 | 100.8% | 7.96% | 2.79% | 143.2% | 1.87% |
| Adult | ROC-AUC ↑ | 0.91015 / 0.89244 | 141.5% | 6.59% | 3.44% | 137.2% | 1.98% |
| ECG5000 | Macro-F1 ↑ | 0.42982 / 0.49873 | 8.86% | 9.55% | 4.69% | 243.9% | 2.19% |
| Energy · heating | RMSE ↓ | 5.27191 / 3.86639 | 13.0% | 7.70% | 3.31% | 117.9% | 1.87% |
| Energy · cooling | RMSE ↓ | 5.98539 / 4.19507 | 16.1% | 7.80% | 2.55% | 74.3% | 1.88% |
| Ames · log price | RMSE ↓ | 0.14191 / 0.15042 | 21.5% | 11.1% | 5.02% | 282.2% | 2.24% |
| MolHIV | ROC-AUC ↑ | 0.73295 / 0.73265 | 175.7% | 6.93% | 2.25% | 70.5% | 2.02% |
| Home Credit | ROC-AUC ↑ | 0.75011 / 0.74859 | 303.0% | 1.38% | 4.76% | 271.9% | 2.21% |
| Santander | ROC-AUC ↑ | 0.85157 / 0.85963 | 1,580.4% | 1.98% | 4.03% | 96.7% | 2.27% |
| Porto Seguro | Gini ↑ | 0.25823 / 0.26050 | 172.4% | 0.83% | 5.02% | 321.6% | 2.12% |
| IEEE-CIS | ROC-AUC ↑ | 0.84669 / 0.77125 | 972.2% | 1.42% | 3.76% | 130.1% | 1.97% |
| Rossmann | RMSPE ↓ | 0.19888 / 0.48470 | 600.5% | 1.02% | 2.66% | 198.1% | 1.94% |
| Olist | AP ↑ | 0.04624 / 0.06558 | 150.1% | 6.14% | 2.42% | 145.3% | 1.87% |
| Yellow Taxi | MAE ↓ | 460.64851 / 493.30886 | 852.6% | 0.90% | 6.38% | 274.6% | 1.89% |
| RelBench churn | ROC-AUC ↑ | 0.64933 / 0.63095 | 2,287.2% | 1.03% | 4.18% | 195.7% | 1.83% |
| CIFAR-10 | Accuracy ↑ | 0.53690 / 0.40660 | 162.5% | 4.55% | 7.94% | 299.5% | 2.23% |
| OGBN-Arxiv | Accuracy ↑ | 0.54085 / 0.46886 | 120.0% | 3.08% | 4.03% | 138.9% | 2.14% |
| ESC-50 · fold 1 | Accuracy ↑ | 0.29750 / 0.25750 | 124.1% | 11.2% | 8.65% | 372.8% | 2.24% |
| ESC-50 · fold 2 | Accuracy ↑ | 0.32000 / 0.26250 | 49.2% | 9.48% | 9.70% | 353.1% | 2.25% |
| ESC-50 · fold 3 | Accuracy ↑ | 0.34750 / 0.23250 | 21.4% | 9.29% | 5.65% | 884.1% | 2.31% |
| ESC-50 · fold 4 | Accuracy ↑ | 0.34000 / 0.28250 | 20.6% | 9.87% | 8.24% | 242.6% | 2.26% |
| ESC-50 · fold 5 | Accuracy ↑ | 0.36750 / 0.25000 | 30.3% | 10.5% | 4.90% | 285.1% | 2.29% |

See the [probe differences](003.md#fresh-fits-versus-the-published-baseline). The out-of-tolerance scores did not change a class decision.

[Full-pass history](trends.md) · [Rebuild from the numbered measurements](README.md#generate-and-verify-a-report)
