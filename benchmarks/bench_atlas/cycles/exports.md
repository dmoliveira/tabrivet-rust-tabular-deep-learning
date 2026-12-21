# Scoring an entire test file

In [pass 004](004.md), TabRivet exported the test predictions faster than XGBoost on **34 of 34** main splits and faster than sklearn on **34**. Counting training too, TabRivet finished sooner and had a better mean test score on **7** splits against XGBoost and **15** against sklearn.

The [export clock](export.md) includes process startup, model loading, reading the prepared matrix, scoring and writing every output. Rust and XGBoost use slices of up to 512 rows, including a fresh DMatrix per XGBoost slice. The sklearn worker starts Python and scores the matrix in one call. These clocks cannot isolate kernel speed or disk cost.

![Main splits where TabRivet led, by clock and reference. Counts below.](exports.svg)

## Do the two inference clocks agree?

Count strictly lower median times. **Batch** uses warm batch-64 p95 on prepared rows. **Batch only** and **Export only** require a lead on that clock and a loss on the other. A tie counts toward neither reversal. **Joint** requires both lower fit + export and a better [mean primary score](engines.md). **Every seed** requires both on each matching seed. The scale screen has one seed; sklearn has no matching seeds.

| Pass | Against | Batch | Export | Fit + export | Joint | Every seed | Batch only | Export only |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| [001](001.md) | XGBoost | 34 | 34 | 16 | 7 | 6 | 0 | 0 |
| [001](001.md) | sklearn | 3 | 34 | 18 | 12 | — | 0 | 31 |
| [002](002.md) | XGBoost | 34 | 33 | 17 | 7 | 6 | 1 | 0 |
| [002](002.md) | sklearn | 10 | 34 | 22 | 15 | — | 0 | 24 |
| [003](003.md) | XGBoost | 34 | 33 | 16 | 7 | 6 | 1 | 0 |
| [003](003.md) | sklearn | 8 | 34 | 22 | 16 | — | 0 | 26 |
| [004](004.md) | XGBoost | 31 | 34 | 17 | 7 | 6 | 0 | 3 |
| [004](004.md) | sklearn | 8 | 34 | 22 | 15 | — | 0 | 26 |

* **Versus XGBoost, across all passes.** No reversal held in every pass.
* **Versus sklearn, across all passes.** Export only (17): Fashion-MNIST, HAR, Concrete · grouped, ECG5000, Energy · heating, Home Credit, Porto Seguro, IEEE-CIS, Rossmann, Yellow Taxi, CIFAR-10, OGBN-Arxiv, ESC-50 · fold 1, ESC-50 · fold 2, ESC-50 · fold 3, ESC-50 · fold 4, ESC-50 · fold 5.

**Joint lead over XGBoost on every seed in every pass:** Forest Cover, HAR, 20 Newsgroups, IMDb, CIFAR-10, OGBN-Arxiv. These are repeated measurements of the same splits, including related targets and five ESC-50 folds.

## Where did the XGBoost ordering reverse?

Medians in **TabRivet / XGBoost** order. Smaller is faster on each clock.

| Pass | Split | Batch p95 µs | Test export ms | Fit + export s |
|---|---|---:|---:|---:|
| 002 | RelBench churn | 24.416 / 50.417 | 142.000 / 136.752 | 31.695 / 11.071 |
| 003 | RelBench churn | 24.458 / 37.250 | 148.530 / 146.797 | 31.957 / 10.949 |
| 004 | ECG5000 | 780.583 / 494.875 | 30.720 / 55.907 | 0.215 / 1.307 |
| 004 | Home Credit | 897.500 / 528.833 | 234.196 / 449.646 | 29.692 / 34.726 |
| 004 | IEEE-CIS | 468.417 / 408.291 | 212.629 / 512.602 | 21.022 / 22.244 |

## Pass 004 · all main splits

Times in **TabRivet / XGBoost / sklearn** order. Add fit and export within each model before taking the median. This sum excludes shared preparation, encoding, scoring metrics, compatibility checks and the separate serving process. [Test scores, fit time and RAM](004.md#scores-latency-and-ram).

| Split | Test rows | Values per row | Batch p95 µs | Test export ms | Fit + export s |
|---|---:|---:|---:|---:|---:|
| Cancer | 114 | 2 | 26.583 / 56.083 / 18.125 | 4.833 / 7.199 / 742.312 | 0.557 / 0.043 / 1.526 |
| Bank | 9,043 | 2 | 59.375 / 279.333 / 60.583 | 18.825 / 42.520 / 1,435.704 | 2.124 / 0.569 / 3.103 |
| Card fraud | 56,962 | 2 | 41.125 / 152.417 / 86.333 | 51.463 / 102.682 / 1,270.501 | 9.392 / 2.868 / 2.896 |
| Forest Cover | 116,203 | 7 | 38.625 / 405.000 / 15.834 | 107.497 / 658.396 / 959.610 | 15.082 / 28.383 / 4.114 |
| Fashion-MNIST | 10,000 | 10 | 158.250 / 911.333 / 33.916 | 54.258 / 156.743 / 763.942 | 24.908 / 292.297 / 10.430 |
| HAR | 2,947 | 6 | 189.458 / 967.125 / 27.792 | 28.538 / 57.681 / 1,040.614 | 3.331 / 21.760 / 3.639 |
| 20 Newsgroups | 7,532 | 20 | 142.750 / 7,125.000 / 962.417 | 49.138 / 686.252 / 2,255.723 | 1.041 / 212.658 / 8.573 |
| IMDb | 25,000 | 2 | 45.417 / 697.208 / 39.292 | 45.919 / 256.596 / 1,255.549 | 0.706 / 43.449 / 3.355 |
| MovieLens 100K | 20,000 | 1 | 3.958 / 581.125 / 20.750 | 13.064 / 160.972 / 1,598.457 | 5.507 / 1.529 / 4.175 |
| Bike Sharing | 3,476 | 1 | 51.416 / 241.125 / 30.917 | 14.660 / 22.858 / 1,822.047 | 1.865 / 0.172 / 4.184 |
| Housing | 4,128 | 1 | 34.542 / 226.583 / 16.000 | 10.778 / 22.141 / 1,425.874 | 1.704 / 0.331 / 2.700 |
| Concrete · random | 206 | 1 | 30.625 / 37.167 / 103.458 | 7.033 / 9.858 / 1,094.644 | 0.712 / 0.045 / 2.213 |
| Concrete · grouped | 195 | 1 | 48.125 / 123.583 / 22.917 | 8.201 / 12.364 / 1,333.252 | 1.262 / 0.073 / 2.753 |
| Adult | 16,281 | 2 | 54.834 / 371.375 / 82.125 | 31.396 / 84.547 / 1,672.450 | 2.622 / 1.033 / 3.627 |
| ECG5000 | 4,500 | 5 | 780.583 / 494.875 / 39.542 | 30.720 / 55.907 / 2,867.689 | 0.215 / 1.307 / 7.495 |
| Energy · heating | 192 | 1 | 49.041 / 139.625 / 35.125 | 9.116 / 14.085 / 1,691.576 | 0.268 / 0.043 / 3.348 |
| Energy · cooling | 192 | 1 | 45.042 / 153.667 / 22.792 | 10.085 / 14.565 / 3,445.818 | 0.291 / 0.044 / 5.287 |
| Ames · log price | 292 | 1 | 60.250 / 287.834 / 24.292 | 8.081 / 13.299 / 1,222.714 | 0.314 / 0.200 / 2.336 |
| MolHIV | 4,113 | 2 | 56.292 / 158.416 / 40.541 | 13.161 / 21.685 / 1,173.642 | 2.324 / 1.090 / 2.800 |
| Home Credit | 61,503 | 2 | 897.500 / 528.833 / 41.667 | 234.196 / 449.646 / 2,052.481 | 29.692 / 34.726 / 8.718 |
| Santander | 40,000 | 2 | 233.542 / 688.375 / 52.167 | 181.339 / 446.292 / 2,643.026 | 21.517 / 63.398 / 9.110 |
| Porto Seguro | 119,043 | 2 | 90.709 / 351.167 / 66.750 | 269.633 / 636.122 / 2,173.936 | 28.265 / 34.217 / 12.669 |
| IEEE-CIS | 118,108 | 2 | 468.417 / 408.291 / 60.334 | 212.629 / 512.602 / 1,873.657 | 21.022 / 22.244 / 6.997 |
| Rossmann | 46,830 | 1 | 69.083 / 309.208 / 31.875 | 93.934 / 366.617 / 2,330.560 | 26.240 / 19.594 / 5.911 |
| Olist | 9,695 | 2 | 52.417 / 328.042 / 71.083 | 20.596 / 48.691 / 2,056.576 | 3.217 / 1.397 / 3.864 |
| Yellow Taxi | 707,156 | 1 | 41.667 / 170.791 / 19.292 | 553.272 / 1,220.360 / 1,757.358 | 36.342 / 15.586 / 4.914 |
| RelBench churn | 351,885 | 2 | 43.958 / 86.500 / 46.375 | 278.682 / 281.628 / 1,722.049 | 51.641 / 17.646 / 4.552 |
| CIFAR-10 | 10,000 | 10 | 137.125 / 1,277.875 / 30.958 | 57.800 / 167.460 / 2,054.664 | 7.611 / 48.391 / 8.318 |
| OGBN-Arxiv | 48,603 | 40 | 127.042 / 1,618.709 / 47.542 | 144.307 / 930.991 / 1,150.515 | 10.649 / 110.583 / 5.084 |
| ESC-50 · fold 1 | 400 | 50 | 117.209 / 2,441.459 / 27.542 | 9.492 / 50.921 / 1,118.254 | 0.754 / 17.191 / 2.380 |
| ESC-50 · fold 2 | 400 | 50 | 106.500 / 2,983.084 / 30.833 | 8.468 / 56.172 / 1,224.903 | 0.646 / 17.866 / 2.498 |
| ESC-50 · fold 3 | 400 | 50 | 123.542 / 2,816.916 / 30.417 | 8.073 / 62.144 / 944.535 | 0.637 / 18.766 / 2.267 |
| ESC-50 · fold 4 | 400 | 50 | 81.958 / 1,826.375 / 28.000 | 6.690 / 38.409 / 765.734 | 0.694 / 13.989 / 1.750 |
| ESC-50 · fold 5 | 400 | 50 | 101.291 / 2,360.958 / 21.292 | 7.250 / 53.381 / 786.294 | 0.638 / 15.173 / 1.961 |

## All supervised exports

Sum the [process walls](durations.md) across fits, including repeats of the same test rows. Each pass wrote 25,029,443 Float64 values across 227 files. Each regression emits one value per row, each classifier one per class. Ramps and follow-ups are separate from the comparisons above.

| Pass | Track | Engine | Files | Rows | Values | Export s |
|---|---|---|---:|---:|---:|---:|
| 001 | main | TabRivet | 72 | 2,358,951 | 8,366,424 | 3.1098 |
| 001 | main | XGBoost | 72 | 2,358,951 | 8,366,424 | 10.6137 |
| 001 | main | sklearn | 34 | 1,796,199 | 5,654,524 | 39.6634 |
| 001 | main | TabRivet + ramps | 18 | 399,753 | 2,518,536 | 1.2256 |
| 001 | followup | TabRivet | 15 | 37,515 | 91,515 | 0.1283 |
| 001 | followup | XGBoost | 12 | 24,015 | 24,015 | 0.1799 |
| 001 | followup | sklearn | 4 | 8,005 | 8,005 | 3.9414 |
| 002 | main | TabRivet | 72 | 2,358,951 | 8,366,424 | 3.1757 |
| 002 | main | XGBoost | 72 | 2,358,951 | 8,366,424 | 12.5698 |
| 002 | main | sklearn | 34 | 1,796,199 | 5,654,524 | 43.3469 |
| 002 | main | TabRivet + ramps | 18 | 399,753 | 2,518,536 | 1.3811 |
| 002 | followup | TabRivet | 15 | 37,515 | 91,515 | 0.1202 |
| 002 | followup | XGBoost | 12 | 24,015 | 24,015 | 0.1675 |
| 002 | followup | sklearn | 4 | 8,005 | 8,005 | 3.9173 |
| 003 | main | TabRivet | 72 | 2,358,951 | 8,366,424 | 3.7448 |
| 003 | main | XGBoost | 72 | 2,358,951 | 8,366,424 | 11.9005 |
| 003 | main | sklearn | 34 | 1,796,199 | 5,654,524 | 55.1978 |
| 003 | main | TabRivet + ramps | 18 | 399,753 | 2,518,536 | 0.8968 |
| 003 | followup | TabRivet | 15 | 37,515 | 91,515 | 0.2248 |
| 003 | followup | XGBoost | 12 | 24,015 | 24,015 | 0.3030 |
| 003 | followup | sklearn | 4 | 8,005 | 8,005 | 9.1181 |
| 004 | main | TabRivet | 72 | 2,358,951 | 8,366,424 | 3.7390 |
| 004 | main | XGBoost | 72 | 2,358,951 | 8,366,424 | 12.8231 |
| 004 | main | sklearn | 34 | 1,796,199 | 5,654,524 | 53.7267 |
| 004 | main | TabRivet + ramps | 18 | 399,753 | 2,518,536 | 0.7503 |
| 004 | followup | TabRivet | 15 | 37,515 | 91,515 | 0.1338 |
| 004 | followup | XGBoost | 12 | 24,015 | 24,015 | 0.1390 |
| 004 | followup | sklearn | 4 | 8,005 | 8,005 | 3.0635 |

[Comparison rules](export.md) · [Rebuild and verify](README.md#generate-and-verify-a-report) · [Time per row on warm requests](batch-cost-scores.md)
