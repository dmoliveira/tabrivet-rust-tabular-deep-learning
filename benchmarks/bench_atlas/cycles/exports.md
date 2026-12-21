# Scoring an entire test file

In [pass 006](006.md), TabRivet exported the test predictions faster than XGBoost on **34 of 34** main splits and faster than sklearn on **34**. Counting training too, TabRivet finished sooner and had a better mean test score on **7** splits against XGBoost and **14** against sklearn.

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
| [005](005.md) | XGBoost | 34 | 33 | 17 | 7 | 6 | 1 | 0 |
| [005](005.md) | sklearn | 5 | 34 | 19 | 12 | — | 0 | 29 |
| [006](006.md) | XGBoost | 34 | 34 | 16 | 7 | 6 | 0 | 0 |
| [006](006.md) | sklearn | 4 | 34 | 20 | 14 | — | 0 | 30 |

* **Versus XGBoost, across all passes.** No reversal held in every pass.
* **Versus sklearn, across all passes.** Export only (16): Fashion-MNIST, HAR, Concrete · grouped, ECG5000, Energy · heating, Home Credit, Porto Seguro, IEEE-CIS, Rossmann, Yellow Taxi, CIFAR-10, OGBN-Arxiv, ESC-50 · fold 1, ESC-50 · fold 2, ESC-50 · fold 3, ESC-50 · fold 4.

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
| 005 | RelBench churn | 22.958 / 37.208 | 145.822 / 139.774 | 53.475 / 11.172 |

## Pass 006 · all main splits

Times in **TabRivet / XGBoost / sklearn** order. Add fit and export within each model before taking the median. This sum excludes shared preparation, encoding, scoring metrics, compatibility checks and the separate serving process. [Test scores, fit time and RAM](006.md#scores-latency-and-ram).

| Split | Test rows | Values per row | Batch p95 µs | Test export ms | Fit + export s |
|---|---:|---:|---:|---:|---:|
| Cancer | 114 | 2 | 25.667 / 58.916 / 14.791 | 5.798 / 8.310 / 743.970 | 0.584 / 0.046 / 1.593 |
| Bank | 9,043 | 2 | 36.583 / 149.584 / 22.959 | 14.209 / 26.805 / 1,088.404 | 1.526 / 0.482 / 2.297 |
| Card fraud | 56,962 | 2 | 41.458 / 148.791 / 69.291 | 51.107 / 108.837 / 1,231.277 | 6.943 / 2.807 / 2.550 |
| Forest Cover | 116,203 | 7 | 71.416 / 574.875 / 17.958 | 119.877 / 815.146 / 1,022.700 | 17.928 / 32.755 / 3.632 |
| Fashion-MNIST | 10,000 | 10 | 312.834 / 2,139.916 / 97.125 | 90.352 / 281.966 / 1,120.468 | 14.391 / 251.250 / 19.234 |
| HAR | 2,947 | 6 | 173.708 / 741.042 / 41.209 | 23.230 / 52.537 / 947.145 | 4.270 / 17.762 / 3.298 |
| 20 Newsgroups | 7,532 | 20 | 42.750 / 3,230.625 / 527.500 | 24.321 / 343.340 / 1,142.540 | 0.740 / 202.867 / 5.851 |
| IMDb | 25,000 | 2 | 26.250 / 308.875 / 30.417 | 29.716 / 135.817 / 771.917 | 0.347 / 26.862 / 1.933 |
| MovieLens 100K | 20,000 | 1 | 1.875 / 207.292 / 24.208 | 7.577 / 63.096 / 817.354 | 2.497 / 0.692 / 1.597 |
| Bike Sharing | 3,476 | 1 | 35.042 / 136.875 / 17.709 | 9.340 / 17.069 / 1,125.444 | 1.222 / 0.115 / 2.296 |
| Housing | 4,128 | 1 | 30.292 / 170.250 / 18.042 | 9.670 / 19.465 / 1,315.742 | 1.206 / 0.277 / 2.518 |
| Concrete · random | 206 | 1 | 21.083 / 27.792 / 15.166 | 5.281 / 7.609 / 704.368 | 0.705 / 0.030 / 1.494 |
| Concrete · grouped | 195 | 1 | 21.833 / 57.958 / 15.875 | 5.269 / 8.101 / 734.526 | 1.284 / 0.043 / 1.471 |
| Adult | 16,281 | 2 | 24.834 / 121.291 / 17.208 | 14.765 / 35.080 / 734.518 | 1.606 / 0.606 / 1.550 |
| ECG5000 | 4,500 | 5 | 52.625 / 154.666 / 27.917 | 11.489 / 19.819 / 770.175 | 0.169 / 0.406 / 1.570 |
| Energy · heating | 192 | 1 | 42.750 / 121.833 / 18.459 | 8.360 / 11.706 / 1,300.995 | 0.218 / 0.028 / 2.422 |
| Energy · cooling | 192 | 1 | 20.792 / 49.750 / 16.375 | 5.548 / 8.495 / 857.805 | 0.243 / 0.024 / 1.695 |
| Ames · log price | 292 | 1 | 41.292 / 183.250 / 23.208 | 6.523 / 10.242 / 1,114.830 | 0.353 / 0.259 / 2.031 |
| MolHIV | 4,113 | 2 | 34.875 / 131.125 / 22.375 | 12.062 / 17.330 / 883.348 | 1.789 / 0.607 / 1.889 |
| Home Credit | 61,503 | 2 | 63.792 / 332.083 / 27.959 | 133.260 / 286.791 / 1,113.207 | 11.547 / 15.188 / 3.634 |
| Santander | 40,000 | 2 | 61.250 / 226.334 / 27.000 | 74.771 / 159.683 / 782.594 | 9.141 / 18.327 / 1.967 |
| Porto Seguro | 119,043 | 2 | 70.833 / 213.250 / 17.250 | 218.813 / 404.120 / 1,212.872 | 10.634 / 15.173 / 6.434 |
| IEEE-CIS | 118,108 | 2 | 60.666 / 365.708 / 47.208 | 140.859 / 433.335 / 1,464.790 | 10.810 / 10.631 / 3.901 |
| Rossmann | 46,830 | 1 | 60.083 / 185.042 / 19.500 | 60.632 / 111.629 / 1,517.631 | 14.169 / 9.980 / 3.984 |
| Olist | 9,695 | 2 | 42.417 / 166.334 / 33.667 | 15.647 / 33.922 / 1,478.730 | 2.164 / 1.155 / 2.966 |
| Yellow Taxi | 707,156 | 1 | 59.667 / 90.375 / 11.583 | 570.721 / 911.478 / 1,066.526 | 18.143 / 13.213 / 4.066 |
| RelBench churn | 351,885 | 2 | 27.917 / 41.583 / 14.333 | 157.799 / 165.026 / 899.963 | 46.655 / 13.137 / 2.504 |
| CIFAR-10 | 10,000 | 10 | 94.291 / 772.125 / 30.416 | 32.215 / 95.293 / 1,295.662 | 4.842 / 24.892 / 4.130 |
| OGBN-Arxiv | 48,603 | 40 | 102.334 / 1,004.292 / 25.458 | 127.990 / 653.535 / 812.311 | 6.880 / 63.464 / 3.739 |
| ESC-50 · fold 1 | 400 | 50 | 88.125 / 1,550.666 / 31.750 | 6.225 / 34.976 / 764.479 | 0.487 / 12.001 / 1.816 |
| ESC-50 · fold 2 | 400 | 50 | 91.042 / 1,720.042 / 23.792 | 5.708 / 39.509 / 684.809 | 0.539 / 12.126 / 1.642 |
| ESC-50 · fold 3 | 400 | 50 | 84.750 / 2,164.708 / 20.750 | 6.213 / 48.875 / 685.423 | 0.560 / 13.640 / 1.626 |
| ESC-50 · fold 4 | 400 | 50 | 82.459 / 1,703.334 / 21.541 | 5.724 / 36.727 / 696.294 | 0.561 / 12.009 / 1.617 |
| ESC-50 · fold 5 | 400 | 50 | 80.916 / 2,053.125 / 21.541 | 5.845 / 46.385 / 687.338 | 0.638 / 13.308 / 1.602 |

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
| 005 | main | TabRivet | 72 | 2,358,951 | 8,366,424 | 3.6093 |
| 005 | main | XGBoost | 72 | 2,358,951 | 8,366,424 | 11.5336 |
| 005 | main | sklearn | 34 | 1,796,199 | 5,654,524 | 54.2060 |
| 005 | main | TabRivet + ramps | 18 | 399,753 | 2,518,536 | 1.1053 |
| 005 | followup | TabRivet | 15 | 37,515 | 91,515 | 0.2311 |
| 005 | followup | XGBoost | 12 | 24,015 | 24,015 | 0.2946 |
| 005 | followup | sklearn | 4 | 8,005 | 8,005 | 7.2574 |
| 006 | main | TabRivet | 72 | 2,358,951 | 8,366,424 | 2.9901 |
| 006 | main | XGBoost | 72 | 2,358,951 | 8,366,424 | 9.4167 |
| 006 | main | sklearn | 34 | 1,796,199 | 5,654,524 | 33.5902 |
| 006 | main | TabRivet + ramps | 18 | 399,753 | 2,518,536 | 0.7674 |
| 006 | followup | TabRivet | 15 | 37,515 | 91,515 | 0.1027 |
| 006 | followup | XGBoost | 12 | 24,015 | 24,015 | 0.1253 |
| 006 | followup | sklearn | 4 | 8,005 | 8,005 | 2.7433 |

[Comparison rules](export.md) · [Rebuild and verify](README.md#generate-and-verify-a-report) · [Time per row on warm requests](batch-cost-scores.md)
