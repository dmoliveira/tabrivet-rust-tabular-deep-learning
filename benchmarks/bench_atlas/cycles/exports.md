# Scoring an entire test file

In [pass 005](005.md), TabRivet exported the test predictions faster than XGBoost on **33 of 34** main splits and faster than sklearn on **34**. Counting training too, TabRivet finished sooner and had a better mean test score on **7** splits against XGBoost and **12** against sklearn.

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

## Pass 005 · all main splits

Times in **TabRivet / XGBoost / sklearn** order. Add fit and export within each model before taking the median. This sum excludes shared preparation, encoding, scoring metrics, compatibility checks and the separate serving process. [Test scores, fit time and RAM](005.md#scores-latency-and-ram).

| Split | Test rows | Values per row | Batch p95 µs | Test export ms | Fit + export s |
|---|---:|---:|---:|---:|---:|
| Cancer | 114 | 2 | 52.917 / 153.542 / 89.500 | 8.594 / 14.056 / 1,493.795 | 0.577 / 0.080 / 2.970 |
| Bank | 9,043 | 2 | 30.959 / 106.208 / 20.667 | 12.410 / 20.266 / 907.819 | 1.451 / 0.464 / 1.976 |
| Card fraud | 56,962 | 2 | 38.375 / 104.625 / 16.375 | 48.994 / 96.007 / 949.182 | 6.132 / 2.736 / 2.244 |
| Forest Cover | 116,203 | 7 | 54.292 / 634.292 / 26.041 | 133.993 / 946.512 / 1,186.351 | 21.846 / 34.196 / 3.452 |
| Fashion-MNIST | 10,000 | 10 | 325.625 / 1,630.292 / 40.708 | 82.585 / 276.121 / 806.968 | 24.799 / 244.423 / 15.822 |
| HAR | 2,947 | 6 | 229.500 / 1,162.792 / 109.334 | 30.154 / 75.404 / 1,799.705 | 3.655 / 22.277 / 4.632 |
| 20 Newsgroups | 7,532 | 20 | 36.708 / 2,647.542 / 415.833 | 25.097 / 294.528 / 983.233 | 0.591 / 168.048 / 4.730 |
| IMDb | 25,000 | 2 | 56.750 / 676.875 / 47.125 | 61.116 / 265.252 / 2,342.198 | 0.843 / 43.484 / 4.380 |
| MovieLens 100K | 20,000 | 1 | 4.083 / 466.584 / 23.417 | 14.745 / 126.783 / 1,590.352 | 5.288 / 1.536 / 3.864 |
| Bike Sharing | 3,476 | 1 | 26.917 / 101.209 / 14.541 | 6.959 / 12.725 / 941.060 | 1.133 / 0.087 / 1.913 |
| Housing | 4,128 | 1 | 60.875 / 318.916 / 112.125 | 15.669 / 35.501 / 2,065.470 | 2.026 / 0.397 / 4.096 |
| Concrete · random | 206 | 1 | 44.250 / 72.417 / 26.625 | 8.488 / 12.265 / 3,252.646 | 0.680 / 0.049 / 4.522 |
| Concrete · grouped | 195 | 1 | 99.125 / 499.583 / 35.667 | 18.340 / 22.166 / 5,325.204 | 1.901 / 0.143 / 7.606 |
| Adult | 16,281 | 2 | 91.000 / 359.709 / 46.416 | 45.787 / 79.049 / 1,850.923 | 4.793 / 1.871 / 4.229 |
| ECG5000 | 4,500 | 5 | 120.334 / 424.583 / 42.625 | 20.851 / 42.994 / 2,130.461 | 0.221 / 1.178 / 5.322 |
| Energy · heating | 192 | 1 | 45.959 / 143.958 / 26.500 | 10.579 / 18.578 / 1,706.988 | 0.274 / 0.071 / 4.041 |
| Energy · cooling | 192 | 1 | 136.583 / 830.333 / 26.542 | 37.784 / 101.116 / 3,569.527 | 0.356 / 0.145 / 6.596 |
| Ames · log price | 292 | 1 | 106.542 / 606.708 / 92.958 | 13.124 / 18.233 / 1,941.630 | 0.406 / 0.411 / 4.271 |
| MolHIV | 4,113 | 2 | 47.208 / 149.250 / 21.875 | 12.817 / 19.970 / 1,254.860 | 3.563 / 1.428 / 2.874 |
| Home Credit | 61,503 | 2 | 164.750 / 421.417 / 33.417 | 152.393 / 346.557 / 1,597.378 | 12.661 / 19.987 / 4.589 |
| Santander | 40,000 | 2 | 67.708 / 300.625 / 22.458 | 86.592 / 199.056 / 1,043.156 | 12.502 / 30.942 / 2.431 |
| Porto Seguro | 119,043 | 2 | 73.000 / 202.041 / 26.083 | 245.307 / 414.317 / 1,117.304 | 13.006 / 16.872 / 8.222 |
| IEEE-CIS | 118,108 | 2 | 66.958 / 232.500 / 25.584 | 139.439 / 369.178 / 1,222.240 | 14.941 / 12.246 / 3.762 |
| Rossmann | 46,830 | 1 | 43.708 / 171.250 / 23.000 | 50.408 / 99.738 / 1,584.766 | 12.039 / 8.743 / 3.933 |
| Olist | 9,695 | 2 | 29.500 / 119.292 / 21.375 | 12.278 / 24.830 / 972.843 | 1.955 / 0.971 / 2.027 |
| Yellow Taxi | 707,156 | 1 | 58.584 / 205.250 / 29.375 | 674.308 / 1,216.649 / 1,964.924 | 25.059 / 17.460 / 8.149 |
| RelBench churn | 351,885 | 2 | 22.958 / 37.208 / 13.958 | 145.822 / 139.774 / 723.280 | 53.475 / 11.172 / 2.115 |
| CIFAR-10 | 10,000 | 10 | 108.875 / 783.416 / 54.125 | 33.335 / 110.906 / 1,224.112 | 4.633 / 25.120 / 4.110 |
| OGBN-Arxiv | 48,603 | 40 | 201.208 / 2,358.500 / 66.542 | 184.446 / 1,131.270 / 1,599.033 | 8.578 / 98.021 / 7.768 |
| ESC-50 · fold 1 | 400 | 50 | 89.334 / 1,592.625 / 23.792 | 6.650 / 35.065 / 729.579 | 0.551 / 12.478 / 1.707 |
| ESC-50 · fold 2 | 400 | 50 | 92.667 / 1,800.416 / 32.667 | 6.033 / 38.515 / 945.640 | 0.546 / 16.368 / 1.902 |
| ESC-50 · fold 3 | 400 | 50 | 88.542 / 2,634.500 / 29.791 | 7.119 / 51.113 / 843.813 | 0.703 / 18.256 / 1.866 |
| ESC-50 · fold 4 | 400 | 50 | 84.542 / 1,855.667 / 24.959 | 6.417 / 37.464 / 766.799 | 0.584 / 15.809 / 1.773 |
| ESC-50 · fold 5 | 400 | 50 | 197.083 / 5,584.167 / 230.583 | 19.385 / 108.185 / 1,772.750 | 0.631 / 24.751 / 5.003 |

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

[Comparison rules](export.md) · [Rebuild and verify](README.md#generate-and-verify-a-report) · [Time per row on warm requests](batch-cost-scores.md)
