# Sparse text · training budget and input memory

**The larger budget met the quality rule on 0/2 corpora.** The direct reader met both memory targets.

## Does training past epoch 16 help?

Means across seeds 42, 7 and 123. The 64-epoch cap allows validation to pick an earlier checkpoint. A gain needs a higher mean and at least two seed wins on both the full test and the subset. The final columns use the original XGBoost 3.4.1 mean and one sklearn logistic regression. These are known tests and different training budgets.

| Test | Rows | Primary | 16 epochs | Up to 64 | Wins | XGBoost | sklearn |
|---|---:|---|---:|---:|---:|---:|---:|
| IMDb · all | 25,000 | Accuracy ↑ | 0.885880 | 0.883907 | 0/3 | 0.813840 | 0.888600 |
| IMDb · unseen reviews | 24,877 | Accuracy ↑ | 0.885503 | 0.883493 | 0/3 | 0.814099 | 0.888652 |
| 20 Newsgroups · all | 7,532 | Macro-F1 ↑ | 0.677683 | 0.673028 | 0/3 | 0.556552 | 0.660923 |
| 20 Newsgroups · nonblank posts | 7,317 | Macro-F1 ↑ | 0.694878 | 0.690152 | 0/3 | 0.568850 | 0.677103 |

16 → 64 epoch budgets, with both fits using the direct reader. Changes count corrected / newly incorrect classifications. News macro-F1 weights all 20 classes equally.

| Test | Seed | Selected epochs | Accuracy ↑ | Macro-F1 ↑ | Log loss ↓ | Corrections / errors |
|---|---:|---:|---:|---:|---:|---:|
| IMDb · full | 42 | 16 → 21 | 0.886400 → 0.884800 | 0.886394 → 0.884784 | 0.274232 → 0.276925 | 55 / 95 |
| IMDb · full | 7 | 16 → 24 | 0.885680 → 0.883280 | 0.885676 → 0.883263 | 0.273941 → 0.278253 | 82 / 142 |
| IMDb · full | 123 | 16 → 22 | 0.885560 → 0.883640 | 0.885543 → 0.883628 | 0.274451 → 0.276748 | 59 / 107 |
| IMDb · subset | 42 | 16 → 21 | 0.886039 → 0.884391 | 0.886036 → 0.884381 | 0.274867 → 0.277637 | 54 / 95 |
| IMDb · subset | 7 | 16 → 24 | 0.885276 → 0.882864 | 0.885274 → 0.882853 | 0.274582 → 0.279002 | 82 / 142 |
| IMDb · subset | 123 | 16 → 22 | 0.885195 → 0.883225 | 0.885185 → 0.883219 | 0.275104 → 0.277466 | 58 / 107 |
| 20 Newsgroups · full | 42 | 16 → 64 | 0.689857 → 0.684148 | 0.677502 → 0.672885 | 1.233779 → 1.142274 | 92 / 135 |
| 20 Newsgroups · full | 7 | 16 → 64 | 0.689857 → 0.684280 | 0.677512 → 0.672861 | 1.233507 → 1.142197 | 97 / 139 |
| 20 Newsgroups · full | 123 | 16 → 64 | 0.690388 → 0.684811 | 0.678034 → 0.673338 | 1.233919 → 1.142568 | 96 / 138 |
| 20 Newsgroups · subset | 42 | 16 → 64 | 0.708214 → 0.702337 | 0.694730 → 0.690020 | 1.181380 → 1.087537 | 92 / 135 |
| 20 Newsgroups · subset | 7 | 16 → 64 | 0.708214 → 0.702474 | 0.694683 → 0.689985 | 1.181172 → 1.087484 | 97 / 139 |
| 20 Newsgroups · subset | 123 | 16 → 64 | 0.708760 → 0.703020 | 0.695220 → 0.690452 | 1.181661 → 1.087873 | 96 / 138 |

## Can the reader avoid a second copy?

Staged → direct at 16 epochs. Savings and added seconds are medians of paired differences. Percentages divide these differences by the staged median. Positive time means slower.

| Corpus | Lower peak | Saved MiB | Added fit s | Rule met? |
|---|---:|---:|---:|---|
| IMDb | 6/6 | 51.81 (61.7%) | -0.041 (-7.5%) | Yes |
| 20 Newsgroups | 6/6 | 9.46 (30.3%) | +0.136 (+9.7%) | Yes |

Six fresh processes per row, two per seed in reverse orders. Medians (ranges). Fit wall includes startup, input, training and saving. CPU includes user and system time. Memory is worker peak RSS. Serving uses the same 64 encoded test documents in all arms.

| Corpus · reader · epochs | Fit s | CPU s | Fit MiB | Model bytes | One p95 µs | 64 p95 µs | Serve MiB |
|---|---|---|---|---:|---|---|---|
| IMDb · staged · 16 | 0.541 (0.409–0.760) | 0.498 (0.370–0.700) | 84.039 (83.484–86.109) | 743,096 | 0.667 (0.500–1.584) | 39.916 (23.916–47.291) | 6.773 (6.219–6.938) |
| IMDb · direct · 16 | 0.602 (0.424–0.669) | 0.533 (0.408–0.624) | 32.312 (32.094–33.125) | 743,096 | 0.645 (0.542–0.792) | 38.979 (34.125–48.792) | 6.500 (6.344–6.656) |
| IMDb · direct · 64 | 2.045 (1.882–2.651) | 1.944 (1.755–2.540) | 33.078 (32.406–33.219) | 743,096 | 0.667 (0.542–1.291) | 43.895 (34.667–55.584) | 6.766 (6.328–7.141) |
| 20 Newsgroups · staged · 16 | 1.403 (0.909–1.660) | 1.306 (0.867–1.500) | 31.250 (30.156–32.094) | 3,228,680 | 2.104 (1.542–2.583) | 97.834 (39.250–132.000) | 8.867 (8.672–9.328) |
| 20 Newsgroups · direct · 16 | 1.175 (1.044–1.779) | 1.100 (0.987–1.587) | 21.711 (21.547–21.953) | 3,228,680 | 1.917 (1.750–2.708) | 86.292 (48.917–140.333) | 8.758 (8.531–9.188) |
| 20 Newsgroups · direct · 64 | 4.652 (3.384–9.183) | 4.404 (3.324–6.608) | 21.727 (21.453–21.953) | 3,228,680 | 1.667 (1.583–1.958) | 63.104 (44.209–79.625) | 8.711 (8.547–8.969) |

Both 16-epoch paths reproduced all six archived models and prediction files. The 36 fits scored 585,576 rows including repetitions. All 23,040 warm calls count, including 0 unresolved zero intervals.

[Decision rules](protocol.md) · [Measurements](results.json) · [Replay](README.md)
