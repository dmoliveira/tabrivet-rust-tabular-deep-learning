# Where did the benchmark time go?

Wall seconds, one job at a time. The 34 main jobs, one follow-up job and 23 companion jobs add up to the successful time. The window also includes failed attempts and gaps between processes. It starts with the first workload attempt and excludes initial setup and final reporting. A missing window means an interrupted attempt lacked a clock.

Gaps use UTC boundaries. Clock Δ is the sum of the UTC job intervals minus their monotonic durations. It includes supervisor overhead and clock differences. For older jobs without finish stamps we estimate the end from elapsed time, except where the run log documents a verified process-write bound. A dash in Clock Δ means no independent end stamps.

| Pass | Main | Follow-up | Companions | Successful | Failed | Gaps | Clock Δ | Window |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [001](001.md#run-log) | 2,715.10 | 41.96 | 1,383.24 | 4,140.30 | 408.85 | 508.62 | — | 5,057.76 |
| [002](002.md#run-log) | 2,633.71 | 40.16 | 1,272.22 | 3,946.09 | 0.00 | 3.03 | — | 3,949.11 |
| [003](003.md#run-log) | 2,997.45 | 80.28 | 1,331.24 | 4,408.97 | 0.00 | 3.69 | — | 4,412.66 |
| [004](004.md#run-log) | 3,513.89 | 34.31 | 1,395.99 | 4,944.19 | 0.00 | 3.41 | -0.06 | 4,947.54 |
| [005](005.md#run-log) | 3,002.18 | 70.66 | 1,121.37 | 4,194.21 | 0.00 | 3.69 | 0.06 | 4,197.96 |

## Inside the successful supervised jobs

These columns break down main plus follow-up, including all 227 fits. TabRivet includes ramps. Export and serving are entire worker processes, including startup. Other is the unassigned balance, which includes encoding, compatibility checks and orchestration. Preparation covers the split and its files. All columns use unrounded inputs.

| Pass | Total | Prep | TabRivet fit | XGBoost fit | sklearn fit | Export | Serving | Other |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 001 | 2,757.06 | 139.94 | 405.11 | 1,811.45 | 79.08 | 58.86 | 61.48 | 201.13 |
| 002 | 2,673.87 | 125.38 | 400.67 | 1,728.17 | 84.91 | 64.68 | 64.51 | 205.55 |
| 003 | 3,077.73 | 189.91 | 527.12 | 1,845.13 | 109.44 | 81.39 | 77.01 | 247.74 |
| 004 | 3,548.21 | 223.79 | 554.47 | 2,269.32 | 109.06 | 74.38 | 77.51 | 239.69 |
| 005 | 3,072.84 | 154.08 | 542.79 | 1,877.28 | 102.10 | 78.24 | 78.66 | 239.70 |

## Pass 005 minus pass 004

The 58 successful jobs changed by **-749.98 s** in total. 25 jobs took longer (+249.71 s) and 33 took less time (-999.69 s). The largest absolute changes come first. These are separate runs on a shared host, not paired estimates of a release effect.

| Supervised job · Δ seconds | Total | Prep | TabRivet fit | XGBoost fit | sklearn fit | Export | Serving | Other |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 Newsgroups | -209.27 | -1.09 | -0.96 | -193.79 | -2.57 | -2.72 | -3.19 | -4.94 |
| Fashion-MNIST | -91.22 | +1.35 | +1.75 | -102.06 | +5.35 | +0.44 | +0.49 | +1.46 |
| Santander | -89.32 | -28.77 | -8.92 | -32.21 | -5.08 | -1.94 | -2.74 | -9.65 |
| Forest Cover | +84.37 | +1.26 | +59.97 | +21.38 | -0.89 | +0.86 | +0.59 | +1.21 |
| Porto Seguro | -58.00 | -14.78 | -15.23 | -17.12 | -3.39 | -1.30 | -0.93 | -5.24 |
| Home Credit | -48.71 | -6.60 | -16.95 | -14.64 | -3.67 | -0.64 | -0.66 | -5.55 |
| Rossmann | -36.98 | -5.35 | -14.16 | -10.58 | -1.23 | -1.06 | -1.27 | -3.33 |
| CIFAR-10 | -36.83 | -2.58 | -2.95 | -23.21 | -3.38 | -0.91 | -0.89 | -2.90 |
| Follow-up · five splits | +36.35 | +0.60 | +4.48 | +3.64 | +4.16 | +4.45 | +7.91 | +11.12 |
| IEEE-CIS | -27.49 | -3.36 | -6.01 | -9.85 | -2.58 | -0.87 | -0.91 | -3.90 |
| Concrete · grouped | +22.06 | +0.09 | +4.08 | +0.22 | +0.86 | +4.26 | +2.48 | +10.06 |
| ESC-50 · fold 5 | +18.03 | +0.04 | -0.02 | +9.52 | +2.06 | +1.05 | +2.42 | +2.95 |
| Card fraud | -15.73 | -2.90 | -9.16 | -0.48 | -0.33 | -0.35 | -0.57 | -1.95 |
| Adult | +15.34 | +0.24 | +7.25 | +2.52 | +0.42 | +0.20 | +0.47 | +4.24 |
| OGBN-Arxiv | -15.06 | -3.82 | -2.11 | -12.76 | +2.23 | +0.69 | +0.67 | +0.04 |
| Concrete · random | +10.29 | +0.00 | -0.22 | +0.01 | +0.15 | +2.18 | +1.29 | +6.88 |
| Bike Sharing | -10.25 | -0.02 | -4.02 | -0.25 | -1.39 | -0.96 | -1.00 | -2.61 |
| Bank | -10.00 | -0.09 | -4.98 | -0.23 | -0.60 | -0.64 | -0.74 | -2.73 |
| ESC-50 · fold 1 | -9.89 | -2.86 | -0.20 | -4.70 | -0.28 | -0.41 | -0.57 | -0.86 |
| HAR | -8.71 | -1.91 | +0.65 | -9.54 | +0.23 | +0.82 | +0.84 | +0.19 |
| IMDb | +8.29 | +0.76 | +0.58 | +6.18 | -0.06 | +1.19 | +0.47 | -0.84 |
| Yellow Taxi | -8.23 | -3.51 | -11.40 | +1.88 | +3.03 | +0.32 | +0.63 | +0.83 |
| Olist | -8.05 | -0.77 | -1.25 | -0.40 | -0.75 | -1.12 | -0.94 | -2.82 |
| Ames · log price | +7.04 | +0.03 | +0.26 | +0.52 | +1.22 | +0.76 | +1.42 | +2.83 |
| Housing | +6.02 | +0.06 | +2.77 | +0.13 | +0.76 | +0.72 | +0.74 | +0.84 |
| RelBench churn | -4.49 | +5.83 | +1.97 | -6.33 | -1.44 | -1.27 | -0.78 | -2.46 |
| Cancer | +4.27 | +0.01 | +0.05 | +0.20 | +0.69 | +0.78 | +0.92 | +1.61 |
| MolHIV | +4.08 | +0.48 | +3.25 | +0.63 | -0.01 | +0.08 | -0.31 | -0.04 |
| ESC-50 · fold 2 | -3.05 | -0.77 | -0.10 | -1.48 | -0.32 | -0.30 | -0.09 | +0.01 |
| ESC-50 · fold 3 | -2.64 | -0.83 | +0.07 | -0.50 | -0.30 | -0.11 | -0.37 | -0.60 |
| Energy · heating | +1.30 | -0.01 | +0.01 | +0.06 | +0.68 | +0.03 | -0.06 | +0.60 |
| ECG5000 | +1.11 | +0.35 | +0.15 | -0.59 | -1.44 | -0.84 | +0.42 | +3.06 |
| ESC-50 · fold 4 | +0.57 | -0.80 | -0.11 | +1.82 | +0.02 | -0.00 | -0.13 | -0.23 |
| Energy · cooling | -0.51 | +0.01 | +0.26 | +0.05 | +1.19 | +0.52 | -4.59 | +2.06 |
| MovieLens 100K | -0.05 | +0.00 | -0.45 | -0.07 | -0.30 | -0.05 | +0.14 | +0.69 |

Companion jobs use different training and evaluation procedures. The names match the [run log](005.md#run-log). See [phase times](#inside-the-companion-jobs) below.

| Companion job | 004 s | 005 s | Δ seconds |
|---|---:|---:|---:|
| `pilot` | 288.70 | 185.47 | -103.22 |
| `session` | 129.64 | 67.29 | -62.35 |
| `glove` | 104.82 | 69.92 | -34.90 |
| `sift` | 129.22 | 96.71 | -32.51 |
| `dense` | 335.21 | 307.25 | -27.97 |
| `higgs` | 75.72 | 60.73 | -14.99 |
| `otto` | 123.71 | 138.46 | +14.75 |
| `topics` | 35.00 | 21.39 | -13.61 |
| `uplift` | 37.02 | 29.59 | -7.43 |
| `churn` | 11.83 | 16.72 | +4.90 |
| `m5` | 12.69 | 8.79 | -3.90 |
| `mnist` | 7.42 | 10.64 | +3.22 |
| `beir` | 5.64 | 3.51 | -2.14 |
| `digits` | 1.57 | 3.37 | +1.80 |
| `rcv1` | 18.30 | 16.73 | -1.56 |
| `thyroid` | 1.06 | 2.49 | +1.44 |
| `shuttle` | 1.16 | 2.55 | +1.39 |
| `fill` | 60.66 | 61.90 | +1.24 |
| `veterans` | 0.81 | 1.65 | +0.84 |
| `rocket` | 10.72 | 10.11 | -0.61 |
| `electricity` | 0.46 | 0.82 | +0.36 |
| `click` | 1.03 | 1.37 | +0.34 |
| `amazon` | 3.60 | 3.91 | +0.30 |

## Inside the companion jobs

Seconds per successful job. **Other** is the whole process time left after subtracting the named phases. It includes startup and checks. A dash means the job has no separate clock for that column. Predict, Generate and Score use the full measured workload. Where only a rate was saved, divide its item count by that rate to recover seconds.

### HIGGS

**Pilot.** Predict sums three workers on the same 500,000 test rows each. Other includes decoding and staging, input matrix construction and score checks.

| Pass · job | Total | Rust fit | XGBoost fit | MLP fit | Predict | Other |
|---|---:|---:|---:|---:|---:|---:|
| 001 · `pilot` | 255.7778 | 24.5004 | 60.4946 | 14.5873 | 0.6341 | 155.5615 |
| 002 · `pilot` | 127.9095 | 15.3319 | 25.2074 | 5.8813 | 0.2997 | 81.1891 |
| 003 · `pilot` | 127.3298 | 17.7985 | 32.0157 | 6.7604 | 0.3732 | 70.3820 |
| 004 · `pilot` | 288.6977 | 26.3210 | 122.0282 | 30.0807 | 0.8590 | 109.4088 |
| 005 · `pilot` | 185.4729 | 28.1864 | 57.3455 | 13.9122 | 0.7432 | 85.2855 |

The [one-epoch Rust classifier](../../atlas_higgs/layout-scores.md) and the two controls run in separate processes. Worker peaks include their input matrices. The group column is the highest sample across the whole pilot, including the driver. It can miss short peaks. Pass 001 used a different allocator. Compare layouts using the paired study above.

| Pass | Rust input | Rust ROC-AUC ↑ | Rust prediction ms | Rust MiB | XGBoost MiB | MLP MiB | Group MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| [001](001.md) | CSR | 0.764671 | 192.332 | 2,406.06 | 2,489.44 | 2,462.64 | 3,817.41 |
| [002](002.md) | CSR | 0.764671 | 115.637 | 2,411.52 | 2,545.72 | 1,566.83 | 3,033.12 |
| [003](003.md) | CSR | 0.764671 | 131.268 | 2,411.52 | 2,540.94 | 1,565.75 | 3,878.94 |
| [004](004.md) | CSR | 0.764671 | 222.857 | 2,411.53 | 2,231.56 | 1,456.22 | 3,175.30 |
| [005](005.md) | CSR | 0.764671 | 209.244 | 2,411.05 | 2,545.88 | 1,577.95 | 3,315.12 |

**Four-epoch dense trainer.** Prepare writes the three CSV partitions. Fit covers the full Rust training process. Encode converts the test split. Export, serving and compatibility checks fall under Other.

| Pass · job | Total | Prepare | Rust fit | Encode | Other |
|---|---:|---:|---:|---:|---:|
| 001 · `dense` | 295.9119 | 152.8023 | 136.2269 | 1.1865 | 5.6962 |
| 002 · `dense` | 371.0282 | 228.6845 | 134.7485 | 1.5570 | 6.0383 |
| 003 · `dense` | 378.8449 | 270.0504 | 101.4447 | 1.1489 | 6.2009 |
| 004 · `dense` | 335.2134 | 156.5884 | 173.1939 | 0.6690 | 4.7620 |
| 005 · `dense` | 307.2461 | 210.4594 | 93.0637 | 0.5381 | 3.1849 |

**Streaming.** Three sklearn networks use all features, low-level features or derived features. Fit and prediction include clipping and copying the selected columns. Predict sums all three test passes. Verify checks the source; Other includes CSV decoding.

| Pass · job | Total | Verify | Combined fit | Low fit | Derived fit | Predict | Other |
|---|---:|---:|---:|---:|---:|---:|---:|
| 001 · `higgs` | 96.1766 | 2.1499 | 10.9758 | 11.4990 | 9.2304 | 0.1424 | 62.1791 |
| 002 · `higgs` | 95.3416 | 1.6282 | 10.8131 | 11.2658 | 9.1572 | 0.3111 | 62.1661 |
| 003 · `higgs` | 121.0384 | 1.6710 | 13.5171 | 14.6047 | 12.1806 | 0.2258 | 78.8392 |
| 004 · `higgs` | 75.7193 | 1.2342 | 8.6755 | 9.1857 | 7.3533 | 0.1268 | 49.1439 |
| 005 · `higgs` | 60.7316 | 1.2008 | 7.0111 | 7.3457 | 5.7989 | 0.1366 | 39.2384 |

### OTTO

Read + fit includes waiting for input, parsing prefixes and building popularity lists. The Python control scores held-out suffixes. The Rust workers time generating three lists per session in blocks of up to 4,096 sessions. Their archive checks and hit counting fall under Other. Compare the same job across passes.

| Pass · job | Total | Verify | Read + fit | Score | Generate | Other |
|---|---:|---:|---:|---:|---:|---:|
| 001 · `otto` | 113.4967 | 1.0889 | 112.2279 | 0.0164 | — | 0.1636 |
| 001 · `session` | 53.9457 | — | 34.8897 | — | 10.8453 | 8.2108 |
| 001 · `fill` | 52.4791 | — | 40.4704 | — | 3.0023 | 9.0064 |
| 002 · `otto` | 172.1653 | 0.9039 | 171.0831 | 0.0273 | — | 0.1511 |
| 002 · `session` | 40.1315 | — | 26.3530 | — | 7.6610 | 6.1176 |
| 002 · `fill` | 31.7413 | — | 24.6729 | — | 1.7488 | 5.3196 |
| 003 · `otto` | 215.1964 | 1.3440 | 213.6005 | 0.0291 | — | 0.2229 |
| 003 · `session` | 42.9579 | — | 28.1003 | — | 8.3345 | 6.5231 |
| 003 · `fill` | 35.3024 | — | 26.2679 | — | 2.2911 | 6.7434 |
| 004 · `otto` | 123.7113 | 1.0198 | 122.5489 | 0.0174 | — | 0.1252 |
| 004 · `session` | 129.6423 | — | 95.9460 | — | 20.7680 | 12.9283 |
| 004 · `fill` | 60.6639 | — | 48.1329 | — | 3.1880 | 9.3429 |
| 005 · `otto` | 138.4644 | 1.1340 | 137.1580 | 0.0183 | — | 0.1540 |
| 005 · `session` | 67.2894 | — | 42.0025 | — | 14.7636 | 10.5233 |
| 005 · `fill` | 61.9001 | — | 47.3752 | — | 4.1536 | 10.3714 |

### M5, user churn and click parsing

M5 loads the panel and computes revenue weights before copying the last week and forecasting 28 days. Other includes scoring 12 levels. Churn builds a time index; fit and prediction include feature extraction. The single click shard checks decoding only.

| Pass · job | Total | Verify | Load + weights | Fit | Predict | Index | Parse | Other |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 001 · `m5` | 42.2350 | 0.0308 | 3.6687 | 0.0002 | 0.0008 | — | — | 38.5344 |
| 001 · `churn` | 14.0056 | 4.2678 | — | 7.6895 | 0.2515 | 0.7087 | — | 1.0880 |
| 001 · `click` | 1.6121 | 0.0664 | — | — | — | — | 1.2582 | 0.2876 |
| 002 · `m5` | 3.9192 | 0.0195 | 2.8611 | 0.0007 | 0.0003 | — | — | 1.0375 |
| 002 · `churn` | 13.4464 | 4.1604 | — | 7.3002 | 0.1688 | 0.7881 | — | 1.0290 |
| 002 · `click` | 1.0447 | 0.0509 | — | — | — | — | 0.8049 | 0.1890 |
| 003 · `m5` | 4.9222 | 0.0229 | 3.6255 | 0.0106 | 0.0004 | — | — | 1.2627 |
| 003 · `churn` | 18.6909 | 5.7919 | — | 9.4573 | 0.2979 | 1.1673 | — | 1.9765 |
| 003 · `click` | 1.9257 | 0.0869 | — | — | — | — | 1.4094 | 0.4295 |
| 004 · `m5` | 12.6930 | 0.0418 | 9.7182 | 0.0015 | 0.0007 | — | — | 2.9308 |
| 004 · `churn` | 11.8279 | 3.6633 | — | 6.2811 | 0.1904 | 0.6588 | — | 1.0343 |
| 004 · `click` | 1.0289 | 0.0553 | — | — | — | — | 0.7476 | 0.2260 |
| 005 · `m5` | 8.7905 | 0.0401 | 6.7023 | 0.0013 | 0.0007 | — | — | 2.0461 |
| 005 · `churn` | 16.7235 | 4.5039 | — | 9.3999 | 0.2464 | 1.1885 | — | 1.3849 |
| 005 · `click` | 1.3708 | 0.0695 | — | — | — | — | 1.0323 | 0.2690 |

[Full-pass history](trends.md) · [Clocks and limits](README.md#reading-the-clocks)
