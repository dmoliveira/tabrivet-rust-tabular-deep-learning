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
| [006](006.md#run-log) | 2,760.10 | 30.16 | 880.60 | 3,670.85 | 0.00 | 2.35 | 0.02 | 3,673.23 |

## Inside the successful supervised jobs

These columns break down main plus follow-up, including all 227 fits. TabRivet includes ramps. Export and serving are entire worker processes, including startup. Other is the unassigned balance, which includes encoding, compatibility checks and orchestration. Preparation covers the split and its files. All columns use unrounded inputs.

| Pass | Total | Prep | TabRivet fit | XGBoost fit | sklearn fit | Export | Serving | Other |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 001 | 2,757.06 | 139.94 | 405.11 | 1,811.45 | 79.08 | 58.86 | 61.48 | 201.13 |
| 002 | 2,673.87 | 125.38 | 400.67 | 1,728.17 | 84.91 | 64.68 | 64.51 | 205.55 |
| 003 | 3,077.73 | 189.91 | 527.12 | 1,845.13 | 109.44 | 81.39 | 77.01 | 247.74 |
| 004 | 3,548.21 | 223.79 | 554.47 | 2,269.32 | 109.06 | 74.38 | 77.51 | 239.69 |
| 005 | 3,072.84 | 154.08 | 542.79 | 1,877.28 | 102.10 | 78.24 | 78.66 | 239.70 |
| 006 | 2,790.26 | 130.62 | 411.26 | 1,911.08 | 75.70 | 49.74 | 47.93 | 163.93 |

## Pass 006 minus pass 005

The 58 successful jobs changed by **-523.36 s** in total. 11 jobs took longer (+192.47 s) and 47 took less time (-715.82 s). The largest absolute changes come first. These are separate runs on a shared host, not paired estimates of a release effect.

| Supervised job · Δ seconds | Total | Prep | TabRivet fit | XGBoost fit | sklearn fit | Export | Serving | Other |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 Newsgroups | +106.61 | -0.05 | +0.09 | +104.19 | +0.96 | +0.34 | +0.45 | +0.64 |
| Fashion-MNIST | +66.66 | -3.35 | -27.02 | +94.73 | +3.10 | +0.43 | +0.49 | -1.73 |
| IMDb | -63.62 | -1.68 | -1.49 | -53.66 | -0.88 | -2.07 | -1.08 | -2.76 |
| Forest Cover | -52.21 | +0.44 | -45.35 | -5.27 | +0.34 | -0.42 | -0.35 | -1.59 |
| OGBN-Arxiv | -44.13 | -0.07 | -1.64 | -34.08 | -3.24 | -1.32 | -1.15 | -2.62 |
| Follow-up · five splits | -40.51 | -0.70 | -5.72 | -4.25 | -4.66 | -4.81 | -8.27 | -12.09 |
| Concrete · grouped | -25.76 | -0.09 | -4.37 | -0.29 | -1.54 | -4.89 | -3.38 | -11.19 |
| Adult | -25.34 | -0.34 | -10.08 | -3.67 | -1.56 | -1.33 | -1.73 | -6.63 |
| Yellow Taxi | -21.50 | -0.82 | -6.81 | -3.94 | -3.18 | -1.31 | -1.26 | -4.18 |
| ESC-50 · fold 5 | -21.00 | -0.30 | +0.02 | -11.38 | -2.32 | -1.16 | -2.56 | -3.30 |
| Santander | -19.17 | -1.37 | -3.35 | -12.58 | -0.20 | -0.31 | +0.03 | -1.39 |
| MovieLens 100K | -17.60 | -0.07 | -7.75 | -2.17 | -1.49 | -1.02 | -1.17 | -3.92 |
| ECG5000 | -14.71 | -0.54 | -0.25 | -2.37 | -2.39 | -1.47 | -1.33 | -6.36 |
| RelBench churn | -14.57 | -9.93 | -6.83 | +1.94 | +0.21 | +0.21 | +0.15 | -0.32 |
| Energy · cooling | -13.22 | -0.03 | -0.37 | -0.08 | -2.19 | -3.14 | -3.22 | -4.19 |
| Concrete · random | -13.21 | -0.00 | +0.02 | -0.04 | -0.48 | -2.59 | -1.81 | -8.31 |
| HAR | -10.62 | +0.55 | +1.77 | -9.99 | -0.48 | -0.94 | -0.95 | -0.59 |
| Porto Seguro | -10.58 | -3.46 | -2.35 | -1.69 | -1.88 | +0.06 | -0.11 | -1.15 |
| Housing | -10.34 | -0.10 | -6.29 | -0.30 | -0.83 | -0.85 | -0.59 | -1.38 |
| IEEE-CIS | -8.99 | -4.22 | -4.13 | -1.68 | -0.10 | +0.31 | +0.22 | +0.61 |
| MolHIV | -7.40 | -0.17 | -4.38 | -2.25 | -0.61 | -0.38 | -0.08 | +0.48 |
| Ames · log price | -6.48 | -0.01 | -0.14 | -0.50 | -1.41 | -0.88 | -1.47 | -2.06 |
| ESC-50 · fold 3 | -6.20 | -1.00 | -0.14 | -4.61 | -0.08 | -0.16 | -0.10 | -0.10 |
| ESC-50 · fold 2 | -5.94 | +0.17 | -0.01 | -4.24 | -0.00 | -0.26 | -0.61 | -0.99 |
| ESC-50 · fold 4 | -5.57 | -1.14 | -0.02 | -3.80 | -0.09 | -0.07 | -0.08 | -0.37 |
| Card fraud | +5.31 | +0.81 | +2.89 | +0.02 | +0.02 | +0.33 | +0.29 | +0.95 |
| Rossmann | +5.27 | +0.81 | +2.12 | +1.23 | +0.12 | -0.05 | +0.06 | +0.99 |
| Cancer | -4.85 | -0.01 | -0.08 | -0.22 | -0.63 | -0.78 | -0.89 | -2.26 |
| Energy · heating | -4.56 | -0.02 | -0.12 | -0.09 | -1.21 | -0.43 | -0.67 | -2.01 |
| Home Credit | -4.33 | +3.30 | -1.10 | -4.74 | -0.47 | -0.56 | -0.42 | -0.34 |
| Olist | +2.71 | +0.09 | +0.20 | +0.18 | +0.43 | +0.52 | +0.46 | +0.83 |
| Bank | +1.93 | +0.00 | +0.55 | +0.04 | +0.14 | +0.21 | +0.27 | +0.71 |
| Bike Sharing | +1.93 | +0.01 | +0.44 | +0.07 | +0.20 | +0.21 | +0.24 | +0.76 |
| ESC-50 · fold 1 | -1.26 | -0.78 | -0.06 | -0.48 | +0.07 | +0.03 | +0.01 | -0.07 |
| CIFAR-10 | +0.68 | +0.63 | +0.21 | -0.21 | -0.05 | +0.05 | -0.12 | +0.16 |

Companion jobs use different training and evaluation procedures. The names match the [run log](006.md#run-log). See [phase times](#inside-the-companion-jobs) below.

| Companion job | 005 s | 006 s | Δ seconds |
|---|---:|---:|---:|
| `pilot` | 185.47 | 130.54 | -54.93 |
| `dense` | 307.25 | 258.89 | -48.36 |
| `sift` | 96.71 | 64.73 | -31.98 |
| `otto` | 138.46 | 110.97 | -27.50 |
| `fill` | 61.90 | 43.65 | -18.25 |
| `glove` | 69.92 | 55.00 | -14.92 |
| `session` | 67.29 | 55.54 | -11.75 |
| `higgs` | 60.73 | 51.99 | -8.74 |
| `churn` | 16.72 | 9.98 | -6.74 |
| `mnist` | 10.64 | 4.93 | -5.71 |
| `m5` | 8.79 | 6.39 | -2.40 |
| `digits` | 3.37 | 1.52 | -1.85 |
| `uplift` | 29.59 | 27.81 | -1.78 |
| `rocket` | 10.11 | 8.48 | -1.63 |
| `shuttle` | 2.55 | 1.02 | -1.53 |
| `thyroid` | 2.49 | 1.00 | -1.49 |
| `veterans` | 1.65 | 0.73 | -0.92 |
| `rcv1` | 16.73 | 17.49 | +0.76 |
| `click` | 1.37 | 0.72 | -0.65 |
| `amazon` | 3.91 | 3.30 | -0.61 |
| `topics` | 21.39 | 21.93 | +0.54 |
| `electricity` | 0.82 | 0.40 | -0.42 |
| `beir` | 3.51 | 3.58 | +0.08 |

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
| 006 · `pilot` | 130.5421 | 15.1481 | 34.6972 | 7.5128 | 0.3850 | 72.7991 |

The [one-epoch Rust classifier](../../atlas_higgs/layout-scores.md) and the two controls run in separate processes. Worker peaks include their input matrices. The group column is the highest sample across the whole pilot, including the driver. It can miss short peaks. Pass 001 used a different allocator. Compare layouts using the paired study above.

| Pass | Rust input | Rust ROC-AUC ↑ | Rust prediction ms | Rust MiB | XGBoost MiB | MLP MiB | Group MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| [001](001.md) | CSR | 0.764671 | 192.332 | 2,406.06 | 2,489.44 | 2,462.64 | 3,817.41 |
| [002](002.md) | CSR | 0.764671 | 115.637 | 2,411.52 | 2,545.72 | 1,566.83 | 3,033.12 |
| [003](003.md) | CSR | 0.764671 | 131.268 | 2,411.52 | 2,540.94 | 1,565.75 | 3,878.94 |
| [004](004.md) | CSR | 0.764671 | 222.857 | 2,411.53 | 2,231.56 | 1,456.22 | 3,175.30 |
| [005](005.md) | CSR | 0.764671 | 209.244 | 2,411.05 | 2,545.88 | 1,577.95 | 3,315.12 |
| [006](006.md) | dense | 0.764671 | 117.285 | 1,338.12 | 2,541.73 | 1,570.64 | 3,544.39 |

**Four-epoch dense trainer.** Prepare writes the three CSV partitions. Fit covers the full Rust training process. Encode converts the test split. Export, serving and compatibility checks fall under Other.

| Pass · job | Total | Prepare | Rust fit | Encode | Other |
|---|---:|---:|---:|---:|---:|
| 001 · `dense` | 295.9119 | 152.8023 | 136.2269 | 1.1865 | 5.6962 |
| 002 · `dense` | 371.0282 | 228.6845 | 134.7485 | 1.5570 | 6.0383 |
| 003 · `dense` | 378.8449 | 270.0504 | 101.4447 | 1.1489 | 6.2009 |
| 004 · `dense` | 335.2134 | 156.5884 | 173.1939 | 0.6690 | 4.7620 |
| 005 · `dense` | 307.2461 | 210.4594 | 93.0637 | 0.5381 | 3.1849 |
| 006 · `dense` | 258.8861 | 151.5407 | 102.0392 | 0.9313 | 4.3748 |

**Streaming.** Three sklearn networks use all features, low-level features or derived features. Fit and prediction include clipping and copying the selected columns. Predict sums all three test passes. Verify checks the source; Other includes CSV decoding.

| Pass · job | Total | Verify | Combined fit | Low fit | Derived fit | Predict | Other |
|---|---:|---:|---:|---:|---:|---:|---:|
| 001 · `higgs` | 96.1766 | 2.1499 | 10.9758 | 11.4990 | 9.2304 | 0.1424 | 62.1791 |
| 002 · `higgs` | 95.3416 | 1.6282 | 10.8131 | 11.2658 | 9.1572 | 0.3111 | 62.1661 |
| 003 · `higgs` | 121.0384 | 1.6710 | 13.5171 | 14.6047 | 12.1806 | 0.2258 | 78.8392 |
| 004 · `higgs` | 75.7193 | 1.2342 | 8.6755 | 9.1857 | 7.3533 | 0.1268 | 49.1439 |
| 005 · `higgs` | 60.7316 | 1.2008 | 7.0111 | 7.3457 | 5.7989 | 0.1366 | 39.2384 |
| 006 · `higgs` | 51.9871 | 1.1764 | 6.4926 | 6.8359 | 5.3571 | 0.1055 | 32.0197 |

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
| 006 · `otto` | 110.9678 | 0.9530 | 109.8888 | 0.0167 | — | 0.1094 |
| 006 · `session` | 55.5368 | — | 36.4688 | — | 10.8186 | 8.2494 |
| 006 · `fill` | 43.6480 | — | 33.4447 | — | 2.5175 | 7.6858 |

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
| 006 · `m5` | 6.3921 | 0.0246 | 4.6429 | 0.0069 | 0.0005 | — | — | 1.7172 |
| 006 · `churn` | 9.9795 | 2.8536 | — | 5.5360 | 0.1464 | 0.6452 | — | 0.7983 |
| 006 · `click` | 0.7185 | 0.0401 | — | — | — | — | 0.5744 | 0.1040 |

[Full-pass history](trends.md) · [Clocks and limits](README.md#reading-the-clocks)
