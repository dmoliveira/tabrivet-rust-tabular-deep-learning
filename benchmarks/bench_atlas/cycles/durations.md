# Where did the benchmark time go?

Wall seconds, one job at a time. The 34 main jobs, one follow-up job and 23 companion jobs add up to the successful time. The window also includes failed attempts and gaps between processes. It starts with the first workload attempt and excludes initial setup and final reporting. A missing window means an interrupted attempt lacked a clock.

Gaps use UTC boundaries. Clock Δ is the sum of the UTC job intervals minus their monotonic durations. It includes supervisor overhead and clock differences. For older jobs without finish stamps we estimate the end from elapsed time, except where the run log documents a verified process-write bound. A dash in Clock Δ means no independent end stamps.

| Pass | Main | Follow-up | Companions | Successful | Failed | Gaps | Clock Δ | Window |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [001](001.md#run-log) | 2,715.10 | 41.96 | 1,383.24 | 4,140.30 | 408.85 | 508.62 | — | 5,057.76 |
| [002](002.md#run-log) | 2,633.71 | 40.16 | 1,272.22 | 3,946.09 | 0.00 | 3.03 | — | 3,949.11 |
| [003](003.md#run-log) | 2,997.45 | 80.28 | 1,331.24 | 4,408.97 | 0.00 | 3.69 | — | 4,412.66 |
| [004](004.md#run-log) | 3,513.89 | 34.31 | 1,395.99 | 4,944.19 | 0.00 | 3.41 | -0.06 | 4,947.54 |

## Inside the successful supervised jobs

These columns break down main plus follow-up, including all 227 fits. TabRivet includes ramps. Export and serving are entire worker processes, including startup. Other is the unassigned balance, which includes encoding, compatibility checks and orchestration. Preparation covers the split and its files. All columns use unrounded inputs.

| Pass | Total | Prep | TabRivet fit | XGBoost fit | sklearn fit | Export | Serving | Other |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 001 | 2,757.06 | 139.94 | 405.11 | 1,811.45 | 79.08 | 58.86 | 61.48 | 201.13 |
| 002 | 2,673.87 | 125.38 | 400.67 | 1,728.17 | 84.91 | 64.68 | 64.51 | 205.55 |
| 003 | 3,077.73 | 189.91 | 527.12 | 1,845.13 | 109.44 | 81.39 | 77.01 | 247.74 |
| 004 | 3,548.21 | 223.79 | 554.47 | 2,269.32 | 109.06 | 74.38 | 77.51 | 239.69 |

## Pass 004 minus pass 003

The 58 successful jobs changed by **+535.22 s** in total. 27 jobs took longer (+1,024.71 s) and 31 took less time (-489.49 s). The largest absolute changes come first. These are separate runs on a shared host, not paired estimates of a release effect.

| Supervised job · Δ seconds | Total | Prep | TabRivet fit | XGBoost fit | sklearn fit | Export | Serving | Other |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fashion-MNIST | +219.25 | +0.44 | +15.68 | +205.02 | -2.08 | -0.53 | -0.52 | +1.24 |
| 20 Newsgroups | +181.29 | +0.59 | +0.27 | +166.25 | +3.50 | +3.21 | +3.81 | +3.65 |
| Forest Cover | -58.48 | -0.23 | -9.56 | -44.78 | +0.48 | -1.39 | -0.65 | -2.36 |
| RelBench churn | +46.21 | +13.07 | +19.55 | +6.56 | +1.44 | +1.19 | +0.77 | +3.63 |
| Follow-up · five splits | -45.97 | -0.52 | -8.86 | -3.65 | -6.83 | -6.31 | -7.34 | -12.47 |
| IMDb | +42.72 | +0.83 | +0.95 | +38.29 | +0.01 | +0.16 | +0.05 | +2.43 |
| CIFAR-10 | +40.77 | +2.59 | +3.45 | +25.34 | +3.74 | +1.31 | +1.30 | +3.03 |
| ESC-50 · fold 5 | -29.64 | -2.06 | -0.17 | -18.19 | -1.48 | -2.80 | -2.08 | -2.85 |
| Rossmann | +27.86 | +4.20 | +10.78 | +8.08 | +1.02 | +1.15 | +1.05 | +1.57 |
| OGBN-Arxiv | +27.73 | +3.42 | +2.66 | +26.66 | -2.61 | -0.73 | -0.82 | -0.85 |
| Porto Seguro | +21.25 | +7.28 | +7.87 | +5.93 | -1.18 | -0.07 | +0.32 | +1.10 |
| ESC-50 · fold 4 | -20.64 | -0.68 | -0.01 | -12.43 | -2.38 | -1.12 | -1.79 | -2.24 |
| Card fraud | +19.95 | +3.30 | +12.71 | +1.15 | +0.33 | +0.07 | +0.28 | +2.10 |
| Santander | -19.67 | +4.19 | -27.99 | -2.69 | +3.35 | +0.07 | +0.19 | +3.21 |
| IEEE-CIS | -19.61 | -0.19 | -18.55 | -2.51 | +1.07 | +0.43 | +0.48 | -0.33 |
| Yellow Taxi | +14.99 | +2.28 | +8.12 | +1.78 | -0.09 | +0.57 | +0.26 | +2.07 |
| Home Credit | +11.69 | -0.55 | +10.24 | +2.92 | +0.32 | -0.67 | -0.19 | -0.39 |
| HAR | +11.64 | +1.79 | -3.38 | +11.79 | +0.36 | +0.28 | +0.22 | +0.58 |
| Bank | +10.99 | +0.07 | +5.81 | +0.35 | +0.48 | +0.48 | +0.79 | +3.01 |
| MolHIV | -9.00 | -1.11 | -3.59 | -0.02 | -0.29 | -0.58 | -0.24 | -3.16 |
| Energy · cooling | +8.79 | -0.01 | +0.01 | -0.00 | +0.15 | +1.73 | +7.01 | -0.11 |
| ESC-50 · fold 1 | -8.39 | -7.16 | -0.77 | -0.70 | +0.04 | +0.28 | +0.56 | -0.65 |
| ESC-50 · fold 2 | +8.01 | +0.70 | +0.10 | +5.20 | +0.18 | +0.43 | +0.60 | +0.80 |
| Housing | -7.33 | -0.03 | -2.01 | -0.61 | -0.83 | -0.58 | -0.86 | -2.41 |
| Bike Sharing | +7.15 | +0.01 | +2.90 | +0.15 | +0.94 | +0.54 | +0.63 | +1.99 |
| Ames · log price | -4.91 | -0.02 | -0.18 | -0.27 | -0.61 | -0.81 | -0.91 | -2.11 |
| Olist | +3.85 | +0.32 | +0.92 | +0.16 | +0.29 | +0.60 | +0.48 | +1.09 |
| ECG5000 | -3.04 | -0.19 | -0.13 | +0.31 | +1.90 | -0.87 | -0.78 | -3.28 |
| Concrete · random | -2.77 | -0.01 | -0.36 | -0.01 | -0.27 | -0.43 | -0.43 | -1.27 |
| Energy · heating | -2.31 | -0.05 | -0.16 | -0.00 | -0.65 | -0.07 | -0.03 | -1.35 |
| Adult | -2.08 | -0.01 | +0.07 | -0.28 | +0.25 | -0.32 | +0.16 | -1.95 |
| Cancer | +1.55 | +0.00 | +0.48 | +0.38 | -0.08 | -0.24 | -0.30 | +1.31 |
| Concrete · grouped | -1.16 | -0.00 | +0.01 | -0.02 | +0.07 | -0.12 | +0.05 | -1.16 |
| MovieLens 100K | -0.58 | +0.03 | +0.43 | +0.46 | +0.48 | -1.34 | -0.31 | -0.32 |
| ESC-50 · fold 3 | +0.36 | +1.58 | +0.05 | +3.58 | -1.40 | -0.54 | -1.26 | -1.64 |

Companion jobs use different training and evaluation procedures. The names match the [run log](004.md#run-log). See [phase times](#inside-the-companion-jobs) below.

| Companion job | 003 s | 004 s | Δ seconds |
|---|---:|---:|---:|
| `pilot` | 127.33 | 288.70 | +161.37 |
| `otto` | 215.20 | 123.71 | -91.49 |
| `session` | 42.96 | 129.64 | +86.68 |
| `higgs` | 121.04 | 75.72 | -45.32 |
| `dense` | 378.84 | 335.21 | -43.63 |
| `glove` | 75.09 | 104.82 | +29.73 |
| `fill` | 35.30 | 60.66 | +25.36 |
| `uplift` | 57.56 | 37.02 | -20.54 |
| `rcv1` | 32.31 | 18.30 | -14.01 |
| `m5` | 4.92 | 12.69 | +7.77 |
| `churn` | 18.69 | 11.83 | -6.86 |
| `rocket` | 17.37 | 10.72 | -6.65 |
| `mnist` | 14.01 | 7.42 | -6.58 |
| `veterans` | 6.10 | 0.81 | -5.29 |
| `topics` | 30.88 | 35.00 | +4.12 |
| `digits` | 5.00 | 1.57 | -3.44 |
| `sift` | 125.91 | 129.22 | +3.31 |
| `shuttle` | 4.47 | 1.16 | -3.31 |
| `electricity` | 2.79 | 0.46 | -2.33 |
| `amazon` | 5.74 | 3.60 | -2.14 |
| `thyroid` | 2.47 | 1.06 | -1.42 |
| `click` | 1.93 | 1.03 | -0.90 |
| `beir` | 5.33 | 5.64 | +0.31 |

## Inside the companion jobs

Seconds per successful job. **Other** is the whole process time left after subtracting the named phases. It includes startup and checks. A dash means the job has no separate clock for that column. Predict, Generate and Score use the full measured workload. Where only a rate was saved, divide its item count by that rate to recover seconds.

### HIGGS

**Pilot.** Predict sums three workers on the same 500,000 test rows each. Other includes decoding and staging, CSR conversion, XGBoost matrix construction and score checks.

| Pass · job | Total | Rust fit | XGBoost fit | MLP fit | Predict | Other |
|---|---:|---:|---:|---:|---:|---:|
| 001 · `pilot` | 255.7778 | 24.5004 | 60.4946 | 14.5873 | 0.6341 | 155.5615 |
| 002 · `pilot` | 127.9095 | 15.3319 | 25.2074 | 5.8813 | 0.2997 | 81.1891 |
| 003 · `pilot` | 127.3298 | 17.7985 | 32.0157 | 6.7604 | 0.3732 | 70.3820 |
| 004 · `pilot` | 288.6977 | 26.3210 | 122.0282 | 30.0807 | 0.8590 | 109.4088 |

**Dense.** Prepare writes the three CSV partitions. Fit covers the full Rust training process. Encode converts the test split. Export, serving and compatibility checks fall under Other.

| Pass · job | Total | Prepare | Rust fit | Encode | Other |
|---|---:|---:|---:|---:|---:|
| 001 · `dense` | 295.9119 | 152.8023 | 136.2269 | 1.1865 | 5.6962 |
| 002 · `dense` | 371.0282 | 228.6845 | 134.7485 | 1.5570 | 6.0383 |
| 003 · `dense` | 378.8449 | 270.0504 | 101.4447 | 1.1489 | 6.2009 |
| 004 · `dense` | 335.2134 | 156.5884 | 173.1939 | 0.6690 | 4.7620 |

**Streaming.** Three sklearn networks use all features, low-level features or derived features. Fit and prediction include clipping and copying the selected columns. Predict sums all three test passes. Verify checks the source; Other includes CSV decoding.

| Pass · job | Total | Verify | Combined fit | Low fit | Derived fit | Predict | Other |
|---|---:|---:|---:|---:|---:|---:|---:|
| 001 · `higgs` | 96.1766 | 2.1499 | 10.9758 | 11.4990 | 9.2304 | 0.1424 | 62.1791 |
| 002 · `higgs` | 95.3416 | 1.6282 | 10.8131 | 11.2658 | 9.1572 | 0.3111 | 62.1661 |
| 003 · `higgs` | 121.0384 | 1.6710 | 13.5171 | 14.6047 | 12.1806 | 0.2258 | 78.8392 |
| 004 · `higgs` | 75.7193 | 1.2342 | 8.6755 | 9.1857 | 7.3533 | 0.1268 | 49.1439 |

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

[Full-pass history](trends.md) · [Clocks and limits](README.md#reading-the-clocks)
