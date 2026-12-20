# Where did the benchmark time go?

Wall seconds, one job at a time. The 34 main jobs, one follow-up job and 23 companion jobs add up to the successful time. The window also includes failed attempts and gaps between processes. It starts with the first workload attempt and excludes initial setup and final reporting. A missing window means an interrupted attempt lacked a clock.

Gaps use UTC boundaries. Clock Δ is the sum of the UTC job intervals minus their monotonic durations. It includes supervisor overhead and clock differences. For older jobs without finish stamps we estimate the end from elapsed time, except where the run log documents a verified process-write bound. A dash in Clock Δ means no independent end stamps.

| Pass | Main | Follow-up | Companions | Successful | Failed | Gaps | Clock Δ | Window |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [001](001.md#run-log) | 2,715.10 | 41.96 | 1,383.24 | 4,140.30 | 408.85 | 508.62 | — | 5,057.76 |
| [002](002.md#run-log) | 2,633.71 | 40.16 | 1,272.22 | 3,946.09 | 0.00 | 3.03 | — | 3,949.11 |
| [003](003.md#run-log) | 2,997.45 | 80.28 | 1,331.24 | 4,408.97 | 0.00 | 3.69 | — | 4,412.66 |

## Inside the successful supervised jobs

These columns break down main plus follow-up, including all 227 fits. TabRivet includes ramps. Export and serving are entire worker processes, including startup. Other is the unassigned balance, which includes encoding, compatibility checks and orchestration. Preparation covers the split and its files. All columns use unrounded inputs.

| Pass | Total | Prep | TabRivet fit | XGBoost fit | sklearn fit | Export | Serving | Other |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 001 | 2,757.06 | 139.94 | 405.11 | 1,811.45 | 79.08 | 58.86 | 61.48 | 201.13 |
| 002 | 2,673.87 | 125.38 | 400.67 | 1,728.17 | 84.91 | 64.68 | 64.51 | 205.55 |
| 003 | 3,077.73 | 189.91 | 527.12 | 1,845.13 | 109.44 | 81.39 | 77.01 | 247.74 |

## Pass 003 minus pass 002

The 58 successful jobs changed by **+462.89 s** in total. 42 jobs took longer (+743.81 s) and 16 took less time (-280.92 s). The largest absolute changes come first. These are separate runs on a shared host, not paired estimates of a release effect.

| Supervised job · Δ seconds | Total | Prep | TabRivet fit | XGBoost fit | sklearn fit | Export | Serving | Other |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Santander | +133.23 | +26.82 | +41.18 | +50.09 | +2.25 | +2.27 | +2.62 | +8.00 |
| IEEE-CIS | +59.23 | +7.71 | +26.08 | +15.35 | +2.47 | +1.15 | +0.95 | +5.53 |
| Fashion-MNIST | +57.00 | +3.28 | +20.07 | +36.36 | -0.48 | -0.69 | -0.61 | -0.92 |
| Porto Seguro | +56.47 | +12.27 | +12.22 | +15.90 | +7.41 | +2.04 | +0.84 | +5.78 |
| HAR | -52.77 | -2.32 | -6.13 | -35.80 | -2.45 | -1.20 | -1.80 | -3.07 |
| Home Credit | +47.01 | +7.26 | +9.65 | +16.00 | +3.85 | +2.16 | +1.41 | +6.68 |
| 20 Newsgroups | -41.34 | -0.42 | +0.56 | -32.39 | -2.46 | -2.77 | -3.18 | -0.68 |
| Follow-up · five splits | +40.12 | +0.35 | +8.76 | +3.34 | +6.47 | +5.44 | +6.05 | +9.70 |
| Card fraud | -31.85 | -5.73 | -15.53 | -4.81 | -0.93 | -0.53 | -0.58 | -3.74 |
| ESC-50 · fold 5 | +29.56 | +2.11 | +0.13 | +18.16 | +1.57 | +2.74 | +2.00 | +2.84 |
| Yellow Taxi | +27.31 | +2.68 | +12.76 | +5.30 | +1.63 | +1.34 | +0.56 | +3.04 |
| OGBN-Arxiv | +23.00 | +0.47 | +1.18 | +12.76 | +3.21 | +1.22 | +1.21 | +2.95 |
| Rossmann | +20.44 | +1.60 | +7.20 | +5.42 | +1.15 | +0.83 | +0.89 | +3.36 |
| ESC-50 · fold 1 | +20.44 | +10.63 | +0.99 | +6.71 | +0.27 | +0.13 | -0.01 | +1.72 |
| Bank | -19.88 | -0.12 | -11.38 | -0.71 | -1.10 | -0.90 | -1.68 | -3.99 |
| Forest Cover | +18.99 | -1.55 | +9.14 | +21.09 | -2.25 | -2.88 | -0.66 | -3.89 |
| ESC-50 · fold 4 | +16.10 | +0.28 | -0.07 | +8.48 | +2.34 | +1.13 | +1.96 | +1.98 |
| IMDb | -14.77 | -2.22 | -0.69 | -11.87 | +0.58 | +0.29 | +0.21 | -1.07 |
| ESC-50 · fold 3 | -14.10 | -1.82 | -0.11 | -12.90 | +0.73 | -0.09 | +0.33 | -0.24 |
| MolHIV | +11.80 | +0.89 | +4.38 | +1.11 | +0.75 | +0.64 | +0.66 | +3.38 |
| Cancer | -10.55 | -0.02 | -1.08 | -0.20 | -2.22 | -1.19 | -1.41 | -4.44 |
| ECG5000 | +8.45 | +0.02 | +0.07 | +1.20 | +1.03 | +2.01 | +0.72 | +3.39 |
| Olist | +7.62 | +0.89 | +0.83 | +0.54 | +0.71 | +0.77 | +0.76 | +3.11 |
| MovieLens 100K | +6.43 | +0.00 | +3.68 | +0.63 | +0.61 | +0.91 | -0.15 | +0.74 |
| Housing | +6.15 | -0.02 | +2.36 | +0.55 | +0.54 | +0.48 | +0.36 | +1.89 |
| ESC-50 · fold 2 | -5.11 | +0.10 | -0.02 | -3.12 | -0.55 | -0.19 | -0.53 | -0.80 |
| Bike Sharing | -5.02 | +0.00 | -0.71 | -0.09 | -0.49 | -0.67 | -0.72 | -2.34 |
| Ames · log price | -4.16 | -0.04 | -0.77 | -1.11 | -1.35 | +0.32 | +0.34 | -1.55 |
| Concrete · random | +3.03 | +0.01 | +0.30 | +0.02 | +0.34 | +0.47 | +0.48 | +1.40 |
| Energy · heating | +2.63 | +0.06 | +0.18 | -0.02 | +0.65 | +0.15 | +0.45 | +1.15 |
| Concrete · grouped | +2.17 | +0.00 | +0.19 | +0.03 | +0.22 | +0.36 | +0.35 | +1.02 |
| Energy · cooling | +1.83 | +0.00 | -0.01 | +0.01 | +0.14 | +0.37 | +0.56 | +0.75 |
| CIFAR-10 | +1.79 | +0.01 | +0.03 | +1.39 | +0.13 | +0.11 | +0.08 | +0.02 |
| Adult | +1.60 | +0.05 | +0.73 | -0.34 | -0.10 | +0.46 | +0.07 | +0.74 |
| RelBench churn | +1.02 | +1.31 | +0.26 | -0.13 | -0.15 | +0.01 | -0.03 | -0.25 |

Companion jobs use different training and evaluation procedures. The names match the [run log](003.md#run-log). See [phase times](#inside-the-companion-jobs) below.

| Companion job | 002 s | 003 s | Δ seconds |
|---|---:|---:|---:|
| `glove` | 137.43 | 75.09 | -62.33 |
| `otto` | 172.17 | 215.20 | +43.03 |
| `higgs` | 95.34 | 121.04 | +25.70 |
| `uplift` | 40.94 | 57.56 | +16.62 |
| `topics` | 43.24 | 30.88 | -12.36 |
| `rcv1` | 22.96 | 32.31 | +9.35 |
| `dense` | 371.03 | 378.84 | +7.82 |
| `mnist` | 6.63 | 14.01 | +7.38 |
| `churn` | 13.45 | 18.69 | +5.24 |
| `veterans` | 1.05 | 6.10 | +5.05 |
| `fill` | 31.74 | 35.30 | +3.56 |
| `shuttle` | 1.41 | 4.47 | +3.06 |
| `digits` | 2.04 | 5.00 | +2.96 |
| `session` | 40.13 | 42.96 | +2.83 |
| `sift` | 123.17 | 125.91 | +2.74 |
| `rocket` | 19.81 | 17.37 | -2.44 |
| `electricity` | 0.53 | 2.79 | +2.26 |
| `beir` | 7.40 | 5.33 | -2.07 |
| `amazon` | 7.32 | 5.74 | -1.58 |
| `m5` | 3.92 | 4.92 | +1.00 |
| `thyroid` | 1.57 | 2.47 | +0.91 |
| `click` | 1.04 | 1.93 | +0.88 |
| `pilot` | 127.91 | 127.33 | -0.58 |

## Inside the companion jobs

Seconds per successful job. **Other** is the whole process time left after subtracting the named phases. It includes startup and checks. A dash means the job has no separate clock for that column. Predict, Generate and Score use the full measured workload. Where only a rate was saved, divide its item count by that rate to recover seconds.

### HIGGS

**Pilot.** Predict sums three workers on the same 500,000 test rows each. Other includes decoding and staging, CSR conversion, XGBoost matrix construction and score checks.

| Pass · job | Total | Rust fit | XGBoost fit | MLP fit | Predict | Other |
|---|---:|---:|---:|---:|---:|---:|
| 001 · `pilot` | 255.7778 | 24.5004 | 60.4946 | 14.5873 | 0.6341 | 155.5615 |
| 002 · `pilot` | 127.9095 | 15.3319 | 25.2074 | 5.8813 | 0.2997 | 81.1891 |
| 003 · `pilot` | 127.3298 | 17.7985 | 32.0157 | 6.7604 | 0.3732 | 70.3820 |

**Dense.** Prepare writes the three CSV partitions. Fit covers the full Rust training process. Encode converts the test split. Export, serving and compatibility checks fall under Other.

| Pass · job | Total | Prepare | Rust fit | Encode | Other |
|---|---:|---:|---:|---:|---:|
| 001 · `dense` | 295.9119 | 152.8023 | 136.2269 | 1.1865 | 5.6962 |
| 002 · `dense` | 371.0282 | 228.6845 | 134.7485 | 1.5570 | 6.0383 |
| 003 · `dense` | 378.8449 | 270.0504 | 101.4447 | 1.1489 | 6.2009 |

**Streaming.** Three sklearn networks use all features, low-level features or derived features. Fit and prediction include clipping and copying the selected columns. Predict sums all three test passes. Verify checks the source; Other includes CSV decoding.

| Pass · job | Total | Verify | Combined fit | Low fit | Derived fit | Predict | Other |
|---|---:|---:|---:|---:|---:|---:|---:|
| 001 · `higgs` | 96.1766 | 2.1499 | 10.9758 | 11.4990 | 9.2304 | 0.1424 | 62.1791 |
| 002 · `higgs` | 95.3416 | 1.6282 | 10.8131 | 11.2658 | 9.1572 | 0.3111 | 62.1661 |
| 003 · `higgs` | 121.0384 | 1.6710 | 13.5171 | 14.6047 | 12.1806 | 0.2258 | 78.8392 |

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

[Full-pass history](trends.md) · [Clocks and limits](README.md#reading-the-clocks)
