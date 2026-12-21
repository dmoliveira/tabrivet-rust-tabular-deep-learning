# Pass 004 · native cost flags and batch reversals

**0/5 native cost flags reproduced.** The native batch p95 remained above XGBoost under the paired rule on **0/3** selected splits.

A is the original native worker, B is native 004 and C is XGBoost 3.4.1 through DMatrix. Compare A → B using both 25% and 1 s per fit or 10 µs per batch. B versus C tests strictly higher native batch p95. Each decision needs the median of seed medians, most seeds and most pairs in both relative orders.

| Split | Contrast | Fit s or batch-64 p95 µs | Seeds | Left first | Right first | Reproduced? |
|---|---|---:|---:|---:|---:|---|
| Home Credit fit | A → B | 34.118 / 25.133 | 0/1 | 1/3 | 0/3 | No |
| ECG5000 | A → B | 142.771 / 95.959 | 0/3 | 0/9 | 0/9 | No |
| Home Credit | A → B | 142.958 / 90.770 | 0/1 | 0/3 | 0/3 | No |
| IEEE-CIS | A → B | 92.792 / 58.834 | 0/1 | 0/3 | 0/3 | No |
| 20 Newsgroups | A → B | 65.688 / 73.688 | 0/3 | 3/9 | 4/9 | No |
| ECG5000 | B > C | 95.959 / 289.978 | 0/3 | 0/9 | 0/9 | No |
| Home Credit | B > C | 90.770 / 471.709 | 0/1 | 0/3 | 0/3 | No |
| IEEE-CIS | B > C | 58.834 / 347.396 | 0/1 | 0/3 | 0/3 | No |

## Home Credit · six training pairs

| Release | Median fit s (range) | Training loop s | Fit CPU s | Fit peak MiB |
|---|---:|---:|---:|---:|
| original | 34.118 (11.681–55.347) | 29.504 | 18.316 | 16.84 |
| 004 | 25.133 (11.919–34.545) | 23.332 | 17.903 | 17.09 |

Fit includes startup and input. The loop includes validation and checkpointing. All 12 fits agreed on losses, selection, content and predictions. The IEEE-CIS native fit and two tree refits only restored missing models.

Host memory pressure stopped the first process group after 429.76 s (1,888.36 MiB sampled peak). The first 5 pairs keep their original clocks and checkpoints. The next fit stopped after 4 complete epochs. It restarted from seed 42. All exports and serving calls ran after restart.

## Serving · six processes per seed and worker

Each process timed 512 singles and 128 batches after warm-up. Cells are medians across six processes. Tail share is the fraction of batch wall in the slowest seven calls. Hits count p95s at or above the pass 004 native cutoff, even for the other engines. Serve CPU includes startup, loading, warm-up and output. It is not a per-request clock. RSS is the worker high-water mark.

### ECG5000

Macro-F1 ↑: native 0.429818, tree 0.532902 (3 seeds). Cutoff 780.583 µs.

| Seed | Worker | Single p95 µs | Batch p50 / p95 / p99 µs | Batch p95 range | Hits | Tail share | Serve CPU ms | Peak MiB |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 42 | original | 2.104 | 116.333 / 166.104 / 205.188 | 135.750–188.250 | 0/6 | 8.3% | 28.72 | 3.14 |
| 42 | 004 | 1.480 | 66.791 / 83.230 / 115.708 | 69.208–141.750 | 0/6 | 7.9% | 19.25 | 3.23 |
| 42 | tree | 26.458 | 216.688 / 280.125 / 330.000 | 219.916–334.125 | 0/6 | 7.8% | 62.62 | 8.10 |
| 7 | original | 2.042 | 104.583 / 131.187 / 177.438 | 116.208–191.916 | 0/6 | 8.3% | 26.64 | 3.13 |
| 7 | 004 | 1.479 | 68.021 / 106.334 / 172.000 | 83.917–122.459 | 0/6 | 10.3% | 19.30 | 3.16 |
| 7 | tree | 26.895 | 227.062 / 289.978 / 350.875 | 261.792–361.208 | 0/6 | 8.0% | 66.97 | 8.22 |
| 123 | original | 2.167 | 105.583 / 142.771 / 165.250 | 121.750–181.500 | 0/6 | 8.0% | 27.48 | 3.16 |
| 123 | 004 | 1.417 | 68.209 / 95.959 / 124.750 | 76.583–172.291 | 0/6 | 8.9% | 18.86 | 3.14 |
| 123 | tree | 30.583 | 213.125 / 305.791 / 430.021 | 274.667–495.667 | 0/6 | 9.4% | 61.84 | 7.98 |

### Home Credit

ROC-AUC ↑: native 0.750108, tree 0.760973 (1 seed). Cutoff 897.500 µs.

| Seed | Worker | Single p95 µs | Batch p50 / p95 / p99 µs | Batch p95 range | Hits | Tail share | Serve CPU ms | Peak MiB |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 42 | original | 2.104 | 99.709 / 142.958 / 201.521 | 105.792–211.833 | 0/6 | 8.8% | 25.46 | 3.23 |
| 42 | 004 | 1.520 | 65.666 / 90.770 / 116.625 | 67.542–119.875 | 0/6 | 9.2% | 19.17 | 3.24 |
| 42 | tree | 25.792 | 303.438 / 471.709 / 548.542 | 345.708–495.000 | 0/6 | 8.2% | 84.36 | 9.72 |

### IEEE-CIS

ROC-AUC ↑: native 0.846691, tree 0.886952 (1 seed). Cutoff 468.417 µs.

| Seed | Worker | Single p95 µs | Batch p50 / p95 / p99 µs | Batch p95 range | Hits | Tail share | Serve CPU ms | Peak MiB |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 42 | original | 1.292 | 64.042 / 92.792 / 135.146 | 67.083–127.209 | 0/6 | 8.7% | 18.54 | 2.91 |
| 42 | 004 | 0.938 | 41.709 / 58.834 / 73.438 | 43.875–70.375 | 0/6 | 8.2% | 13.23 | 2.91 |
| 42 | tree | 31.355 | 208.167 / 347.396 / 459.062 | 262.792–463.833 | 0/6 | 9.4% | 65.18 | 9.52 |

### 20 Newsgroups

Macro-F1 ↑: native 0.677683, tree 0.556552 (3 seeds). Cutoff 142.750 µs.

| Seed | Worker | Single p95 µs | Batch p50 / p95 / p99 µs | Batch p95 range | Hits | Tail share | Serve CPU ms | Peak MiB |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 42 | original | 1.958 | 38.646 / 61.458 / 113.042 | 40.250–99.750 | 0/6 | 11.9% | 20.09 | 8.80 |
| 42 | 004 | 2.000 | 39.000 / 73.688 / 113.041 | 38.125–93.000 | 0/6 | 11.4% | 20.80 | 8.87 |
| 42 | tree | 171.625 | 3,299.500 / 3,886.000 / 4,597.355 | 3,422.084–4,398.625 | 6/6 | 6.8% | 700.09 | 19.05 |
| 7 | original | 1.833 | 39.396 / 67.729 / 117.166 | 41.291–96.042 | 0/6 | 11.6% | 19.97 | 8.76 |
| 7 | 004 | 1.708 | 40.104 / 79.250 / 133.292 | 63.458–141.333 | 0/6 | 13.5% | 20.74 | 8.81 |
| 7 | tree | 166.438 | 3,252.875 / 4,007.146 / 4,359.771 | 3,399.500–4,168.834 | 6/6 | 6.9% | 701.94 | 19.01 |
| 123 | original | 1.770 | 39.375 / 65.688 / 114.438 | 52.417–84.375 | 0/6 | 12.0% | 20.91 | 8.88 |
| 123 | 004 | 1.646 | 39.251 / 60.354 / 106.395 | 44.667–69.875 | 0/6 | 11.7% | 20.18 | 8.77 |
| 123 | tree | 174.167 | 3,453.500 / 3,961.459 / 4,222.501 | 3,390.125–4,811.167 | 6/6 | 6.5% | 733.84 | 19.06 |

Checked 24 full exports (647,121 rows) and 18,576 probe rows. The 48 triples include all 92,160 requests (0 zero ticks). Restarted group sampled peak 1,756.88 MiB in 104.76 s. These trials reuse known models and tests. A miss does not establish equivalence or explain a slow request.

[Protocol](native-004.md) · [Measurements](native-004.json) · [Reproduction](README.md#replay-the-pass-004-batch-reversals)
