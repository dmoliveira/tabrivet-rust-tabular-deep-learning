# IEEE-CIS · can earlier transactions help?

[Frozen comparison](ieee.md) · [Aggregate evidence](ieee.json) · [Replay](README.md#replay-ieee-cis)

Exploratory, same known test. We reused the original three results from the
seed-42 screen and added 18 fits. Fit / validation / test: 401,567 / 70,865 / 118,108.

* **History improves TabRivet ROC-AUC: yes.** Change vs Current row: +0.00445, 3/3 seed wins.
* **Frauds found in the top 1%:** -42 / -6 / -35 for TabRivet by seed, With history minus Current row (-27.7 on average).
* **Gap narrows vs Original: yes.** XGBoost minus TabRivet ROC-AUC: +0.04878 → +0.02424 → +0.02128 (Original → Current row → With history).
* **Gap closed: no.** TabRivet beat XGBoost on 0/3 seeds with history on both sides.

## Test quality and training

Quality: mean ± population SD, seed order 42 / 7 / 123. Ridge is one deterministic
fit and produces margins. Fit wall and process peak RSS are medians. TabRivet reads
CSV and saves checkpoints. References read encoded files.
Shared machine load varied substantially, including swapping during training.
Do not infer training speedups from these wall times.

| Inputs | Model | ROC-AUC by seed ↑ | Mean ± SD | AP ↑ | Accuracy ↑ | Log loss ↓ | Fit s | Fit MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Original | TabRivet | 0.84669 / 0.83711 / 0.82702 | 0.83694 ± 0.00803 | 0.36006 | 0.96932 | 0.11360 | 190.805 | 11.97 |
| Original | XGBoost | 0.88695 / 0.88597 / 0.88422 | 0.88572 ± 0.00113 | 0.48612 | 0.97332 | 0.09697 | 37.703 | 1062.45 |
| Original | Ridge | 0.77125 | 0.77125 | 0.24484 | 0.96649 | — | 8.702 | 942.70 |
| Current row | TabRivet | 0.86540 / 0.86616 / 0.86004 | 0.86386 ± 0.00272 | 0.43821 | 0.97097 | 0.10592 | 19.099 | 14.30 |
| Current row | XGBoost | 0.88414 / 0.88904 / 0.89114 | 0.88810 ± 0.00293 | 0.48429 | 0.97326 | 0.09668 | 13.644 | 1145.28 |
| Current row | Ridge | 0.83066 | 0.83066 | 0.40690 | 0.96935 | — | 2.340 | 991.42 |
| With history | TabRivet | 0.87102 / 0.86976 / 0.86418 | 0.86832 ± 0.00297 | 0.43218 | 0.97116 | 0.10557 | 22.354 | 13.67 |
| With history | XGBoost | 0.89024 / 0.88757 / 0.89098 | 0.88960 ± 0.00147 | 0.48938 | 0.97341 | 0.09592 | 20.373 | 1335.75 |
| With history | Ridge | 0.83126 | 0.83126 | 0.40763 | 0.96943 | — | 2.698 | 1139.19 |

## Review the top 1%

Review 1,181 transactions with the highest scores, breaking ties by test order.
Recall divides hits by all 4,064 frauds. Precision divides by the 1,181 reviews.
The original screen did not retain the scores needed to reconstruct that queue.

| Inputs | Model | Hits by seed ↑ | Mean hits ↑ | Recall ↑ | Precision ↑ |
|---|---|---:|---:|---:|---:|
| Current row | TabRivet | 957 / 929 / 940 | 942.0 | 23.18% | 79.76% |
| Current row | XGBoost | 1023 / 1012 / 1017 | 1017.3 | 25.03% | 86.14% |
| Current row | Ridge | 952 | 952.0 | 23.43% | 80.61% |
| With history | TabRivet | 915 / 923 / 905 | 914.3 | 22.50% | 77.42% |
| With history | XGBoost | 1014 / 1012 / 1019 | 1015.0 | 24.98% | 85.94% |
| With history | Ridge | 950 | 950.0 | 23.38% | 80.44% |

## Paired serving

Apple M5 Pro, 64 GiB RAM, macOS 26.4.1.
First 64 encoded test rows, optimized TabRivet and in-place XGBoost 3.4.1.
One CPU thread. Times in µs per request ↓. Four alternating pairs per
seed, 512 timed singles and 128 timed batches per process after 64 warm-ups per size.
Medians within seed, then across seeds. Peak = process high-water RSS. No history
lookup, CSV parsing, normalization or network time. The primary study’s separate
DMatrix and pre-optimization measurements are in `arms`, these pairs in `trials`.

| Inputs | Model | 1 p95 by seed | 1 p95 | 64 p95 by seed | 64 p95 | 64 p99 | Peak MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| Current row | TabRivet | 0.646 / 0.667 / 0.625 | 0.646 | 34.104 / 39.770 / 33.771 | 34.104 | 42.583 | 2.92 |
| Current row | XGBoost | 11.709 / 11.729 / 11.709 | 11.709 | 164.104 / 126.625 / 127.459 | 127.459 | 151.958 | 8.66 |
| With history | TabRivet | 0.812 / 0.688 / 0.688 | 0.688 | 56.896 / 37.188 / 37.062 | 37.188 | 42.124 | 2.95 |
| With history | XGBoost | 16.062 / 11.875 / 11.354 | 11.875 | 139.334 / 124.208 / 122.603 | 124.208 | 144.667 | 8.66 |

All six optimized networks reproduced the complete test score files. Each Rust serving
process exported 129 responses for comparison. Each C API response was checked, including
warm-ups. The saved trees also matched under XGBoost 3.2.0 and 3.4.1. Across Rust CLI
builds the same checkpoints gave byte-identical CSVs.

## Preparation and history state

Original reads the archive. Each changed recipe starts from the verified Original CSVs.
Preparation includes export, plus the Rust pass and independent check for With history.
Encoding is a separate CSV-to-float32 export. Matches count test feature hashes seen
in fit or validation, excluding the target.

| Inputs | Features → channels | Missing cells | Matches | Prepare s | Encode s |
|---|---:|---:|---:|---:|---:|
| Original | 54 → 123 | 12,158,645 | 0 | 110.604 | 17.178 |
| Current row | 59 → 133 | 12,158,645 | 0 | 14.193 | 1.207 |
| With history | 70 → 155 | 12,982,594 | 0 | 13.722 | 1.366 |

The Rust history process took **0.187 s** for 590,540 events and peaked at **123.66 MiB**,
including reading and writing. Every count, elapsed time and mean matched a separate
grouped calculation. Ties are groups with multiple events at the same second and key.

| History key | Distinct keys | Tied groups |
|---|---:|---:|
| Card code | 13,553 | 146 |
| Card + address | 39,974 | 70 |
| Pair + amount | 280,286 | 43 |
| Pair + day anchor | 217,020 | 55 |
