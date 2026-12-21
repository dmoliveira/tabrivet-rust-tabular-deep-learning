# Bench Atlas · full-pass history

Each linked report covers 50 catalogue entries: 44 full-data evaluations, five parser checks and one missing archive. Changes are relative to the [original scores](../scores.md). Models, checkpoints, predictions and metrics count affected fits out of 227. The companion column counts changed primary values before rounding, out of 33 method rows.

| Pass | Revision | Models | Checkpoints | Prediction files | Scalar metrics | Companion | Native flags | Other flags | Failed attempts |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [001](001.md) | `81a7af8b` | 0 | 0 | 0 | 0 | 0 | 2 | 10 | 2 |
| [002](002.md) | `82c5d542` | 0 | 0 | 0 | 0 | 0 | 2 | 38 | 0 |
| [003](003.md) | `c52ed6f2` | 0 | 0 | 0 | 0 | 0 | 4 | 45 | 0 |
| [004](004.md) | `3128ce02` | 0 | 0 | 0 | 0 | 0 | 5 | 41 | 0 |

Flags count [supervised cost increases](README.md#cost-screen) by split, engine and cost. Native includes numeric ramps. Other flags are XGBoost and sklearn. Failed attempts count workload attempts, excluding setup. Click a pass number for the full scores, worker peaks, serving latency and retry log. [Compare p50, p95 and p99 on flagged requests](serving.md). [Compare job times, retries and gaps](durations.md). [Compare elapsed and CPU time for training](fit-clocks-scores.md). [Compare TabRivet to each reference engine](engines.md). [Compare loading, first predictions and warm latency](startup.md). [Compare warm batches with full test exports](exports.md). [Separate cosine search from popularity fallback](recommendations.md). [Compare repeat and new-product hits on OTTO](sessions.md).

## Resource-intensive jobs

![Highest sampled memory across seven large jobs per pass. Full numbers in each linked run log.](memory.svg)

Successful process groups only. Each entry shows **highest sampled MiB / whole-job seconds**. An asterisk identifies a special allocator. Group samples are not worker high-water marks. Separate runs on a shared host cannot measure an isolated speedup.

| Pass | M5 | HIGGS pilot | HIGGS dense | Fashion-MNIST | Highest group sample · MiB | Lowest free disk · MiB |
|---|---:|---:|---:|---:|---:|---:|
| [001](001.md#run-log) | 3,245.2 / 42.2 | 3,817.4 / 255.8 \* | 2,551.2 / 295.9 | 3,385.3 / 980.2 | pilot · 3,817.4 | 1,577.6 |
| [002](002.md#run-log) | 660.9 / 3.9 | 3,033.1 / 127.9 | 1,205.4 / 371.0 | 4,337.8 / 655.8 | fashion · 4,337.8 | 5,018.3 |
| [003](003.md#run-log) | 489.3 / 4.9 | 3,878.9 / 127.3 | 1,188.1 / 378.8 | 2,522.0 / 712.9 | pilot · 3,878.9 | 3,228.7 |
| [004](004.md#run-log) | 681.9 / 12.7 | 3,175.3 / 288.7 | 1,293.9 / 335.2 | 2,516.4 / 932.1 | pilot · 3,175.3 | 81,126.3 |

### Preparation versus training

Preparation covers the split and its files. Fashion-MNIST fit times sum the three native fits and the three XGBoost fits separately. sklearn and dense HIGGS each have one fit. The whole job also includes encoding, export and compatibility checks.

| Pass | Fashion prep s | Native fits s | XGBoost fits s | sklearn fit s | Dense HIGGS prep s | Native fit s |
|---|---:|---:|---:|---:|---:|---:|
| 001 | 9.99 | 61.29 | 879.78 | 14.84 | 152.80 | 136.23 |
| 002 | 4.52 | 35.62 | 590.25 | 12.22 | 228.68 | 134.75 |
| 003 | 7.80 | 55.69 | 626.61 | 11.75 | 270.05 | 101.44 |
| 004 | 8.23 | 71.37 | 831.63 | 9.67 | 156.59 | 173.19 |

[M5 paired study](../../atlas_temporal/#lower-memory-m5-evaluation) · [HIGGS bounded replay](../../atlas_higgs/memory-scores.md) · [Fashion reader pairs](fashion-scores.md)

## Which costs keep crossing the threshold?

Of **46** flags in pass 004, **22** also crossed both limits in the preceding pass. 27 earlier flags fell below the screen. Each pass uses the same published baseline. A repeated flag warrants a paired measurement. It does not identify the cause.

| Track · split | Model | Cost | Original → latest | Seeds | Passes flagged | Consecutive now |
|---|---|---|---:|---:|---|---:|
| main · ESC-50 · fold 2 | XGBoost | Fit MiB | 74.000 → 112.328 | 1/1 | 001, 002, 003, 004 | 4 |
| main · Housing | XGBoost | 64 rows µs | 148.334 → 226.583 | 3/3 | 001, 002, 003, 004 | 4 |
| main · Housing | XGBoost | One row µs | 14.000 → 20.834 | 2/3 | 001, 002, 003, 004 | 4 |
| main · Bike Sharing | sklearn | One row µs | 17.875 → 26.500 | 1/1 | 002, 003, 004 | 3 |
| main · Bike Sharing | XGBoost | 64 rows µs | 121.625 → 241.125 | 3/3 | 002, 003, 004 | 3 |
| main · Bike Sharing | XGBoost | One row µs | 17.625 → 24.500 | 3/3 | 002, 003, 004 | 3 |
| main · ECG5000 | sklearn | One row µs | 23.166 → 42.875 | 1/1 | 002, 003, 004 | 3 |
| main · Energy · heating | sklearn | One row µs | 19.708 → 30.417 | 1/1 | 002, 003, 004 | 3 |
| main · Concrete · grouped | sklearn | One row µs | 20.041 → 28.083 | 1/1 | 002, 003, 004 | 3 |
| main · MovieLens 100K | sklearn | One row µs | 14.125 → 39.625 | 1/1 | 002, 003, 004 | 3 |
| main · MovieLens 100K | XGBoost | 64 rows µs | 291.125 → 581.125 | 3/3 | 002, 003, 004 | 3 |
| main · MovieLens 100K | XGBoost | One row µs | 18.833 → 34.792 | 2/3 | 002, 003, 004 | 3 |
| main · Adult | XGBoost | 64 rows µs | 287.791 → 371.375 | 2/3 | 003, 004 | 2 |
| main · ECG5000 | sklearn | Fit s | 1.433 → 4.627 | 1/1 | 003, 004 | 2 |
| main · ECG5000 | XGBoost | 64 rows µs | 315.083 → 494.875 | 3/3 | 003, 004 | 2 |
| main · Energy · cooling | XGBoost | One row µs | 14.666 → 19.791 | 2/3 | 003, 004 | 2 |
| main · Energy · heating | sklearn | 64 rows µs | 20.250 → 35.125 | 1/1 | 003, 004 | 2 |
| main · Energy · heating | XGBoost | 64 rows µs | 95.250 → 139.625 | 2/3 | 003, 004 | 2 |
| main · ESC-50 · fold 3 | XGBoost | Fit MiB | 92.984 → 124.391 | 1/1 | 001, 003, 004 | 2 |
| main · Concrete · grouped | XGBoost | 64 rows µs | 81.750 → 123.583 | 2/3 | 003, 004 | 2 |
| main · MolHIV | sklearn | 64 rows µs | 30.375 → 40.541 | 1/1 | 003, 004 | 2 |
| main · Santander | XGBoost | Fit s | 48.318 → 62.952 | 1/1 | 003, 004 | 2 |
| main · Adult | sklearn | 64 rows µs | 36.250 → 82.125 | 1/1 | 002, 004 | 1 |
| main · Adult | sklearn | One row µs | 46.000 → 82.334 | 1/1 | 002, 004 | 1 |
| main · Bank | sklearn | 64 rows µs | 23.000 → 60.583 | 1/1 | 002, 004 | 1 |
| main · Bank | sklearn | One row µs | 19.375 → 65.041 | 1/1 | 002, 004 | 1 |
| main · Bank | XGBoost | 64 rows µs | 139.458 → 279.333 | 3/3 | 002, 004 | 1 |
| main · Concrete · random | sklearn | 64 rows µs | 30.667 → 103.458 | 1/1 | 004 | 1 |
| main · Home Credit | TabRivet | 64 rows µs | 250.792 → 897.500 | 1/1 | 004 | 1 |
| main · Home Credit | TabRivet | Fit s | 21.397 → 29.458 | 1/1 | 004 | 1 |
| main · ECG5000 | TabRivet | 64 rows µs | 170.375 → 780.583 | 3/3 | 004 | 1 |
| main · Card fraud | sklearn | 64 rows µs | 37.834 → 86.333 | 1/1 | 002, 004 | 1 |
| main · HAR | XGBoost | One row µs | 52.625 → 79.417 | 2/3 | 002, 004 | 1 |
| main · IEEE-CIS | TabRivet | 64 rows µs | 118.459 → 468.417 | 1/1 | 004 | 1 |
| main · IEEE-CIS | XGBoost | One row µs | 34.458 → 51.083 | 1/1 | 004 | 1 |
| main · 20 Newsgroups | TabRivet | 64 rows µs | 60.000 → 142.750 | 3/3 | 004 | 1 |
| main · 20 Newsgroups | XGBoost | One row µs | 222.333 → 346.417 | 2/3 | 004 | 1 |
| main · Olist | sklearn | 64 rows µs | 38.041 → 71.083 | 1/1 | 001, 004 | 1 |
| main · Olist | sklearn | One row µs | 65.833 → 86.709 | 1/1 | 004 | 1 |
| main · Olist | XGBoost | 64 rows µs | 254.125 → 328.042 | 1/1 | 004 | 1 |
| main · Porto Seguro | sklearn | 64 rows µs | 50.375 → 66.750 | 1/1 | 004 | 1 |
| main · Porto Seguro | sklearn | One row µs | 31.625 → 72.458 | 1/1 | 004 | 1 |
| main · Porto Seguro | XGBoost | One row µs | 22.084 → 30.083 | 1/1 | 004 | 1 |
| main · RelBench churn | XGBoost | One row µs | 15.042 → 27.167 | 1/1 | 004 | 1 |
| main · Rossmann | XGBoost | 64 rows µs | 193.833 → 309.208 | 1/1 | 004 | 1 |
| main · Santander | sklearn | Fit s | 2.497 → 6.467 | 1/1 | 004 | 1 |

[Bike pairs](bike-scores.md) · [Bank and HAR](classifiers-scores.md) · [Cancer and Fashion](latency-scores.md) · [Housing and Ames](homes-scores.md) · [Four native pass 003 flags](native-003-scores.md)
