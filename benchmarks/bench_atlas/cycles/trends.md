# Bench Atlas · full-pass history

Each linked report covers 50 catalogue entries: 44 full-data evaluations, five parser checks and one missing archive. Changes are relative to the [original scores](../scores.md). Models, checkpoints, predictions and metrics count affected fits out of 227. The companion column counts changed primary values before rounding, out of 33 method rows.

| Pass | Revision | Models | Checkpoints | Prediction files | Scalar metrics | Companion | Native flags | Other flags | Failed attempts |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [001](001.md) | `81a7af8b` | 0 | 0 | 0 | 0 | 0 | 2 | 10 | 2 |
| [002](002.md) | `82c5d542` | 0 | 0 | 0 | 0 | 0 | 2 | 38 | 0 |
| [003](003.md) | `c52ed6f2` | 0 | 0 | 0 | 0 | 0 | 4 | 45 | 0 |

Flags count [supervised cost increases](README.md#cost-screen) by split, engine and cost. Native includes numeric ramps. Other flags are XGBoost and sklearn. Failed attempts count workload attempts, excluding setup. Click a pass number for the full scores, worker peaks, serving latency and retry log. [Compare p50, p95 and p99 on flagged requests](serving.md). [Compare job times, retries and gaps](durations.md). [Compare TabRivet to each reference engine](engines.md).

## Resource-intensive jobs

![Highest sampled memory across seven large jobs per pass. Full numbers in each linked run log.](memory.svg)

Successful process groups only. Each entry shows **highest sampled MiB / whole-job seconds**. An asterisk identifies a special allocator. Group samples are not worker high-water marks. Separate runs on a shared host cannot measure an isolated speedup.

| Pass | M5 | HIGGS pilot | HIGGS dense | Fashion-MNIST | Highest group sample · MiB | Lowest free disk · MiB |
|---|---:|---:|---:|---:|---:|---:|
| [001](001.md#run-log) | 3,245.2 / 42.2 | 3,817.4 / 255.8 \* | 2,551.2 / 295.9 | 3,385.3 / 980.2 | pilot · 3,817.4 | 1,577.6 |
| [002](002.md#run-log) | 660.9 / 3.9 | 3,033.1 / 127.9 | 1,205.4 / 371.0 | 4,337.8 / 655.8 | fashion · 4,337.8 | 5,018.3 |
| [003](003.md#run-log) | 489.3 / 4.9 | 3,878.9 / 127.3 | 1,188.1 / 378.8 | 2,522.0 / 712.9 | pilot · 3,878.9 | 3,228.7 |

### Preparation versus training

Preparation covers the split and its files. Fashion-MNIST fit times sum the three native fits and the three XGBoost fits separately. sklearn and dense HIGGS each have one fit. The whole job also includes encoding, export and compatibility checks.

| Pass | Fashion prep s | Native fits s | XGBoost fits s | sklearn fit s | Dense HIGGS prep s | Native fit s |
|---|---:|---:|---:|---:|---:|---:|
| 001 | 9.99 | 61.29 | 879.78 | 14.84 | 152.80 | 136.23 |
| 002 | 4.52 | 35.62 | 590.25 | 12.22 | 228.68 | 134.75 |
| 003 | 7.80 | 55.69 | 626.61 | 11.75 | 270.05 | 101.44 |

[M5 paired study](../../atlas_temporal/#lower-memory-m5-evaluation) · [HIGGS bounded replay](../../atlas_higgs/memory-scores.md) · [Fashion reader pairs](fashion-scores.md)

## Which costs keep crossing the threshold?

Of **49** flags in pass 003, **18** also crossed both limits in the preceding pass. 22 earlier flags fell below the screen. Each pass uses the same published baseline. A repeated flag warrants a paired measurement. It does not identify the cause.

| Track · split | Model | Cost | Original → latest | Seeds | Passes flagged | Consecutive now |
|---|---|---|---:|---:|---|---:|
| main · Ames · log price | XGBoost | 64 rows µs | 309.083 → 554.666 | 3/3 | 001, 002, 003 | 3 |
| main · ESC-50 · fold 2 | XGBoost | Fit MiB | 74.000 → 112.234 | 1/1 | 001, 002, 003 | 3 |
| main · Housing | XGBoost | 64 rows µs | 148.334 → 333.459 | 3/3 | 001, 002, 003 | 3 |
| main · Housing | XGBoost | One row µs | 14.000 → 36.750 | 3/3 | 001, 002, 003 | 3 |
| main · Bike Sharing | sklearn | One row µs | 17.875 → 45.250 | 1/1 | 002, 003 | 2 |
| main · Bike Sharing | XGBoost | 64 rows µs | 121.625 → 174.458 | 2/3 | 002, 003 | 2 |
| main · Bike Sharing | XGBoost | One row µs | 17.625 → 29.167 | 2/3 | 002, 003 | 2 |
| main · ECG5000 | sklearn | 64 rows µs | 31.625 → 46.250 | 1/1 | 002, 003 | 2 |
| main · ECG5000 | sklearn | One row µs | 23.166 → 43.542 | 1/1 | 002, 003 | 2 |
| main · ECG5000 | XGBoost | One row µs | 27.166 → 55.167 | 3/3 | 002, 003 | 2 |
| main · Energy · cooling | sklearn | 64 rows µs | 20.584 → 69.167 | 1/1 | 002, 003 | 2 |
| main · Energy · heating | sklearn | One row µs | 19.708 → 28.917 | 1/1 | 002, 003 | 2 |
| main · Housing | sklearn | 64 rows µs | 14.125 → 130.333 | 1/1 | 002, 003 | 2 |
| main · Housing | sklearn | One row µs | 13.708 → 119.583 | 1/1 | 002, 003 | 2 |
| main · Concrete · grouped | sklearn | One row µs | 20.041 → 26.917 | 1/1 | 002, 003 | 2 |
| main · MovieLens 100K | sklearn | One row µs | 14.125 → 26.167 | 1/1 | 002, 003 | 2 |
| main · MovieLens 100K | XGBoost | 64 rows µs | 291.125 → 697.000 | 3/3 | 002, 003 | 2 |
| main · MovieLens 100K | XGBoost | One row µs | 18.833 → 69.500 | 3/3 | 002, 003 | 2 |
| followup · Bike Sharing | sklearn | 64 rows µs | 31.875 → 852.208 | 1/1 | 003 | 1 |
| followup · Bike Sharing | sklearn | One row µs | 64.709 → 326.583 | 1/1 | 003 | 1 |
| followup · Bike Sharing | XGBoost | 64 rows µs | 413.625 → 843.541 | 2/3 | 003 | 1 |
| followup · Bike Sharing | XGBoost | One row µs | 40.292 → 77.333 | 3/3 | 003 | 1 |
| followup · Concrete · random | sklearn | 64 rows µs | 26.833 → 67.875 | 1/1 | 003 | 1 |
| main · Adult | XGBoost | 64 rows µs | 287.791 → 371.458 | 2/3 | 003 | 1 |
| main · OGBN-Arxiv | sklearn | 64 rows µs | 59.041 → 159.958 | 1/1 | 003 | 1 |
| main · OGBN-Arxiv | sklearn | One row µs | 33.750 → 80.625 | 1/1 | 003 | 1 |
| main · Home Credit | XGBoost | 64 rows µs | 996.125 → 3,182.125 | 1/1 | 003 | 1 |
| main · ECG5000 | sklearn | Fit s | 1.433 → 2.726 | 1/1 | 003 | 1 |
| main · ECG5000 | XGBoost | 64 rows µs | 315.083 → 779.291 | 3/3 | 003 | 1 |
| main · Energy · cooling | sklearn | One row µs | 26.125 → 37.542 | 1/1 | 003 | 1 |
| main · Energy · cooling | XGBoost | One row µs | 14.666 → 18.375 | 2/3 | 003 | 1 |
| main · Energy · heating | sklearn | 64 rows µs | 20.250 → 39.125 | 1/1 | 003 | 1 |
| main · Energy · heating | sklearn | Fit s | 1.258 → 2.305 | 1/1 | 003 | 1 |
| main · Energy · heating | XGBoost | 64 rows µs | 95.250 → 158.375 | 2/3 | 003 | 1 |
| main · ESC-50 · fold 3 | TabRivet | 64 rows µs | 483.667 → 933.459 | 1/1 | 003 | 1 |
| main · ESC-50 · fold 3 | XGBoost | Fit MiB | 92.984 → 126.891 | 1/1 | 001, 003 | 1 |
| main · ESC-50 · fold 5 | sklearn | One row µs | 36.917 → 72.292 | 1/1 | 001, 003 | 1 |
| main · Housing | TabRivet + ramps | 64 rows µs | 70.584 → 95.583 | 2/3 | 003 | 1 |
| main · IEEE-CIS | TabRivet | Fit s | 26.471 → 39.364 | 1/1 | 003 | 1 |
| main · Concrete · grouped | XGBoost | 64 rows µs | 81.750 → 108.500 | 2/3 | 003 | 1 |
| main · MolHIV | sklearn | 64 rows µs | 30.375 → 91.667 | 1/1 | 003 | 1 |
| main · MolHIV | sklearn | One row µs | 27.166 → 55.500 | 1/1 | 003 | 1 |
| main · MovieLens 100K | sklearn | 64 rows µs | 13.584 → 39.250 | 1/1 | 003 | 1 |
| main · Porto Seguro | XGBoost | 64 rows µs | 315.333 → 1,580.375 | 1/1 | 003 | 1 |
| main · Santander | sklearn | 64 rows µs | 89.834 → 147.083 | 1/1 | 003 | 1 |
| main · Santander | sklearn | One row µs | 39.833 → 61.042 | 1/1 | 003 | 1 |
| main · Santander | TabRivet | Fit s | 22.637 → 49.325 | 1/1 | 003 | 1 |
| main · Santander | XGBoost | Fit s | 48.318 → 65.642 | 1/1 | 003 | 1 |
| main · Santander | XGBoost | One row µs | 38.334 → 126.291 | 1/1 | 003 | 1 |

[Bike pairs](bike-scores.md) · [Bank and HAR](classifiers-scores.md) · [Cancer and Fashion](latency-scores.md) · [Housing and Ames](homes-scores.md)
