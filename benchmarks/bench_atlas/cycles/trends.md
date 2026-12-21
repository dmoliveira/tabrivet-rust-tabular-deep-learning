# Bench Atlas · full-pass history

Each linked report covers 50 catalogue entries: 44 full-data evaluations, five parser checks and one missing archive. Changes are relative to the [original scores](../scores.md). Models, checkpoints, predictions and metrics count affected fits out of 227. The companion column counts changed primary values before rounding, out of 33 method rows.

| Pass | Revision | Models | Checkpoints | Prediction files | Scalar metrics | Companion | Native flags | Other flags | Failed attempts |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [001](001.md) | `81a7af8b` | 0 | 0 | 0 | 0 | 0 | 2 | 10 | 2 |
| [002](002.md) | `82c5d542` | 0 | 0 | 0 | 0 | 0 | 2 | 38 | 0 |
| [003](003.md) | `c52ed6f2` | 0 | 0 | 0 | 0 | 0 | 4 | 45 | 0 |
| [004](004.md) | `3128ce02` | 0 | 0 | 0 | 0 | 0 | 5 | 41 | 0 |
| [005](005.md) | `d02c0e89` | 0 | 0 | 0 | 0 | 0 | 3 | 38 | 0 |
| [006](006.md) | `7763b038` | 0 | 0 | 0 | 0 | 0 | 0 | 7 | 0 |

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
| [005](005.md#run-log) | 672.8 / 8.8 | 3,315.1 / 185.5 | 1,206.4 / 307.2 | 2,116.7 / 840.9 | porto · 3,568.2 | 60,358.6 |
| [006](006.md#run-log) | 674.0 / 6.4 | 3,544.4 / 130.5 | 1,353.3 / 258.9 | 2,468.0 / 907.5 | porto · 3,566.6 | 56,321.3 |

### Preparation versus training

Preparation covers the split and its files. Fashion-MNIST fit times sum the three native fits and the three XGBoost fits separately. sklearn and dense HIGGS each have one fit. The whole job also includes encoding, export and compatibility checks.

| Pass | Fashion prep s | Native fits s | XGBoost fits s | sklearn fit s | Dense HIGGS prep s | Native fit s |
|---|---:|---:|---:|---:|---:|---:|
| 001 | 9.99 | 61.29 | 879.78 | 14.84 | 152.80 | 136.23 |
| 002 | 4.52 | 35.62 | 590.25 | 12.22 | 228.68 | 134.75 |
| 003 | 7.80 | 55.69 | 626.61 | 11.75 | 270.05 | 101.44 |
| 004 | 8.23 | 71.37 | 831.63 | 9.67 | 156.59 | 173.19 |
| 005 | 9.59 | 73.12 | 729.57 | 15.01 | 210.46 | 93.06 |
| 006 | 6.24 | 46.10 | 824.31 | 18.11 | 151.54 | 102.04 |

[M5 paired study](../../atlas_temporal/#lower-memory-m5-evaluation) · [HIGGS bounded replay](../../atlas_higgs/memory-scores.md) · [Fashion reader pairs](fashion-scores.md)

## Which costs keep crossing the threshold?

Of **7** flags in pass 006, **3** also crossed both limits in the preceding pass. 38 earlier flags fell below the screen. Each pass uses the same published baseline. A repeated flag warrants a paired measurement. It does not identify the cause.

| Track · split | Model | Cost | Original → latest | Seeds | Passes flagged | Consecutive now |
|---|---|---|---:|---:|---|---:|
| main · ESC-50 · fold 2 | XGBoost | Fit MiB | 74.000 → 112.016 | 1/1 | 001, 002, 003, 004, 005, 006 | 6 |
| main · ESC-50 · fold 3 | XGBoost | Fit MiB | 92.984 → 124.047 | 1/1 | 001, 003, 004, 005, 006 | 4 |
| main · Housing | sklearn | One row µs | 13.708 → 19.208 | 1/1 | 002, 003, 005, 006 | 2 |
| main · Fashion-MNIST | XGBoost | One row µs | 96.417 → 131.833 | 2/3 | 001, 002, 006 | 1 |
| main · Card fraud | sklearn | 64 rows µs | 37.834 → 69.291 | 1/1 | 002, 004, 006 | 1 |
| main · Card fraud | sklearn | One row µs | 33.458 → 63.500 | 1/1 | 002, 006 | 1 |
| main · MovieLens 100K | sklearn | 64 rows µs | 13.584 → 24.208 | 1/1 | 003, 006 | 1 |

[Bike pairs](bike-scores.md) · [Bank and HAR](classifiers-scores.md) · [Cancer and Fashion](latency-scores.md) · [Housing and Ames](homes-scores.md) · [Four native pass 003 flags](native-003-scores.md)
