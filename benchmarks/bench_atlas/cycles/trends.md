# Bench Atlas · full-pass history

Each linked report covers 50 catalogue entries: 44 full-data evaluations, five parser checks and one missing archive. Changes are relative to the [original scores](../scores.md). Models, checkpoints, predictions and metrics count affected fits out of 227. The companion column counts changed primary values before rounding, out of 33 method rows.

| Pass | Revision | Models | Checkpoints | Prediction files | Scalar metrics | Companion | Native flags | Other flags | Failed attempts |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [001](001.md) | `81a7af8b` | 0 | 0 | 0 | 0 | 0 | 2 | 10 | 2 |
| [002](002.md) | `82c5d542` | 0 | 0 | 0 | 0 | 0 | 2 | 38 | 0 |

Flags count [supervised cost increases](README.md#cost-screen) by split, engine and cost. Native includes numeric ramps. Other flags are XGBoost and sklearn. Failed attempts count workload attempts, excluding setup. Click a pass number for the full scores, worker peaks, serving latency and retry log.

## Resource-intensive jobs

![Highest sampled memory across seven large jobs per pass. Full numbers in each linked run log.](memory.svg)

Successful process groups only. Each entry shows **highest sampled MiB / whole-job seconds**. An asterisk identifies a special allocator. Group samples are not worker high-water marks. Separate runs on a shared host cannot measure an isolated speedup.

| Pass | M5 | HIGGS pilot | HIGGS dense | Fashion-MNIST | Highest group sample · MiB | Lowest free disk · MiB |
|---|---:|---:|---:|---:|---:|---:|
| [001](001.md#run-log) | 3,245.2 / 42.2 | 3,817.4 / 255.8 \* | 2,551.2 / 295.9 | 3,385.3 / 980.2 | pilot · 3,817.4 | 1,577.6 |
| [002](002.md#run-log) | 660.9 / 3.9 | 3,033.1 / 127.9 | 1,205.4 / 371.0 | 4,337.8 / 655.8 | fashion · 4,337.8 | 5,018.3 |

### Preparation versus training

Preparation covers the split and its files. Fashion-MNIST fit times sum the three native fits and the three XGBoost fits separately. sklearn and dense HIGGS each have one fit. The whole job also includes encoding, export and compatibility checks.

| Pass | Fashion prep s | Native fits s | XGBoost fits s | sklearn fit s | Dense HIGGS prep s | Native fit s |
|---|---:|---:|---:|---:|---:|---:|
| 001 | 9.99 | 61.29 | 879.78 | 14.84 | 152.80 | 136.23 |
| 002 | 4.52 | 35.62 | 590.25 | 12.22 | 228.68 | 134.75 |

[M5 paired study](../../atlas_temporal/#lower-memory-m5-evaluation) · [HIGGS bounded replay](../../atlas_higgs/memory-scores.md) · [Fashion reader pairs](fashion-scores.md)

## Which costs keep crossing the threshold?

Of **40** flags in pass 002, **7** also crossed both limits in the preceding pass. 5 earlier flags fell below the screen. Each pass uses the same published baseline. A repeated flag warrants a paired measurement. It does not identify the cause.

| Track · split | Model | Cost | Original → latest | Seeds | Passes flagged | Consecutive now |
|---|---|---|---:|---:|---|---:|
| main · Ames · log price | sklearn | 64 rows µs | 38.875 → 112.958 | 1/1 | 001, 002 | 2 |
| main · Ames · log price | XGBoost | 64 rows µs | 309.083 → 450.042 | 3/3 | 001, 002 | 2 |
| main · Cancer | sklearn | One row µs | 44.250 → 68.875 | 1/1 | 001, 002 | 2 |
| main · ESC-50 · fold 2 | XGBoost | Fit MiB | 74.000 → 114.562 | 1/1 | 001, 002 | 2 |
| main · Fashion-MNIST | XGBoost | One row µs | 96.417 → 149.583 | 2/3 | 001, 002 | 2 |
| main · Housing | XGBoost | 64 rows µs | 148.334 → 287.583 | 3/3 | 001, 002 | 2 |
| main · Housing | XGBoost | One row µs | 14.000 → 45.833 | 3/3 | 001, 002 | 2 |
| main · Adult | sklearn | 64 rows µs | 36.250 → 90.375 | 1/1 | 002 | 1 |
| main · Adult | sklearn | One row µs | 46.000 → 76.250 | 1/1 | 002 | 1 |
| main · Ames · log price | sklearn | Fit s | 1.436 → 3.074 | 1/1 | 002 | 1 |
| main · Ames · log price | sklearn | One row µs | 29.875 → 67.792 | 1/1 | 002 | 1 |
| main · Bank | sklearn | 64 rows µs | 23.000 → 205.500 | 1/1 | 002 | 1 |
| main · Bank | sklearn | One row µs | 19.375 → 75.666 | 1/1 | 002 | 1 |
| main · Bank | TabRivet + ramps | Fit s | 2.273 → 4.049 | 2/3 | 002 | 1 |
| main · Bank | XGBoost | 64 rows µs | 139.458 → 265.375 | 3/3 | 002 | 1 |
| main · Bank | XGBoost | One row µs | 17.041 → 24.209 | 3/3 | 002 | 1 |
| main · Bike Sharing | sklearn | 64 rows µs | 25.333 → 83.875 | 1/1 | 002 | 1 |
| main · Bike Sharing | sklearn | One row µs | 17.875 → 54.000 | 1/1 | 002 | 1 |
| main · Bike Sharing | XGBoost | 64 rows µs | 121.625 → 228.000 | 3/3 | 002 | 1 |
| main · Bike Sharing | XGBoost | One row µs | 17.625 → 23.875 | 2/3 | 002 | 1 |
| main · Cancer | sklearn | Fit s | 1.654 → 3.086 | 1/1 | 002 | 1 |
| main · Forest Cover | sklearn | 64 rows µs | 43.500 → 113.709 | 1/1 | 002 | 1 |
| main · ECG5000 | sklearn | 64 rows µs | 31.625 → 62.000 | 1/1 | 002 | 1 |
| main · ECG5000 | sklearn | One row µs | 23.166 → 30.500 | 1/1 | 002 | 1 |
| main · ECG5000 | XGBoost | One row µs | 27.166 → 40.292 | 2/3 | 002 | 1 |
| main · Energy · cooling | sklearn | 64 rows µs | 20.584 → 47.125 | 1/1 | 002 | 1 |
| main · Energy · heating | sklearn | One row µs | 19.708 → 52.125 | 1/1 | 002 | 1 |
| main · Card fraud | sklearn | 64 rows µs | 37.834 → 48.375 | 1/1 | 002 | 1 |
| main · Card fraud | sklearn | One row µs | 33.458 → 82.583 | 1/1 | 002 | 1 |
| main · HAR | sklearn | 64 rows µs | 40.459 → 104.584 | 1/1 | 002 | 1 |
| main · HAR | sklearn | One row µs | 21.208 → 41.708 | 1/1 | 002 | 1 |
| main · HAR | TabRivet | Fit s | 4.153 → 5.559 | 2/3 | 002 | 1 |
| main · HAR | XGBoost | 64 rows µs | 912.958 → 1,694.125 | 3/3 | 002 | 1 |
| main · HAR | XGBoost | One row µs | 52.625 → 93.875 | 3/3 | 002 | 1 |
| main · Housing | sklearn | 64 rows µs | 14.125 → 32.167 | 1/1 | 002 | 1 |
| main · Housing | sklearn | One row µs | 13.708 → 40.166 | 1/1 | 002 | 1 |
| main · Concrete · grouped | sklearn | One row µs | 20.041 → 36.833 | 1/1 | 002 | 1 |
| main · MovieLens 100K | sklearn | One row µs | 14.125 → 29.250 | 1/1 | 002 | 1 |
| main · MovieLens 100K | XGBoost | 64 rows µs | 291.125 → 518.084 | 3/3 | 002 | 1 |
| main · MovieLens 100K | XGBoost | One row µs | 18.833 → 30.958 | 2/3 | 002 | 1 |

[Bike pairs](bike-scores.md) · [Bank and HAR](classifiers-scores.md) · [Cancer and Fashion](latency-scores.md) · [Housing and Ames](homes-scores.md)
