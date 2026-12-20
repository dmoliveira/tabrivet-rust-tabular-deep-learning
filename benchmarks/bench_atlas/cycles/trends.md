# Bench Atlas · full-pass history

Each linked report covers 50 catalogue entries: 44 full-data evaluations, five parser checks and one missing archive. Changes are relative to the [original scores](../scores.md). The three digest and metric columns count affected fits out of 227. The companion column counts changed primary values before rounding, out of 33 method rows.

| Pass | Revision | Models | Prediction files | Scalar metrics | Companion | Native flags | Other flags | Failed attempts |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| [001](001.md) | `81a7af8b` | 0 | 0 | 0 | 0 | 2 | 10 | 2 |

Flags count [supervised cost increases](README.md#cost-screen) by split, engine and cost. Native includes numeric ramps. Other flags are XGBoost and sklearn. Failed attempts count workload attempts, excluding setup. Click a pass number for the full scores, worker peaks, serving latency and retry log.

## Which costs keep crossing the threshold?

Only one full pass is available. A recurring flag needs two consecutive passes.

## Resource-intensive jobs

Successful process groups only. Each entry shows **highest sampled MiB / whole-job seconds**. An asterisk identifies a special allocator. Group samples are not worker high-water marks. Separate runs on a shared host cannot measure an isolated speedup.

| Pass | M5 | HIGGS pilot | HIGGS dense | Highest group sample · MiB | Lowest free disk · MiB |
|---|---:|---:|---:|---:|---:|
| [001](001.md#run-log) | 3,245.2 / 42.2 | 3,817.4 / 255.8 \* | 2,551.2 / 295.9 | pilot · 3,817.4 | 1,577.6 |

[M5 paired study](../../atlas_temporal/#lower-memory-m5-evaluation) · [HIGGS bounded replay](../../atlas_higgs/memory-scores.md) · [Bike pairs](bike-scores.md)
