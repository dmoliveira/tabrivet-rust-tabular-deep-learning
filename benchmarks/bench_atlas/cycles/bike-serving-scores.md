# Bike Sharing · three-worker serving replay

**0 of 3 flags reproduced on both pass builds.** Each row compares fresh processes on the same saved models. The first two comparisons per flag decide the result. The 002 → 003 check is descriptive: the Python scripts are identical and the two tree executables use the same serving source.

| Model | Rows | A → B | Median p95 µs ↓ | Models | A first | B first | Crossed? |
|---|---:|---|---:|---:|---:|---:|---|
| XGBoost | 1 | original → 002 | 19.771 → 18.334 | 0/3 | 1/9 | 2/9 | No |
| XGBoost | 1 | original → 003 | 19.771 → 18.375 | 0/3 | 0/9 | 1/9 | No |
| XGBoost | 1 | 002 → 003 | 18.334 → 18.375 | 0/3 | 2/9 | 2/9 | No |
| XGBoost | 64 | original → 002 | 174.562 → 182.355 | 0/3 | 1/9 | 1/9 | No |
| XGBoost | 64 | original → 003 | 174.562 → 168.583 | 0/3 | 0/9 | 0/9 | No |
| XGBoost | 64 | 002 → 003 | 182.355 → 168.583 | 0/3 | 1/9 | 0/9 | No |
| sklearn ridge | 1 | original → 002 | 49.770 → 26.041 | 0/1 | 0/3 | 1/3 | No |
| sklearn ridge | 1 | original → 003 | 49.770 → 36.000 | 0/1 | 0/3 | 1/3 | No |
| sklearn ridge | 1 | 002 → 003 | 26.041 → 36.000 | 1/1 | 1/3 | 3/3 | No |

The [screen](bike-serving.md) requires increases of at least 25% and 1 µs for singles or 10 µs for batches. Both limits apply to the median of model medians, a strict majority of models and a strict majority of pairs in each relative order.

## Spread across the six execution orders

| Model | Worker | One p95 µs | Batch-64 p95 µs | Peak MiB |
|---|---|---|---|---|
| bike-tree-42 | original | 18.375 (13.125–30.542) | 164.895 (140.833–250.375) | 8.109 (8.078–8.188) |
| bike-tree-42 | 002 | 17.355 (14.375–19.083) | 148.855 (115.209–192.416) | 8.141 (8.125–8.203) |
| bike-tree-42 | 003 | 17.541 (11.208–24.292) | 154.854 (127.542–300.125) | 8.094 (8.016–8.125) |
| bike-tree-7 | original | 19.938 (14.041–30.750) | 174.562 (145.291–208.958) | 8.531 (8.469–8.578) |
| bike-tree-7 | 002 | 18.334 (14.459–28.292) | 182.355 (149.667–246.958) | 8.516 (8.406–8.578) |
| bike-tree-7 | 003 | 18.375 (13.000–47.042) | 168.583 (133.375–204.625) | 8.461 (8.422–8.531) |
| bike-tree-123 | original | 19.771 (18.208–22.458) | 201.292 (186.625–216.500) | 8.875 (8.781–9.031) |
| bike-tree-123 | 002 | 22.833 (17.875–34.375) | 210.062 (186.542–235.167) | 8.891 (8.828–8.938) |
| bike-tree-123 | 003 | 20.855 (18.000–27.208) | 190.667 (173.083–238.833) | 8.875 (8.797–8.953) |
| bike-linear | original | 49.770 (24.625–66.167) | 22.916 (18.209–63.625) | 145.852 (145.516–146.953) |
| bike-linear | 002 | 26.041 (21.958–39.375) | 28.020 (19.667–38.625) | 145.711 (145.203–145.797) |
| bike-linear | 003 | 36.000 (25.375–66.375) | 51.062 (18.333–105.250) | 146.070 (145.234–146.625) |

Medians (ranges) over six processes. All 72 processes matched their 129 original served values byte for byte, including the ridge rounding difference against full scoring. The 46,080 timed requests include the Python boundary or a fresh DMatrix. Each triple supplies all three contrasts, so they share observations. A negative result cannot establish equivalence or explain the earlier slowdowns.

[Protocol](bike-serving.md) · [Measurements](bike-serving.json) · [Reproduction](README.md)
