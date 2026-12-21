# Expanded inputs · pass 003 serving replay

**0 of five flags reproduced.** Only original → 003 determines the outcome. Bike uses 111 channels and random-split Concrete uses 30. The [main Bike replay](bike-serving-scores.md) uses 14.

| Split · worker | Rows | Median p95 µs ↓ original → 003 | Models | Original first | 003 first | Reproduced? |
|---|---:|---:|---:|---:|---:|---|
| Bike · XGBoost | 1 | 14.375 → 11.375 | 0/3 | 3/9 | 1/9 | No |
| Bike · XGBoost | 64 | 224.895 → 197.980 | 0/3 | 1/9 | 1/9 | No |
| Bike · ridge | 1 | 15.375 → 19.750 | 1/1 | 1/3 | 2/3 | No |
| Bike · ridge | 64 | 13.896 → 28.000 | 1/1 | 1/3 | 1/3 | No |
| Concrete · ridge | 64 | 12.249 → 11.271 | 0/1 | 0/3 | 0/3 | No |

Both thresholds (25% and 1 µs per single or 10 µs per batch) must hold on the median of model medians, most models and most pairs in each order. Each model contributes six processes per worker.

## Recovery after the pressure stop

The interrupted run supplied 3 complete triples (prefix digest `3af0d76801c13ec38f729458ec9b9e234e8dc64fa7ec8db0b4650cc2ff03176b`). The next Bike ridge worker wrote its predictions but no timings. The retry restarted that triple and ran the remaining 81 processes. The [recovery record](expanded.json) has SHA-256 `197b09c280f05c6a68d95e3919fb99406714e0f61b9f1c4247843b3e878e5711`.

## Bike ridge · slow batches

In [pass 003](003.md) the seventh slowest of 128 batches took 852.208 µs. These counts use that same p95 cutoff. Each batch contains 64 rows.

| Worker | Processes at or above cutoff | Six process p95s in block order, µs |
|---|---:|---|
| original | 0/6 | 12.917, 13.000, 14.792, 61.541, 49.333, 13.000 |
| 002 | 0/6 | 12.791, 14.500, 16.417, 13.042, 34.667, 40.458 |
| 003 | 0/6 | 40.750, 14.417, 13.083, 41.334, 15.250, 72.333 |

## Pass 002 diagnostics

The pass workers use identical Python scripts and the same tree serving source. These comparisons reuse the same triples. Each cell gives the median p95 in µs and whether the paired thresholds held.

| Split · worker | Rows | Original → 002 | 002 → 003 |
|---|---:|---|---|
| Bike · XGBoost | 1 | 14.375 → 14.146 · No | 14.146 → 11.375 · No |
| Bike · XGBoost | 64 | 224.895 → 227.042 · No | 227.042 → 197.980 · No |
| Bike · ridge | 1 | 15.375 → 11.541 · No | 11.541 → 19.750 · Yes |
| Bike · ridge | 64 | 13.896 → 15.459 · No | 15.459 → 28.000 · No |
| Concrete · ridge | 64 | 12.249 → 24.188 · No | 24.188 → 11.271 · No |

## Typical and slow requests

Median nearest-rank p50 / p95 / p99 in µs across six processes, with the range of the six p95s in parentheses. Worker high-water RSS excludes the supervisor.

| Saved model | Worker | One row | Batch of 64 | Peak MiB |
|---|---|---|---|---:|
| bike-tree-42 | original | 10.251 / 14.375 / 41.938 (11.291–123.167) | 157.020 / 294.709 / 360.625 (210.417–19451.125) | 9.328 |
| bike-tree-42 | 002 | 11.416 / 25.084 / 41.604 (10.625–82.667) | 150.855 / 258.646 / 320.459 (174.042–2977.166) | 9.305 |
| bike-tree-42 | 003 | 10.125 / 11.166 / 26.084 (10.583–332.875) | 138.833 / 197.980 / 269.791 (145.875–8595.792) | 9.367 |
| bike-tree-7 | original | 10.166 / 12.146 / 31.312 (10.959–93.250) | 138.208 / 173.604 / 238.500 (145.292–13772.542) | 9.062 |
| bike-tree-7 | 002 | 10.771 / 12.688 / 26.791 (11.583–32.875) | 140.250 / 201.604 / 257.646 (163.959–14459.958) | 9.156 |
| bike-tree-7 | 003 | 10.229 / 13.333 / 29.688 (10.709–64.708) | 140.541 / 202.292 / 260.979 (166.458–32962.416) | 9.234 |
| bike-tree-123 | original | 10.416 / 18.146 / 48.562 (10.583–135.333) | 140.667 / 224.895 / 265.729 (148.584–16362.375) | 9.125 |
| bike-tree-123 | 002 | 10.354 / 14.146 / 42.895 (10.792–36.083) | 139.334 / 227.042 / 328.625 (149.042–21912.667) | 9.328 |
| bike-tree-123 | 003 | 10.062 / 11.375 / 17.646 (10.417–179.042) | 139.355 / 197.396 / 277.083 (148.291–7073.875) | 9.211 |
| bike-linear | original | 10.729 / 15.375 / 26.875 (11.458–45.083) | 12.688 / 13.896 / 47.041 (12.917–61.541) | 145.766 |
| bike-linear | 002 | 10.333 / 11.541 / 17.438 (11.041–24.625) | 12.646 / 15.459 / 36.104 (12.791–40.458) | 145.570 |
| bike-linear | 003 | 10.666 / 19.750 / 68.312 (11.750–74.666) | 12.896 / 28.000 / 69.959 (13.083–72.333) | 145.234 |
| concrete-linear | original | 10.229 / 11.729 / 19.188 (10.958–18.292) | 10.791 / 12.249 / 25.937 (11.208–13.541) | 145.594 |
| concrete-linear | 002 | 10.479 / 15.562 / 54.188 (12.000–46.000) | 10.854 / 24.188 / 52.751 (11.250–56.625) | 145.320 |
| concrete-linear | 003 | 10.416 / 11.959 / 20.896 (11.334–15.167) | 10.625 / 11.271 / 11.624 (10.958–11.458) | 145.688 |

All 90 processes matched the 129 saved outputs per model byte for byte. Each ran 512 timed singles and 128 timed batches. All 57,600 requests count, including the Python boundary or fresh DMatrix. A miss cannot establish equivalence or explain the earlier delay.

[Protocol](expanded.md) · [Measurements](expanded.json) · [Reproduction](README.md#expanded-inputs)
