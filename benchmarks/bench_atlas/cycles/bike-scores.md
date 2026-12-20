# Bike Sharing · paired training replay

Four blocks × three seeds × two recipes, one fresh fit per build in every pair. All 48 fits matched their original validation curves, selected models, 3,476 test predictions and 129 probe scores. Costs below are medians by seed, in `7ed8b30` → `81a7af8` order. CPU is training user + system time.

## Scalar inputs · flag did not reproduce

Median fit 1.530 → 1.421 s. Both thresholds crossed on 0/3 seeds, 1/6 pairs with the original first and 0/6 with the newer build first.

| Seed | Fit s | CPU s | Fit MiB | Single p95 µs | Batch-64 p95 µs | Serve MiB |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 1.545 → 1.491 | 0.813 → 0.795 | 12.016 → 12.062 | 1.145 → 0.709 | 77.312 → 49.312 | 2.695 → 2.703 |
| 7 | 1.530 → 1.421 | 0.812 → 0.756 | 12.102 → 12.086 | 1.208 → 0.708 | 64.875 → 49.084 | 2.711 → 2.680 |
| 123 | 1.475 → 1.395 | 0.774 → 0.717 | 11.945 → 11.953 | 1.083 → 0.688 | 77.209 → 35.354 | 2.703 → 2.688 |

## Numeric ramps · flag did not reproduce

Median fit 1.509 → 1.474 s. Both thresholds crossed on 0/3 seeds, 0/6 pairs with the original first and 0/6 with the newer build first.

| Seed | Fit s | CPU s | Fit MiB | Single p95 µs | Batch-64 p95 µs | Serve MiB |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 1.299 → 1.207 | 0.755 → 0.702 | 12.805 → 12.820 | 1.229 → 0.854 | 71.688 → 54.666 | 2.734 → 2.742 |
| 7 | 1.509 → 1.491 | 0.877 → 0.828 | 12.789 → 12.781 | 1.167 → 0.750 | 75.042 → 55.875 | 2.734 → 2.719 |
| 123 | 1.645 → 1.474 | 0.970 → 0.820 | 12.836 → 12.789 | 1.188 → 0.813 | 63.520 → 43.750 | 2.734 → 2.734 |

The [decision rule](bike.md) concerns a large training slowdown. This small shared-host comparison cannot establish equivalence or isolate a code change. [Paired observations](bike.json)
