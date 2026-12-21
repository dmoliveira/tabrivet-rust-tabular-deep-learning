# Serving flags · typical and slow requests

A higher p95 can coincide with a lower median. These tables show every warm request size that crossed the [p95 screen](README.md#cost-screen). The other percentiles describe those flags; they do not change the decision. Compare each pass to the [original study](../results.json).

| Pass | One-row flags | Batch-64 flags | p50 unchanged or lower | p99 higher | Largest fresh p95 / p50 |
|---|---:|---:|---:|---:|---:|
| [001](001.md) | 4 | 4 | 3 | 7 | 3.76× |
| [002](002.md) | 19 | 16 | 10 | 34 | 5.40× |
| [003](003.md) | 19 | 23 | 11 | 42 | 17.06× |
| [004](004.md) | 18 | 22 | 14 | 35 | 8.75× |
| [005](005.md) | 15 | 21 | 9 | 34 | 6.94× |
| [006](006.md) | 3 | 2 | 4 | 5 | 3.31× |

Counts are split × engine × request size, with main and follow-up splits kept separate. Each process contributes nearest ranks from 512 rotating singles or 128 batches of 64. For batches p95 is the seventh slowest request and p99 the second slowest. For each percentile take the median over seeds, never a pooled sample. A large spread alone cannot identify its cause.

## Pass 006 · original → fresh, µs per request

Sorted by fresh p95 divided by fresh p50. The last column counts matching seeds with a higher p50, even if the increase was small. sklearn has one deterministic fit.

| Track · split | Engine | Rows | p50 | p95 | p99 | Fresh p95 / p50 | p50 higher |
|---|---|---:|---:|---:|---:|---:|---:|
| main · Card fraud | sklearn | 64 | 34.333 → 20.917 | 37.834 → 69.291 | 39.875 → 122.042 | 3.31× | 0/1 |
| main · Card fraud | sklearn | 1 | 29.000 → 19.541 | 33.458 → 63.500 | 54.500 → 93.333 | 3.25× | 0/1 |
| main · MovieLens 100K | sklearn | 64 | 13.250 → 10.084 | 13.584 → 24.208 | 15.667 → 63.958 | 2.40× | 0/1 |
| main · Fashion-MNIST | XGBoost | 1 | 80.667 → 80.417 | 96.417 → 131.833 | 141.833 → 174.708 | 1.64× | 1/3 |
| main · Housing | sklearn | 1 | 13.084 → 15.458 | 13.708 → 19.208 | 16.000 → 65.375 | 1.24× | 1/1 |

[Cost history](trends.md) · [Clock definitions](README.md#reading-the-clocks)
