# Serving flags · typical and slow requests

A higher p95 can coincide with a lower median. These tables show every warm request size that crossed the [p95 screen](README.md#cost-screen). The other percentiles describe those flags; they do not change the decision. Compare each pass to the [original study](../results.json).

| Pass | One-row flags | Batch-64 flags | p50 unchanged or lower | p99 higher | Largest fresh p95 / p50 |
|---|---:|---:|---:|---:|---:|
| [001](001.md) | 4 | 4 | 3 | 7 | 3.76× |
| [002](002.md) | 19 | 16 | 10 | 34 | 5.40× |
| [003](003.md) | 19 | 23 | 11 | 42 | 17.06× |

Counts are split × engine × request size, with main and follow-up splits kept separate. Each process contributes nearest ranks from 512 rotating singles or 128 batches of 64. For batches p95 is the seventh slowest request and p99 the second slowest. For each percentile take the median over seeds, never a pooled sample. A large spread alone cannot identify its cause.

## Pass 003 · original → fresh, µs per request

Sorted by fresh p95 divided by fresh p50. The last column counts matching seeds with a higher p50, even if the increase was small. sklearn has one deterministic fit.

| Track · split | Engine | Rows | p50 | p95 | p99 | Fresh p95 / p50 | p50 higher |
|---|---|---:|---:|---:|---:|---:|---:|
| followup · Bike Sharing | sklearn | 64 | 31.041 → 49.958 | 31.875 → 852.208 | 33.125 → 1,277.334 | 17.06× | 1/1 |
| followup · Bike Sharing | sklearn | 1 | 25.125 → 27.833 | 64.709 → 326.583 | 146.667 → 685.583 | 11.73× | 1/1 |
| main · Home Credit | XGBoost | 64 | 464.875 → 491.250 | 996.125 → 3,182.125 | 4,244.833 → 5,642.042 | 6.48× | 1/1 |
| main · Housing | sklearn | 64 | 13.458 → 26.625 | 14.125 → 130.333 | 15.917 → 225.167 | 4.90× | 1/1 |
| main · ESC-50 · fold 3 | TabRivet | 64 | 288.292 → 190.792 | 483.667 → 933.459 | 698.917 → 3,751.500 | 4.89× | 0/1 |
| main · Porto Seguro | XGBoost | 64 | 282.166 → 326.750 | 315.333 → 1,580.375 | 353.375 → 4,089.208 | 4.84× | 1/1 |
| main · Housing | sklearn | 1 | 13.084 → 25.750 | 13.708 → 119.583 | 16.000 → 263.625 | 4.64× | 1/1 |
| main · Santander | XGBoost | 1 | 31.375 → 29.584 | 38.334 → 126.291 | 42.500 → 441.625 | 4.27× | 0/1 |
| main · OGBN-Arxiv | sklearn | 64 | 44.584 → 38.625 | 59.041 → 159.958 | 206.708 → 312.583 | 4.14× | 0/1 |
| main · MolHIV | sklearn | 64 | 26.125 → 26.709 | 30.375 → 91.667 | 127.000 → 140.875 | 3.43× | 1/1 |
| main · Santander | sklearn | 64 | 41.334 → 44.041 | 89.834 → 147.083 | 148.250 → 238.292 | 3.34× | 1/1 |
| followup · Bike Sharing | XGBoost | 1 | 26.875 → 24.834 | 40.292 → 77.333 | 138.584 → 166.208 | 3.11× | 0/3 |
| main · OGBN-Arxiv | sklearn | 1 | 31.125 → 27.584 | 33.750 → 80.625 | 41.958 → 153.667 | 2.92× | 0/1 |
| main · ESC-50 · fold 5 | sklearn | 1 | 32.000 → 25.375 | 36.917 → 72.292 | 79.000 → 124.625 | 2.85× | 0/1 |
| main · Energy · cooling | sklearn | 64 | 19.791 → 25.125 | 20.584 → 69.167 | 23.750 → 177.083 | 2.75× | 1/1 |
| main · Bike Sharing | sklearn | 1 | 16.958 → 17.250 | 17.875 → 45.250 | 23.000 → 87.792 | 2.62× | 1/1 |
| main · MovieLens 100K | XGBoost | 1 | 16.791 → 27.083 | 18.833 → 69.500 | 25.167 → 130.458 | 2.57× | 3/3 |
| followup · Concrete · random | sklearn | 64 | 25.167 → 27.250 | 26.833 → 67.875 | 28.041 → 195.583 | 2.49× | 1/1 |
| main · ECG5000 | XGBoost | 64 | 275.792 → 313.333 | 315.083 → 779.291 | 362.167 → 1,829.417 | 2.49× | 3/3 |
| followup · Bike Sharing | XGBoost | 64 | 289.291 → 349.625 | 413.625 → 843.541 | 765.375 → 1,482.625 | 2.41× | 2/3 |
| main · ECG5000 | XGBoost | 1 | 23.416 → 22.875 | 27.166 → 55.167 | 31.708 → 158.458 | 2.41× | 0/3 |
| main · MolHIV | sklearn | 1 | 22.792 → 23.083 | 27.166 → 55.500 | 53.084 → 109.792 | 2.40× | 1/1 |
| main · Bike Sharing | XGBoost | 1 | 14.542 → 13.500 | 17.625 → 29.167 | 39.458 → 51.625 | 2.16× | 1/3 |
| main · MovieLens 100K | sklearn | 64 | 13.250 → 18.791 | 13.584 → 39.250 | 15.667 → 139.042 | 2.09× | 1/1 |
| main · Santander | sklearn | 1 | 30.084 → 29.875 | 39.833 → 61.042 | 82.875 → 253.166 | 2.04× | 0/1 |
| main · Energy · heating | sklearn | 64 | 19.708 → 20.375 | 20.250 → 39.125 | 20.375 → 117.417 | 1.92× | 1/1 |
| main · Bike Sharing | XGBoost | 64 | 116.000 → 113.917 | 121.625 → 174.458 | 162.375 → 185.916 | 1.53× | 0/3 |
| main · MovieLens 100K | XGBoost | 64 | 231.417 → 456.500 | 291.125 → 697.000 | 339.834 → 1,342.042 | 1.53× | 3/3 |
| main · ECG5000 | sklearn | 1 | 22.416 → 28.709 | 23.166 → 43.542 | 24.958 → 151.250 | 1.52× | 1/1 |
| main · Energy · heating | XGBoost | 64 | 86.250 → 105.542 | 95.250 → 158.375 | 136.041 → 213.291 | 1.50× | 3/3 |
| main · Housing | TabRivet + ramps | 64 | 65.792 → 63.834 | 70.584 → 95.583 | 78.209 → 141.333 | 1.50× | 1/3 |
| main · Energy · cooling | sklearn | 1 | 19.500 → 25.333 | 26.125 → 37.542 | 56.417 → 102.792 | 1.48× | 1/1 |
| main · Housing | XGBoost | 1 | 13.417 → 25.042 | 14.000 → 36.750 | 15.541 → 80.333 | 1.47× | 3/3 |
| main · Ames · log price | XGBoost | 64 | 285.917 → 391.458 | 309.083 → 554.666 | 339.708 → 990.958 | 1.42× | 3/3 |
| main · Adult | XGBoost | 64 | 242.667 → 266.625 | 287.791 → 371.458 | 337.459 → 471.583 | 1.39× | 3/3 |
| main · Housing | XGBoost | 64 | 139.291 → 241.292 | 148.334 → 333.459 | 171.125 → 404.958 | 1.38× | 3/3 |
| main · Concrete · grouped | sklearn | 1 | 19.167 → 20.459 | 20.041 → 26.917 | 25.083 → 112.458 | 1.32× | 1/1 |
| main · MovieLens 100K | sklearn | 1 | 13.209 → 20.959 | 14.125 → 26.167 | 17.541 → 96.291 | 1.25× | 1/1 |
| main · Energy · cooling | XGBoost | 1 | 13.500 → 15.041 | 14.666 → 18.375 | 16.250 → 54.625 | 1.22× | 3/3 |
| main · Concrete · grouped | XGBoost | 64 | 76.541 → 92.333 | 81.750 → 108.500 | 114.750 → 138.792 | 1.18× | 3/3 |
| main · Energy · heating | sklearn | 1 | 19.250 → 24.667 | 19.708 → 28.917 | 21.000 → 91.917 | 1.17× | 1/1 |
| main · ECG5000 | sklearn | 64 | 30.625 → 41.500 | 31.625 → 46.250 | 35.042 → 143.375 | 1.11× | 1/1 |

[Cost history](trends.md) · [Clock definitions](README.md#reading-the-clocks)
