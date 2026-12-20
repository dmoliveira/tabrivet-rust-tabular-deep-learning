# Serving flags · typical and slow requests

A higher p95 can coincide with a lower median. These tables show every warm request size that crossed the [p95 screen](README.md#cost-screen). The other percentiles describe those flags; they do not change the decision. Compare each pass to the [original study](../results.json).

| Pass | One-row flags | Batch-64 flags | p50 unchanged or lower | p99 higher | Largest fresh p95 / p50 |
|---|---:|---:|---:|---:|---:|
| [001](001.md) | 4 | 4 | 3 | 7 | 3.76× |
| [002](002.md) | 19 | 16 | 10 | 34 | 5.40× |
| [003](003.md) | 19 | 23 | 11 | 42 | 17.06× |
| [004](004.md) | 18 | 22 | 14 | 35 | 8.75× |

Counts are split × engine × request size, with main and follow-up splits kept separate. Each process contributes nearest ranks from 512 rotating singles or 128 batches of 64. For batches p95 is the seventh slowest request and p99 the second slowest. For each percentile take the median over seeds, never a pooled sample. A large spread alone cannot identify its cause.

## Pass 004 · original → fresh, µs per request

Sorted by fresh p95 divided by fresh p50. The last column counts matching seeds with a higher p50, even if the increase was small. sklearn has one deterministic fit.

| Track · split | Engine | Rows | p50 | p95 | p99 | Fresh p95 / p50 | p50 higher |
|---|---|---:|---:|---:|---:|---:|---:|
| main · ECG5000 | TabRivet | 64 | 146.208 → 89.208 | 170.375 → 780.583 | 187.500 → 3,435.833 | 8.75× | 0/3 |
| main · Home Credit | TabRivet | 64 | 142.792 → 103.000 | 250.792 → 897.500 | 2,846.375 → 6,010.334 | 8.71× | 0/1 |
| main · IEEE-CIS | TabRivet | 64 | 87.083 → 61.417 | 118.459 → 468.417 | 252.375 → 1,915.916 | 7.63× | 0/1 |
| main · Concrete · random | sklearn | 64 | 19.958 → 19.959 | 30.667 → 103.458 | 110.875 → 175.708 | 5.18× | 1/1 |
| main · Card fraud | sklearn | 64 | 34.333 → 22.750 | 37.834 → 86.333 | 39.875 → 151.875 | 3.79× | 0/1 |
| main · Adult | sklearn | 1 | 28.208 → 23.542 | 46.000 → 82.334 | 145.041 → 136.416 | 3.50× | 0/1 |
| main · Olist | sklearn | 1 | 29.792 → 28.375 | 65.833 → 86.709 | 193.041 → 190.167 | 3.06× | 0/1 |
| main · Porto Seguro | sklearn | 1 | 28.375 → 26.500 | 31.625 → 72.458 | 79.375 → 125.292 | 2.73× | 0/1 |
| main · Bank | sklearn | 1 | 17.834 → 24.292 | 19.375 → 65.041 | 28.000 → 122.541 | 2.68× | 1/1 |
| main · IEEE-CIS | XGBoost | 1 | 27.500 → 19.791 | 34.458 → 51.083 | 72.834 → 87.917 | 2.58× | 0/1 |
| main · 20 Newsgroups | XGBoost | 1 | 128.750 → 134.333 | 222.333 → 346.417 | 1,032.208 → 661.458 | 2.58× | 2/3 |
| main · 20 Newsgroups | TabRivet | 64 | 55.792 → 56.084 | 60.000 → 142.750 | 62.916 → 315.958 | 2.55× | 2/3 |
| main · Adult | sklearn | 64 | 35.500 → 32.292 | 36.250 → 82.125 | 38.541 → 141.125 | 2.54× | 0/1 |
| main · Olist | sklearn | 64 | 31.958 → 28.333 | 38.041 → 71.083 | 73.417 → 145.042 | 2.51× | 0/1 |
| main · RelBench churn | XGBoost | 1 | 12.750 → 10.834 | 15.042 → 27.167 | 34.542 → 66.750 | 2.51× | 0/1 |
| main · Bank | sklearn | 64 | 19.875 → 26.083 | 23.000 → 60.583 | 24.708 → 147.292 | 2.32× | 1/1 |
| main · MovieLens 100K | sklearn | 1 | 13.209 → 19.250 | 14.125 → 39.625 | 17.541 → 100.458 | 2.06× | 1/1 |
| main · Rossmann | XGBoost | 64 | 152.500 → 158.583 | 193.833 → 309.208 | 230.417 → 536.500 | 1.95× | 1/1 |
| main · Bank | XGBoost | 64 | 132.667 → 145.417 | 139.458 → 279.333 | 193.083 → 412.000 | 1.92× | 3/3 |
| main · ECG5000 | sklearn | 1 | 22.416 → 23.583 | 23.166 → 42.875 | 24.958 → 134.334 | 1.82× | 1/1 |
| main · Porto Seguro | sklearn | 64 | 39.291 → 37.625 | 50.375 → 66.750 | 218.792 → 132.375 | 1.77× | 0/1 |
| main · ECG5000 | XGBoost | 64 | 275.792 → 280.333 | 315.083 → 494.875 | 362.167 → 1,087.166 | 1.77× | 1/3 |
| main · HAR | XGBoost | 1 | 44.167 → 46.375 | 52.625 → 79.417 | 68.917 → 112.958 | 1.71× | 3/3 |
| main · Olist | XGBoost | 64 | 197.958 → 201.167 | 254.125 → 328.042 | 345.750 → 425.291 | 1.63× | 1/1 |
| main · Porto Seguro | XGBoost | 1 | 18.000 → 18.917 | 22.084 → 30.083 | 23.166 → 53.625 | 1.59× | 1/1 |
| main · Concrete · grouped | sklearn | 1 | 19.167 → 17.750 | 20.041 → 28.083 | 25.083 → 87.042 | 1.58× | 0/1 |
| main · Concrete · grouped | XGBoost | 64 | 76.541 → 78.542 | 81.750 → 123.583 | 114.750 → 154.167 | 1.57× | 2/3 |
| main · MolHIV | sklearn | 64 | 26.125 → 26.125 | 30.375 → 40.541 | 127.000 → 85.625 | 1.55× | 0/1 |
| main · Bike Sharing | XGBoost | 64 | 116.000 → 162.500 | 121.625 → 241.125 | 162.375 → 247.917 | 1.48× | 3/3 |
| main · Energy · heating | sklearn | 64 | 19.708 → 24.542 | 20.250 → 35.125 | 20.375 → 148.834 | 1.43× | 1/1 |
| main · Adult | XGBoost | 64 | 242.667 → 260.209 | 287.791 → 371.375 | 337.459 → 507.166 | 1.43× | 2/3 |
| main · Energy · cooling | XGBoost | 1 | 13.500 → 14.792 | 14.666 → 19.791 | 16.250 → 50.917 | 1.34× | 2/3 |
| main · Energy · heating | XGBoost | 64 | 86.250 → 105.542 | 95.250 → 139.625 | 136.041 → 209.417 | 1.32× | 2/3 |
| main · MovieLens 100K | XGBoost | 64 | 231.417 → 446.500 | 291.125 → 581.125 | 339.834 → 762.458 | 1.30× | 3/3 |
| main · Housing | XGBoost | 64 | 139.291 → 176.792 | 148.334 → 226.583 | 171.125 → 263.709 | 1.28× | 3/3 |
| main · Bike Sharing | XGBoost | 1 | 14.542 → 20.000 | 17.625 → 24.500 | 39.458 → 62.917 | 1.23× | 3/3 |
| main · MovieLens 100K | XGBoost | 1 | 16.791 → 28.584 | 18.833 → 34.792 | 25.167 → 68.208 | 1.22× | 3/3 |
| main · Housing | XGBoost | 1 | 13.417 → 17.334 | 14.000 → 20.834 | 15.541 → 25.583 | 1.20× | 3/3 |
| main · Energy · heating | sklearn | 1 | 19.250 → 25.792 | 19.708 → 30.417 | 21.000 → 76.916 | 1.18× | 1/1 |
| main · Bike Sharing | sklearn | 1 | 16.958 → 25.083 | 17.875 → 26.500 | 23.000 → 34.042 | 1.06× | 1/1 |

[Cost history](trends.md) · [Clock definitions](README.md#reading-the-clocks)
