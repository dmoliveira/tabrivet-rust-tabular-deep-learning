# Serving flags · typical and slow requests

A higher p95 can coincide with a lower median. These tables show every warm request size that crossed the [p95 screen](README.md#cost-screen). The other percentiles describe those flags; they do not change the decision. Compare each pass to the [original study](../results.json).

| Pass | One-row flags | Batch-64 flags | p50 unchanged or lower | p99 higher | Largest fresh p95 / p50 |
|---|---:|---:|---:|---:|---:|
| [001](001.md) | 4 | 4 | 3 | 7 | 3.76× |
| [002](002.md) | 19 | 16 | 10 | 34 | 5.40× |
| [003](003.md) | 19 | 23 | 11 | 42 | 17.06× |
| [004](004.md) | 18 | 22 | 14 | 35 | 8.75× |
| [005](005.md) | 15 | 21 | 9 | 34 | 6.94× |

Counts are split × engine × request size, with main and follow-up splits kept separate. Each process contributes nearest ranks from 512 rotating singles or 128 batches of 64. For batches p95 is the seventh slowest request and p99 the second slowest. For each percentile take the median over seeds, never a pooled sample. A large spread alone cannot identify its cause.

## Pass 005 · original → fresh, µs per request

Sorted by fresh p95 divided by fresh p50. The last column counts matching seeds with a higher p50, even if the increase was small. sklearn has one deterministic fit.

| Track · split | Engine | Rows | p50 | p95 | p99 | Fresh p95 / p50 | p50 higher |
|---|---|---:|---:|---:|---:|---:|---:|
| main · Energy · cooling | XGBoost | 64 | 88.416 → 119.625 | 124.167 → 830.333 | 167.125 → 5,670.541 | 6.94× | 3/3 |
| main · ESC-50 · fold 5 | sklearn | 1 | 32.000 → 33.833 | 36.917 → 228.708 | 79.000 → 819.000 | 6.76× | 1/1 |
| main · Energy · cooling | XGBoost | 1 | 13.500 → 16.709 | 14.666 → 100.166 | 16.250 → 360.250 | 5.99× | 3/3 |
| main · Housing | sklearn | 64 | 13.458 → 25.041 | 14.125 → 112.125 | 15.917 → 149.541 | 4.48× | 1/1 |
| main · ESC-50 · fold 5 | sklearn | 64 | 50.875 → 52.958 | 105.792 → 230.583 | 194.208 → 743.958 | 4.35× | 1/1 |
| followup · Housing | sklearn | 64 | 32.875 → 31.375 | 54.875 → 131.375 | 140.667 → 259.833 | 4.19× | 0/1 |
| followup · Bike Sharing | sklearn | 64 | 31.041 → 27.042 | 31.875 → 112.209 | 33.125 → 132.208 | 4.15× | 0/1 |
| main · Concrete · grouped | XGBoost | 64 | 76.541 → 124.416 | 81.750 → 499.583 | 114.750 → 1,460.417 | 4.02× | 3/3 |
| followup · Bike Sharing | sklearn | 1 | 25.125 → 24.417 | 64.709 → 95.166 | 146.667 → 135.750 | 3.90× | 0/1 |
| main · Yellow Taxi | XGBoost | 1 | 13.834 → 13.500 | 17.375 → 44.083 | 20.792 → 111.709 | 3.27× | 0/1 |
| main · Energy · cooling | TabRivet | 64 | 57.958 → 44.334 | 61.875 → 136.583 | 72.416 → 357.375 | 3.08× | 0/3 |
| main · Housing | sklearn | 1 | 13.084 → 23.000 | 13.708 → 63.292 | 16.000 → 121.084 | 2.75× | 1/1 |
| main · OGBN-Arxiv | sklearn | 1 | 31.125 → 20.375 | 33.750 → 55.917 | 41.958 → 113.250 | 2.74× | 0/1 |
| main · Ames · log price | sklearn | 64 | 31.084 → 36.583 | 38.875 → 92.958 | 144.584 → 182.667 | 2.54× | 1/1 |
| main · Concrete · grouped | XGBoost | 1 | 11.250 → 15.333 | 11.667 → 38.875 | 12.000 → 220.875 | 2.54× | 3/3 |
| followup · Concrete · random | sklearn | 64 | 25.167 → 23.041 | 26.833 → 56.292 | 28.041 → 108.625 | 2.44× | 0/1 |
| main · HAR | sklearn | 64 | 39.708 → 45.458 | 40.459 → 109.334 | 42.583 → 162.667 | 2.41× | 1/1 |
| main · MovieLens 100K | sklearn | 1 | 13.209 → 21.875 | 14.125 → 50.167 | 17.541 → 132.041 | 2.29× | 1/1 |
| main · Concrete · grouped | TabRivet | 64 | 52.375 → 44.041 | 54.250 → 99.125 | 66.709 → 239.958 | 2.25× | 0/3 |
| followup · Concrete · random | sklearn | 1 | 24.583 → 24.542 | 34.667 → 51.125 | 168.083 → 138.542 | 2.08× | 0/1 |
| main · Yellow Taxi | XGBoost | 64 | 114.375 → 121.083 | 164.042 → 205.250 | 251.875 → 301.667 | 1.70× | 1/1 |
| main · Ames · log price | XGBoost | 64 | 285.917 → 391.833 | 309.083 → 606.708 | 339.708 → 1,112.833 | 1.55× | 3/3 |
| main · HAR | XGBoost | 1 | 44.167 → 61.125 | 52.625 → 90.875 | 68.917 → 132.417 | 1.49× | 3/3 |
| main · ECG5000 | XGBoost | 64 | 275.792 → 302.916 | 315.083 → 424.583 | 362.167 → 566.708 | 1.40× | 2/3 |
| main · Concrete · grouped | sklearn | 64 | 19.500 → 25.708 | 20.000 → 35.667 | 20.333 → 951.750 | 1.39× | 1/1 |
| main · MovieLens 100K | XGBoost | 64 | 231.417 → 342.250 | 291.125 → 466.584 | 339.834 → 497.958 | 1.36× | 3/3 |
| main · Housing | TabRivet | 64 | 42.500 → 45.041 | 45.084 → 60.875 | 56.834 → 91.166 | 1.35× | 2/3 |
| main · Housing | XGBoost | 64 | 139.291 → 248.833 | 148.334 → 318.916 | 171.125 → 571.083 | 1.28× | 3/3 |
| main · Adult | sklearn | 64 | 35.500 → 36.459 | 36.250 → 46.416 | 38.541 → 165.458 | 1.27× | 1/1 |
| main · ECG5000 | sklearn | 1 | 22.416 → 27.583 | 23.166 → 32.458 | 24.958 → 73.709 | 1.18× | 1/1 |
| main · Energy · heating | sklearn | 1 | 19.250 → 24.167 | 19.708 → 28.292 | 21.000 → 49.833 | 1.17× | 1/1 |
| main · Concrete · grouped | sklearn | 1 | 19.167 → 25.042 | 20.041 → 28.917 | 25.083 → 117.750 | 1.15× | 1/1 |
| main · Housing | XGBoost | 1 | 13.417 → 23.959 | 14.000 → 27.541 | 15.541 → 70.250 | 1.15× | 3/3 |
| main · MovieLens 100K | XGBoost | 1 | 16.791 → 26.709 | 18.833 → 30.041 | 25.167 → 62.000 | 1.12× | 3/3 |
| main · HAR | XGBoost | 64 | 751.250 → 1,052.875 | 912.958 → 1,162.792 | 1,059.583 → 1,259.417 | 1.10× | 3/3 |
| main · ECG5000 | sklearn | 64 | 30.625 → 41.666 | 31.625 → 42.625 | 35.042 → 44.666 | 1.02× | 1/1 |

[Cost history](trends.md) · [Clock definitions](README.md#reading-the-clocks)
