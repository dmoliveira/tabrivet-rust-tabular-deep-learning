# Model loading and the first prediction

In [pass 004](004.md), TabRivet took less time to load and score one row on **33 of 34** main splits against XGBoost and **29** against sklearn. For warm one-row p95 the counts were **34** and **34**.

**Load + first** adds the two measured intervals in each fresh serving process. It excludes process launch, input preparation and the gap between timers. The export worker has already read the model, so these runs do not measure cold storage or service startup.

## When does the warm result reverse?

Counts show how often TabRivet had the smaller file or lower median time, excluding ties. The last column lists splits where TabRivet had lower warm p95 but higher load + first. **Every seed** requires lower load + first on each matching seed. sklearn ran once.

| Pass | Against | File | Load | First | Load + first | Every seed | Warm p95 | Reversals |
|---|---|---:|---:|---:|---:|---:|---:|---|
| [001](001.md) | XGBoost | 32 | 33 | 34 | 33 | 33 | 34 | IMDb |
| [001](001.md) | sklearn | 1 | 29 | 34 | 30 | — | 34 | Fashion-MNIST, HAR, 20 Newsgroups, IMDb |
| [002](002.md) | XGBoost | 32 | 33 | 34 | 33 | 33 | 34 | IMDb |
| [002](002.md) | sklearn | 1 | 30 | 34 | 31 | — | 34 | Fashion-MNIST, 20 Newsgroups, IMDb |
| [003](003.md) | XGBoost | 32 | 33 | 34 | 33 | 33 | 34 | IMDb |
| [003](003.md) | sklearn | 1 | 28 | 34 | 30 | — | 34 | Fashion-MNIST, 20 Newsgroups, IMDb, ESC-50 · fold 3 |
| [004](004.md) | XGBoost | 32 | 33 | 34 | 33 | 33 | 34 | IMDb |
| [004](004.md) | sklearn | 1 | 29 | 34 | 29 | — | 34 | Fashion-MNIST, HAR, 20 Newsgroups, IMDb, MovieLens 100K |

## IMDb · sparse classification

In **12 of 12** matching IMDb seed comparisons, TabRivet scored the first row faster than XGBoost but spent longer on load + first. The same three seeds recur in each pass. In pass 004, the median TabRivet file was 743,096 bytes and the XGBoost file was 199,610 bytes. Median load times were 6.853 and 4.276 ms respectively. These clocks do not separate disk reads from decoding and setup.

![IMDb median load plus first call and warm one-row p95 in microseconds, on separate scales](startup.svg)

## What the workers time

* [TabRivet](../../native/bench_atlas/native.rs) checks the input layout and loads the SafeTensors model, including its saved mappings. The sparse text fits store column IDs as strings.
* [XGBoost](../../native/bench_atlas/tree.rs) loads the shared library and UBJ model and sets the CPU and thread count. Each prediction builds a fresh DMatrix.
* [sklearn](../linear.py) imports Python libraries and constructs the estimator before the load timer. The NPZ file contains coefficients and intercepts. Predictions include the Python call.

File sizes cover these artifacts only. All workers read prepared features. The [first call](../../native/bench_atlas/common.rs) scores the first probe row once. Warm p95 uses 512 rotating calls after 64 warm-ups. These clocks describe the measured paths on a shared host. Compare [quality, fit time and memory](engines.md) alongside latency.

## Pass 004 · file and latency by split

Times in µs. Each column shows its own median across fits, so load + first can differ from the sum of the two medians. The range gives the lowest and highest per-fit totals. The [scale screen](../scale.md) uses one seed. Ramps and follow-ups are excluded.

| Split | Engine · n | File KiB | Load | First | Load + first | Total range | Warm p95 |
|---|---|---:|---:|---:|---:|---:|---:|
| Cancer | TabRivet · 3 | 34.85 | 100.375 | 2.042 | 102.417 | 99.000–119.750 | 0.500 |
| Cancer | XGBoost · 3 | 108.30 | 2,086.959 | 55.250 | 2,145.167 | 2,032.709–2,149.958 | 7.375 |
| Cancer | sklearn · 1 | 0.74 | 478.500 | 147.458 | 625.958 | — | 12.791 |
| Bank | TabRivet · 3 | 37.38 | 230.833 | 3.500 | 234.333 | 221.917–310.750 | 1.041 |
| Bank | XGBoost · 3 | 369.13 | 4,398.583 | 128.792 | 4,527.375 | 4,205.583–4,829.959 | 21.084 |
| Bank | sklearn · 1 | 0.79 | 1,075.375 | 210.416 | 1,285.791 | — | 65.041 |
| Card fraud | TabRivet · 3 | 34.50 | 188.959 | 3.791 | 192.376 | 167.208–263.000 | 0.792 |
| Card fraud | XGBoost · 3 | 230.94 | 3,666.541 | 181.334 | 3,847.875 | 3,469.959–3,938.417 | 12.000 |
| Card fraud | sklearn · 1 | 0.74 | 756.709 | 190.041 | 946.750 | — | 34.917 |
| Forest Cover | TabRivet · 3 | 49.61 | 139.875 | 2.959 | 142.500 | 138.126–228.083 | 0.875 |
| Forest Cover | XGBoost · 3 | 2,331.36 | 6,094.334 | 137.875 | 6,228.042 | 5,528.791–9,967.875 | 30.292 |
| Forest Cover | sklearn · 1 | 3.48 | 394.416 | 116.417 | 510.833 | — | 12.250 |
| Fashion-MNIST | TabRivet · 3 | 461.13 | 624.833 | 5.667 | 630.500 | 585.209–793.709 | 2.667 |
| Fashion-MNIST | XGBoost · 3 | 3,607.91 | 7,072.000 | 145.708 | 7,222.834 | 6,841.042–7,281.125 | 45.375 |
| Fashion-MNIST | sklearn · 1 | 61.79 | 418.458 | 125.167 | 543.625 | — | 14.666 |
| HAR | TabRivet · 3 | 349.66 | 733.917 | 6.250 | 739.667 | 687.667–782.125 | 3.166 |
| HAR | XGBoost · 3 | 1,162.37 | 8,188.750 | 197.292 | 8,382.375 | 7,333.209–12,142.793 | 79.417 |
| HAR | sklearn · 1 | 26.82 | 469.584 | 129.625 | 599.209 | — | 13.333 |
| 20 Newsgroups | TabRivet · 3 | 3,153.01 | 11,253.459 | 10.542 | 11,264.001 | 8,253.458–12,296.500 | 2.625 |
| 20 Newsgroups | XGBoost · 3 | 2,524.32 | 16,422.833 | 454.958 | 16,832.417 | 16,547.000–20,832.291 | 346.417 |
| 20 Newsgroups | sklearn · 1 | 5,624.41 | 3,104.000 | 1,593.167 | 4,697.167 | — | 793.833 |
| IMDb | TabRivet · 3 | 725.68 | 6,853.250 | 3.666 | 6,856.916 | 6,309.375–6,886.833 | 0.958 |
| IMDb | XGBoost · 3 | 194.93 | 4,275.583 | 177.000 | 4,476.208 | 4,100.083–5,354.834 | 42.167 |
| IMDb | sklearn · 1 | 327.72 | 747.250 | 184.709 | 931.959 | — | 28.042 |
| MovieLens 100K | TabRivet · 3 | 192.35 | 1,047.042 | 2.417 | 1,049.083 | 1,034.917–1,067.292 | 0.250 |
| MovieLens 100K | XGBoost · 3 | 412.41 | 6,036.459 | 193.583 | 6,230.042 | 5,899.749–6,703.125 | 34.792 |
| MovieLens 100K | sklearn · 1 | 10.54 | 849.459 | 197.417 | 1,046.876 | — | 39.625 |
| Bike Sharing | TabRivet · 3 | 21.54 | 212.292 | 3.709 | 216.792 | 184.543–243.043 | 0.958 |
| Bike Sharing | XGBoost · 3 | 610.25 | 5,768.667 | 149.250 | 5,909.084 | 5,469.084–6,015.291 | 24.500 |
| Bike Sharing | sklearn · 1 | 0.56 | 914.291 | 250.750 | 1,165.041 | — | 26.500 |
| Housing | TabRivet · 3 | 24.06 | 155.500 | 2.791 | 158.291 | 144.291–166.083 | 0.709 |
| Housing | XGBoost · 3 | 856.96 | 4,940.083 | 136.792 | 5,082.250 | 4,398.417–5,153.542 | 20.834 |
| Housing | sklearn · 1 | 0.59 | 650.042 | 154.791 | 804.833 | — | 15.583 |
| Concrete · random | TabRivet · 3 | 22.10 | 134.584 | 2.667 | 137.043 | 127.042–147.291 | 0.666 |
| Concrete · random | XGBoost · 3 | 104.64 | 2,865.125 | 79.500 | 2,944.542 | 2,894.792–2,998.125 | 8.500 |
| Concrete · random | sklearn · 1 | 0.57 | 920.000 | 182.458 | 1,102.458 | — | 29.250 |
| Concrete · grouped | TabRivet · 3 | 22.10 | 158.125 | 2.833 | 160.875 | 153.208–215.209 | 0.709 |
| Concrete · grouped | XGBoost · 3 | 286.91 | 3,929.000 | 101.458 | 4,059.708 | 3,762.625–4,112.916 | 12.750 |
| Concrete · grouped | sklearn · 1 | 0.57 | 737.500 | 181.042 | 918.542 | — | 28.083 |
| Adult | TabRivet · 3 | 51.72 | 254.791 | 3.709 | 258.374 | 245.833–282.500 | 1.125 |
| Adult | XGBoost · 3 | 521.50 | 5,559.125 | 141.833 | 5,742.292 | 5,700.958–6,040.875 | 27.500 |
| Adult | sklearn · 1 | 1.00 | 1,111.416 | 261.667 | 1,373.083 | — | 82.334 |
| ECG5000 | TabRivet · 3 | 97.64 | 354.209 | 5.750 | 360.626 | 321.167–373.209 | 1.709 |
| ECG5000 | XGBoost · 3 | 245.16 | 6,517.333 | 152.291 | 6,663.791 | 6,499.042–7,382.958 | 25.625 |
| ECG5000 | sklearn · 1 | 5.99 | 849.333 | 283.500 | 1,132.833 | — | 42.875 |
| Energy · heating | TabRivet · 3 | 22.08 | 164.750 | 3.083 | 167.833 | 164.958–275.792 | 0.792 |
| Energy · heating | XGBoost · 3 | 274.15 | 4,365.542 | 117.583 | 4,468.708 | 4,327.958–4,568.375 | 16.083 |
| Energy · heating | sklearn · 1 | 0.57 | 784.666 | 208.792 | 993.458 | — | 30.417 |
| Energy · cooling | TabRivet · 3 | 22.08 | 190.625 | 3.375 | 194.000 | 192.083–214.584 | 0.959 |
| Energy · cooling | XGBoost · 3 | 298.50 | 4,580.542 | 120.834 | 4,691.376 | 4,563.167–4,712.667 | 19.791 |
| Energy · cooling | sklearn · 1 | 0.57 | 2,112.625 | 266.875 | 2,379.500 | — | 24.167 |
| Ames · log price | TabRivet · 3 | 128.73 | 326.708 | 3.750 | 330.749 | 296.375–337.542 | 1.209 |
| Ames · log price | XGBoost · 3 | 350.28 | 3,994.375 | 107.542 | 4,085.541 | 4,002.792–4,164.624 | 18.417 |
| Ames · log price | sklearn · 1 | 2.13 | 584.208 | 229.500 | 813.708 | — | 22.458 |
| MolHIV | TabRivet · 3 | 58.00 | 213.959 | 3.625 | 217.584 | 208.375–222.125 | 0.834 |
| MolHIV | XGBoost · 3 | 297.90 | 3,951.500 | 104.250 | 4,055.750 | 3,128.207–5,567.584 | 11.667 |
| MolHIV | sklearn · 1 | 1.07 | 876.709 | 207.834 | 1,084.543 | — | 31.084 |
| Home Credit | TabRivet · 1 | 124.15 | 505.083 | 7.042 | 512.125 | — | 2.125 |
| Home Credit | XGBoost · 1 | 716.60 | 6,023.875 | 141.125 | 6,165.000 | — | 33.250 |
| Home Credit | sklearn · 1 | 1.99 | 873.459 | 233.500 | 1,106.959 | — | 36.542 |
| Santander | TabRivet · 1 | 130.75 | 426.458 | 6.709 | 433.167 | — | 2.250 |
| Santander | XGBoost · 1 | 940.34 | 6,603.500 | 188.625 | 6,792.125 | — | 35.375 |
| Santander | sklearn · 1 | 2.07 | 1,264.083 | 311.959 | 1,576.042 | — | 38.000 |
| Porto Seguro | TabRivet · 1 | 95.13 | 364.500 | 6.167 | 370.667 | — | 1.542 |
| Porto Seguro | XGBoost · 1 | 430.12 | 5,149.167 | 144.875 | 5,294.042 | — | 30.083 |
| Porto Seguro | sklearn · 1 | 1.63 | 1,047.750 | 316.416 | 1,364.166 | — | 72.458 |
| IEEE-CIS | TabRivet · 1 | 51.86 | 378.625 | 5.542 | 384.167 | — | 1.417 |
| IEEE-CIS | XGBoost · 1 | 775.37 | 6,521.208 | 178.208 | 6,699.416 | — | 51.083 |
| IEEE-CIS | sklearn · 1 | 0.98 | 1,109.959 | 286.417 | 1,396.376 | — | 37.833 |
| Rossmann | TabRivet · 1 | 44.48 | 391.375 | 4.250 | 395.625 | — | 1.250 |
| Rossmann | XGBoost · 1 | 264.12 | 5,746.625 | 129.625 | 5,876.250 | — | 19.167 |
| Rossmann | sklearn · 1 | 0.90 | 830.792 | 549.875 | 1,380.667 | — | 51.750 |
| Olist | TabRivet · 1 | 29.67 | 190.708 | 3.959 | 194.667 | — | 1.083 |
| Olist | XGBoost · 1 | 562.88 | 5,407.583 | 160.083 | 5,567.666 | — | 25.500 |
| Olist | sklearn · 1 | 0.68 | 1,184.625 | 250.375 | 1,435.000 | — | 86.709 |
| Yellow Taxi | TabRivet · 1 | 31.81 | 198.042 | 3.459 | 201.501 | — | 0.834 |
| Yellow Taxi | XGBoost · 1 | 285.52 | 4,725.000 | 107.334 | 4,832.334 | — | 16.333 |
| Yellow Taxi | sklearn · 1 | 0.71 | 663.584 | 159.208 | 822.792 | — | 24.334 |
| RelBench churn | TabRivet · 1 | 19.82 | 225.250 | 4.083 | 229.333 | — | 0.834 |
| RelBench churn | XGBoost · 1 | 239.25 | 4,327.250 | 137.500 | 4,464.750 | — | 27.167 |
| RelBench churn | sklearn · 1 | 0.54 | 641.791 | 200.250 | 842.041 | — | 58.875 |
| CIFAR-10 | TabRivet · 1 | 128.21 | 474.375 | 7.459 | 481.834 | — | 2.458 |
| CIFAR-10 | XGBoost · 1 | 2,781.82 | 11,283.542 | 382.458 | 11,666.000 | — | 114.292 |
| CIFAR-10 | sklearn · 1 | 15.54 | 724.208 | 199.333 | 923.541 | — | 29.000 |
| OGBN-Arxiv | TabRivet · 1 | 100.39 | 433.541 | 4.750 | 438.291 | — | 1.958 |
| OGBN-Arxiv | XGBoost · 1 | 6,944.12 | 17,939.292 | 448.708 | 18,388.000 | — | 136.500 |
| OGBN-Arxiv | sklearn · 1 | 40.66 | 608.167 | 161.667 | 769.834 | — | 17.458 |
| ESC-50 · fold 1 | TabRivet · 1 | 138.94 | 313.459 | 7.209 | 320.668 | — | 1.959 |
| ESC-50 · fold 1 | XGBoost · 1 | 5,756.37 | 27,995.000 | 670.250 | 28,665.250 | — | 287.417 |
| ESC-50 · fold 1 | sklearn · 1 | 75.70 | 635.834 | 188.584 | 824.418 | — | 17.000 |
| ESC-50 · fold 2 | TabRivet · 1 | 138.95 | 290.042 | 4.625 | 294.667 | — | 1.833 |
| ESC-50 · fold 2 | XGBoost · 1 | 6,714.45 | 32,368.083 | 604.875 | 32,972.958 | — | 303.916 |
| ESC-50 · fold 2 | sklearn · 1 | 75.70 | 670.916 | 187.292 | 858.208 | — | 18.541 |
| ESC-50 · fold 3 | TabRivet · 1 | 138.97 | 294.250 | 4.709 | 298.959 | — | 1.959 |
| ESC-50 · fold 3 | XGBoost · 1 | 9,027.75 | 39,076.667 | 832.625 | 39,909.292 | — | 373.084 |
| ESC-50 · fold 3 | sklearn · 1 | 75.70 | 624.791 | 160.333 | 785.124 | — | 18.625 |
| ESC-50 · fold 4 | TabRivet · 1 | 138.96 | 218.292 | 3.750 | 222.042 | — | 1.416 |
| ESC-50 · fold 4 | XGBoost · 1 | 6,409.26 | 20,058.333 | 501.667 | 20,560.000 | — | 200.542 |
| ESC-50 · fold 4 | sklearn · 1 | 75.70 | 488.250 | 135.000 | 623.250 | — | 17.875 |
| ESC-50 · fold 5 | TabRivet · 1 | 138.95 | 264.083 | 4.042 | 268.125 | — | 1.667 |
| ESC-50 · fold 5 | XGBoost · 1 | 8,291.68 | 30,936.792 | 781.542 | 31,718.334 | — | 306.334 |
| ESC-50 · fold 5 | sklearn · 1 | 75.70 | 423.583 | 113.667 | 537.250 | — | 14.000 |

[Pass history](trends.md) · [Rebuild from numbered reports](README.md#generate-and-verify-a-report)
