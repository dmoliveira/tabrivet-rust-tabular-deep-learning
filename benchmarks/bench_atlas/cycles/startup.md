# Model loading and the first prediction

In [pass 006](006.md), TabRivet took less time to load and score one row on **33 of 34** main splits against XGBoost and **29** against sklearn. For warm one-row p95 the counts were **34** and **34**.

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
| [005](005.md) | XGBoost | 32 | 33 | 34 | 33 | 33 | 34 | IMDb |
| [005](005.md) | sklearn | 1 | 29 | 34 | 30 | — | 34 | Fashion-MNIST, HAR, 20 Newsgroups, IMDb |
| [006](006.md) | XGBoost | 32 | 33 | 34 | 33 | 33 | 34 | IMDb |
| [006](006.md) | sklearn | 1 | 29 | 34 | 29 | — | 34 | Fashion-MNIST, HAR, 20 Newsgroups, IMDb, MovieLens 100K |

## IMDb · sparse classification

In **18 of 18** matching IMDb seed comparisons, TabRivet scored the first row faster than XGBoost but spent longer on load + first. The same three seeds recur in each pass. In pass 006, the median TabRivet file was 743,096 bytes and the XGBoost file was 199,610 bytes. Median load times were 3.212 and 2.233 ms respectively. These clocks do not separate disk reads from decoding and setup.

![IMDb median load plus first call and warm one-row p95 in microseconds, on separate scales](startup.svg)

## What the workers time

* [TabRivet](../../native/bench_atlas/native.rs) checks the input layout and loads the SafeTensors model, including its saved mappings. The sparse text fits store column IDs as strings.
* [XGBoost](../../native/bench_atlas/tree.rs) loads the shared library and UBJ model and sets the CPU and thread count. Each prediction builds a fresh DMatrix.
* [sklearn](../linear.py) imports Python libraries and constructs the estimator before the load timer. The NPZ file contains coefficients and intercepts. Predictions include the Python call.

File sizes cover these artifacts only. All workers read prepared features. The [first call](../../native/bench_atlas/common.rs) scores the first probe row once. Warm p95 uses 512 rotating calls after 64 warm-ups. These clocks describe the measured paths on a shared host. Compare [quality, fit time and memory](engines.md) alongside latency.

## Pass 006 · file and latency by split

Times in µs. Each column shows its own median across fits, so load + first can differ from the sum of the two medians. The range gives the lowest and highest per-fit totals. The [scale screen](../scale.md) uses one seed. Ramps and follow-ups are excluded.

| Split | Engine · n | File KiB | Load | First | Load + first | Total range | Warm p95 |
|---|---|---:|---:|---:|---:|---:|---:|
| Cancer | TabRivet · 3 | 34.85 | 140.500 | 2.458 | 142.958 | 131.750–146.167 | 0.500 |
| Cancer | XGBoost · 3 | 108.30 | 2,361.834 | 73.083 | 2,434.917 | 2,296.083–2,709.959 | 7.875 |
| Cancer | sklearn · 1 | 0.74 | 436.875 | 126.792 | 563.667 | — | 13.875 |
| Bank | TabRivet · 3 | 37.38 | 177.875 | 3.333 | 181.500 | 172.832–187.208 | 0.750 |
| Bank | XGBoost · 3 | 369.13 | 3,465.792 | 97.833 | 3,563.625 | 3,358.459–3,948.667 | 11.000 |
| Bank | sklearn · 1 | 0.79 | 551.916 | 158.666 | 710.582 | — | 17.250 |
| Card fraud | TabRivet · 3 | 34.50 | 188.375 | 3.542 | 191.667 | 178.875–202.458 | 0.833 |
| Card fraud | XGBoost · 3 | 230.94 | 4,234.708 | 100.709 | 4,335.417 | 3,552.250–4,401.041 | 16.750 |
| Card fraud | sklearn · 1 | 0.74 | 769.708 | 369.000 | 1,138.708 | — | 63.500 |
| Forest Cover | TabRivet · 3 | 49.61 | 210.333 | 3.208 | 214.583 | 158.792–249.625 | 1.000 |
| Forest Cover | XGBoost · 3 | 2,331.36 | 7,746.542 | 178.166 | 7,924.708 | 6,649.625–8,626.750 | 42.583 |
| Forest Cover | sklearn · 1 | 3.48 | 524.959 | 147.084 | 672.043 | — | 16.625 |
| Fashion-MNIST | TabRivet · 3 | 461.13 | 1,056.000 | 7.750 | 1,063.709 | 949.000–1,365.208 | 4.459 |
| Fashion-MNIST | XGBoost · 3 | 3,607.91 | 12,452.250 | 278.041 | 12,730.291 | 10,941.042–14,120.625 | 131.833 |
| Fashion-MNIST | sklearn · 1 | 61.79 | 572.416 | 164.667 | 737.083 | — | 23.625 |
| HAR | TabRivet · 3 | 349.66 | 686.041 | 5.333 | 691.333 | 690.666–709.875 | 2.875 |
| HAR | XGBoost · 3 | 1,162.37 | 6,493.208 | 152.875 | 6,646.083 | 6,558.750–7,730.958 | 47.541 |
| HAR | sklearn · 1 | 26.82 | 519.000 | 151.917 | 670.917 | — | 18.500 |
| 20 Newsgroups | TabRivet · 3 | 3,153.01 | 6,289.209 | 6.875 | 6,296.084 | 6,174.166–6,319.708 | 1.583 |
| 20 Newsgroups | XGBoost · 3 | 2,524.32 | 10,761.167 | 291.667 | 11,064.334 | 10,895.125–11,159.667 | 128.000 |
| 20 Newsgroups | sklearn · 1 | 5,624.41 | 1,841.083 | 1,121.375 | 2,962.458 | — | 444.250 |
| IMDb | TabRivet · 3 | 725.68 | 3,212.042 | 4.500 | 3,220.125 | 3,193.333–3,550.875 | 0.292 |
| IMDb | XGBoost · 3 | 194.93 | 2,233.375 | 95.041 | 2,318.625 | 2,294.083–2,887.625 | 19.375 |
| IMDb | sklearn · 1 | 327.72 | 649.333 | 153.375 | 802.708 | — | 20.834 |
| MovieLens 100K | TabRivet · 3 | 192.35 | 632.625 | 1.833 | 634.250 | 573.167–661.500 | 0.125 |
| MovieLens 100K | XGBoost · 3 | 412.41 | 2,981.250 | 121.375 | 3,111.708 | 3,043.541–3,512.083 | 15.750 |
| MovieLens 100K | sklearn · 1 | 10.54 | 427.000 | 160.375 | 587.375 | — | 15.708 |
| Bike Sharing | TabRivet · 3 | 21.54 | 157.584 | 2.792 | 160.376 | 134.750–273.042 | 0.625 |
| Bike Sharing | XGBoost · 3 | 610.25 | 3,910.125 | 119.875 | 4,030.000 | 3,936.667–4,651.833 | 16.292 |
| Bike Sharing | sklearn · 1 | 0.56 | 587.458 | 150.667 | 738.125 | — | 16.209 |
| Housing | TabRivet · 3 | 24.06 | 140.542 | 2.584 | 143.126 | 133.958–187.500 | 0.583 |
| Housing | XGBoost · 3 | 856.96 | 4,804.041 | 106.541 | 4,910.582 | 4,381.708–4,957.917 | 15.750 |
| Housing | sklearn · 1 | 0.59 | 633.875 | 152.833 | 786.708 | — | 19.208 |
| Concrete · random | TabRivet · 3 | 22.10 | 87.125 | 1.792 | 88.917 | 75.876–141.958 | 0.417 |
| Concrete · random | XGBoost · 3 | 104.64 | 2,046.917 | 62.875 | 2,109.792 | 2,070.291–2,127.416 | 6.208 |
| Concrete · random | sklearn · 1 | 0.57 | 476.333 | 129.042 | 605.375 | — | 11.125 |
| Concrete · grouped | TabRivet · 3 | 22.10 | 95.375 | 1.958 | 97.333 | 95.333–113.001 | 0.417 |
| Concrete · grouped | XGBoost · 3 | 286.91 | 2,332.292 | 70.167 | 2,402.459 | 2,380.417–2,765.749 | 7.708 |
| Concrete · grouped | sklearn · 1 | 0.57 | 502.875 | 138.875 | 641.750 | — | 12.167 |
| Adult | TabRivet · 3 | 51.72 | 142.625 | 2.542 | 145.167 | 135.250–148.124 | 0.500 |
| Adult | XGBoost · 3 | 521.50 | 2,661.625 | 77.541 | 2,739.000 | 2,652.624–3,062.000 | 11.542 |
| Adult | sklearn · 1 | 1.00 | 415.041 | 126.875 | 541.916 | — | 15.667 |
| ECG5000 | TabRivet · 3 | 97.64 | 191.708 | 3.209 | 194.750 | 191.250–334.708 | 0.958 |
| ECG5000 | XGBoost · 3 | 245.16 | 2,992.000 | 81.417 | 3,168.792 | 2,719.082–3,219.125 | 10.958 |
| ECG5000 | sklearn · 1 | 5.99 | 723.625 | 147.458 | 871.083 | — | 18.834 |
| Energy · heating | TabRivet · 3 | 22.08 | 142.041 | 2.875 | 145.041 | 136.124–162.292 | 0.625 |
| Energy · heating | XGBoost · 3 | 274.15 | 3,705.583 | 111.792 | 3,840.791 | 3,758.333–4,119.416 | 14.292 |
| Energy · heating | sklearn · 1 | 0.57 | 663.792 | 214.709 | 878.501 | — | 24.166 |
| Energy · cooling | TabRivet · 3 | 22.08 | 91.209 | 1.833 | 93.000 | 91.791–93.707 | 0.417 |
| Energy · cooling | XGBoost · 3 | 298.50 | 2,375.792 | 65.667 | 2,439.542 | 2,348.167–2,643.376 | 7.250 |
| Energy · cooling | sklearn · 1 | 0.57 | 590.417 | 155.208 | 745.625 | — | 16.458 |
| Ames · log price | TabRivet · 3 | 128.73 | 251.792 | 2.750 | 254.542 | 230.917–318.542 | 0.833 |
| Ames · log price | XGBoost · 3 | 350.28 | 2,861.792 | 74.458 | 2,936.250 | 2,652.500–3,022.042 | 12.500 |
| Ames · log price | sklearn · 1 | 2.13 | 631.708 | 167.333 | 799.041 | — | 16.833 |
| MolHIV | TabRivet · 3 | 58.00 | 171.167 | 2.750 | 173.667 | 167.208–189.874 | 0.667 |
| MolHIV | XGBoost · 3 | 297.90 | 2,865.916 | 83.458 | 2,937.500 | 2,791.250–3,259.875 | 11.000 |
| MolHIV | sklearn · 1 | 1.07 | 640.666 | 200.000 | 840.666 | — | 24.667 |
| Home Credit | TabRivet · 1 | 124.15 | 357.667 | 4.667 | 362.334 | — | 1.208 |
| Home Credit | XGBoost · 1 | 716.60 | 4,264.791 | 156.458 | 4,421.249 | — | 19.292 |
| Home Credit | sklearn · 1 | 1.99 | 500.750 | 138.834 | 639.584 | — | 16.292 |
| Santander | TabRivet · 1 | 130.75 | 243.042 | 2.750 | 245.792 | — | 0.958 |
| Santander | XGBoost · 1 | 940.34 | 3,340.542 | 82.833 | 3,423.375 | — | 13.833 |
| Santander | sklearn · 1 | 2.07 | 468.458 | 130.041 | 598.499 | — | 19.334 |
| Porto Seguro | TabRivet · 1 | 95.13 | 327.542 | 4.167 | 331.709 | — | 1.167 |
| Porto Seguro | XGBoost · 1 | 430.12 | 3,749.958 | 104.625 | 3,854.583 | — | 18.458 |
| Porto Seguro | sklearn · 1 | 1.63 | 434.291 | 142.791 | 577.082 | — | 13.125 |
| IEEE-CIS | TabRivet · 1 | 51.86 | 245.166 | 4.333 | 249.499 | — | 1.084 |
| IEEE-CIS | XGBoost · 1 | 775.37 | 5,636.708 | 158.791 | 5,795.499 | — | 37.625 |
| IEEE-CIS | sklearn · 1 | 0.98 | 702.000 | 187.375 | 889.375 | — | 60.750 |
| Rossmann | TabRivet · 1 | 44.48 | 267.625 | 3.625 | 271.250 | — | 0.875 |
| Rossmann | XGBoost · 1 | 264.12 | 4,594.125 | 132.958 | 4,727.083 | — | 14.166 |
| Rossmann | sklearn · 1 | 0.90 | 781.458 | 178.333 | 959.791 | — | 17.583 |
| Olist | TabRivet · 1 | 29.67 | 169.500 | 3.292 | 172.792 | — | 0.709 |
| Olist | XGBoost · 1 | 562.88 | 4,550.833 | 128.875 | 4,679.708 | — | 16.667 |
| Olist | sklearn · 1 | 0.68 | 871.708 | 192.458 | 1,064.166 | — | 39.708 |
| Yellow Taxi | TabRivet · 1 | 31.81 | 279.166 | 3.584 | 282.750 | — | 0.834 |
| Yellow Taxi | XGBoost · 1 | 285.52 | 3,294.958 | 91.500 | 3,386.458 | — | 11.166 |
| Yellow Taxi | sklearn · 1 | 0.71 | 415.500 | 120.791 | 536.291 | — | 11.250 |
| RelBench churn | TabRivet · 1 | 19.82 | 115.916 | 2.583 | 118.499 | — | 0.542 |
| RelBench churn | XGBoost · 1 | 239.25 | 2,701.625 | 72.417 | 2,774.042 | — | 8.709 |
| RelBench churn | sklearn · 1 | 0.54 | 546.792 | 145.583 | 692.375 | — | 14.625 |
| CIFAR-10 | TabRivet · 1 | 128.21 | 326.500 | 4.625 | 331.125 | — | 1.500 |
| CIFAR-10 | XGBoost · 1 | 2,781.82 | 7,947.459 | 259.917 | 8,207.376 | — | 42.500 |
| CIFAR-10 | sklearn · 1 | 15.54 | 565.750 | 151.417 | 717.167 | — | 18.375 |
| OGBN-Arxiv | TabRivet · 1 | 100.39 | 254.583 | 4.708 | 259.291 | — | 1.708 |
| OGBN-Arxiv | XGBoost · 1 | 6,944.12 | 11,951.458 | 247.292 | 12,198.750 | — | 70.250 |
| OGBN-Arxiv | sklearn · 1 | 40.66 | 411.333 | 122.208 | 533.541 | — | 15.041 |
| ESC-50 · fold 1 | TabRivet · 1 | 138.94 | 197.583 | 3.083 | 200.666 | — | 1.417 |
| ESC-50 · fold 1 | XGBoost · 1 | 5,756.37 | 18,306.459 | 467.792 | 18,774.251 | — | 182.750 |
| ESC-50 · fold 1 | sklearn · 1 | 75.70 | 411.875 | 118.166 | 530.041 | — | 15.333 |
| ESC-50 · fold 2 | TabRivet · 1 | 138.95 | 186.875 | 5.750 | 192.625 | — | 1.541 |
| ESC-50 · fold 2 | XGBoost · 1 | 6,714.45 | 21,969.250 | 436.875 | 22,406.125 | — | 203.750 |
| ESC-50 · fold 2 | sklearn · 1 | 75.70 | 391.166 | 124.791 | 515.957 | — | 15.083 |
| ESC-50 · fold 3 | TabRivet · 1 | 138.97 | 204.417 | 3.583 | 208.000 | — | 1.375 |
| ESC-50 · fold 3 | XGBoost · 1 | 9,027.75 | 31,089.792 | 812.000 | 31,901.792 | — | 284.250 |
| ESC-50 · fold 3 | sklearn · 1 | 75.70 | 434.125 | 124.459 | 558.584 | — | 15.125 |
| ESC-50 · fold 4 | TabRivet · 1 | 138.96 | 197.000 | 3.250 | 200.250 | — | 1.334 |
| ESC-50 · fold 4 | XGBoost · 1 | 6,409.26 | 22,780.625 | 564.709 | 23,345.334 | — | 194.916 |
| ESC-50 · fold 4 | sklearn · 1 | 75.70 | 405.250 | 112.250 | 517.500 | — | 15.875 |
| ESC-50 · fold 5 | TabRivet · 1 | 138.95 | 190.208 | 3.208 | 193.416 | — | 1.375 |
| ESC-50 · fold 5 | XGBoost · 1 | 8,291.68 | 28,900.875 | 769.125 | 29,670.000 | — | 271.792 |
| ESC-50 · fold 5 | sklearn · 1 | 75.70 | 441.459 | 129.084 | 570.543 | — | 14.250 |

[Pass history](trends.md) · [Rebuild from numbered reports](README.md#generate-and-verify-a-report)
