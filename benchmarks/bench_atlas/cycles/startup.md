# Model loading and the first prediction

In [pass 005](005.md), TabRivet took less time to load and score one row on **33 of 34** main splits against XGBoost and **30** against sklearn. For warm one-row p95 the counts were **34** and **34**.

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

## IMDb · sparse classification

In **15 of 15** matching IMDb seed comparisons, TabRivet scored the first row faster than XGBoost but spent longer on load + first. The same three seeds recur in each pass. In pass 005, the median TabRivet file was 743,096 bytes and the XGBoost file was 199,610 bytes. Median load times were 7.315 and 4.398 ms respectively. These clocks do not separate disk reads from decoding and setup.

![IMDb median load plus first call and warm one-row p95 in microseconds, on separate scales](startup.svg)

## What the workers time

* [TabRivet](../../native/bench_atlas/native.rs) checks the input layout and loads the SafeTensors model, including its saved mappings. The sparse text fits store column IDs as strings.
* [XGBoost](../../native/bench_atlas/tree.rs) loads the shared library and UBJ model and sets the CPU and thread count. Each prediction builds a fresh DMatrix.
* [sklearn](../linear.py) imports Python libraries and constructs the estimator before the load timer. The NPZ file contains coefficients and intercepts. Predictions include the Python call.

File sizes cover these artifacts only. All workers read prepared features. The [first call](../../native/bench_atlas/common.rs) scores the first probe row once. Warm p95 uses 512 rotating calls after 64 warm-ups. These clocks describe the measured paths on a shared host. Compare [quality, fit time and memory](engines.md) alongside latency.

## Pass 005 · file and latency by split

Times in µs. Each column shows its own median across fits, so load + first can differ from the sum of the two medians. The range gives the lowest and highest per-fit totals. The [scale screen](../scale.md) uses one seed. Ramps and follow-ups are excluded.

| Split | Engine · n | File KiB | Load | First | Load + first | Total range | Warm p95 |
|---|---|---:|---:|---:|---:|---:|---:|
| Cancer | TabRivet · 3 | 34.85 | 200.834 | 3.542 | 205.293 | 201.666–220.876 | 0.959 |
| Cancer | XGBoost · 3 | 108.30 | 4,861.084 | 136.459 | 4,997.543 | 4,019.834–5,083.375 | 21.125 |
| Cancer | sklearn · 1 | 0.74 | 757.917 | 208.208 | 966.125 | — | 33.583 |
| Bank | TabRivet · 3 | 37.38 | 148.042 | 2.500 | 150.542 | 147.875–158.042 | 0.666 |
| Bank | XGBoost · 3 | 369.13 | 2,787.875 | 78.792 | 2,862.875 | 2,709.125–2,994.167 | 9.875 |
| Bank | sklearn · 1 | 0.79 | 501.542 | 141.750 | 643.292 | — | 17.084 |
| Card fraud | TabRivet · 3 | 34.50 | 165.083 | 3.292 | 168.375 | 166.251–190.667 | 0.750 |
| Card fraud | XGBoost · 3 | 230.94 | 3,140.833 | 85.667 | 3,233.499 | 3,039.500–3,236.001 | 10.917 |
| Card fraud | sklearn · 1 | 0.74 | 495.042 | 138.583 | 633.625 | — | 15.416 |
| Forest Cover | TabRivet · 3 | 49.61 | 194.125 | 3.500 | 197.625 | 163.458–202.875 | 1.000 |
| Forest Cover | XGBoost · 3 | 2,331.36 | 8,183.791 | 189.375 | 8,373.166 | 6,996.209–10,553.666 | 51.583 |
| Forest Cover | sklearn · 1 | 3.48 | 613.041 | 163.417 | 776.458 | — | 19.500 |
| Fashion-MNIST | TabRivet · 3 | 461.13 | 1,056.125 | 8.416 | 1,064.541 | 1,055.459–1,516.291 | 5.042 |
| Fashion-MNIST | XGBoost · 3 | 3,607.91 | 11,590.875 | 249.459 | 11,840.334 | 8,252.208–12,737.626 | 88.084 |
| Fashion-MNIST | sklearn · 1 | 61.79 | 481.500 | 120.459 | 601.959 | — | 14.291 |
| HAR | TabRivet · 3 | 349.66 | 965.292 | 6.625 | 971.917 | 832.167–1,001.292 | 3.791 |
| HAR | XGBoost · 3 | 1,162.37 | 10,329.208 | 210.792 | 10,534.500 | 8,655.084–10,703.000 | 90.875 |
| HAR | sklearn · 1 | 26.82 | 653.791 | 177.333 | 831.124 | — | 23.875 |
| 20 Newsgroups | TabRivet · 3 | 3,153.01 | 6,046.625 | 4.833 | 6,052.792 | 5,691.916–6,255.250 | 1.417 |
| 20 Newsgroups | XGBoost · 3 | 2,524.32 | 8,821.125 | 262.250 | 9,073.625 | 8,994.291–9,897.083 | 82.542 |
| 20 Newsgroups | sklearn · 1 | 5,624.41 | 1,630.292 | 955.792 | 2,586.084 | — | 462.667 |
| IMDb | TabRivet · 3 | 725.68 | 7,315.292 | 4.250 | 7,347.209 | 6,414.750–7,379.292 | 1.667 |
| IMDb | XGBoost · 3 | 194.93 | 4,397.917 | 207.334 | 4,556.167 | 4,324.168–5,201.458 | 37.583 |
| IMDb | sklearn · 1 | 327.72 | 1,170.541 | 265.833 | 1,436.374 | — | 36.959 |
| MovieLens 100K | TabRivet · 3 | 192.35 | 1,233.916 | 2.333 | 1,236.249 | 1,229.500–1,263.083 | 0.250 |
| MovieLens 100K | XGBoost · 3 | 412.41 | 5,733.166 | 186.875 | 5,920.041 | 5,749.416–6,084.916 | 30.041 |
| MovieLens 100K | sklearn · 1 | 10.54 | 1,038.292 | 330.167 | 1,368.459 | — | 50.167 |
| Bike Sharing | TabRivet · 3 | 21.54 | 110.542 | 2.250 | 112.792 | 104.834–114.209 | 0.583 |
| Bike Sharing | XGBoost · 3 | 610.25 | 3,073.083 | 92.208 | 3,165.291 | 3,076.833–3,612.958 | 11.375 |
| Bike Sharing | sklearn · 1 | 0.56 | 572.584 | 149.000 | 721.584 | — | 14.250 |
| Housing | TabRivet · 3 | 24.06 | 265.375 | 4.542 | 270.333 | 206.376–294.750 | 1.000 |
| Housing | XGBoost · 3 | 856.96 | 6,986.375 | 310.875 | 7,385.167 | 6,609.791–7,389.583 | 27.541 |
| Housing | sklearn · 1 | 0.59 | 910.542 | 339.333 | 1,249.875 | — | 63.292 |
| Concrete · random | TabRivet · 3 | 22.10 | 185.208 | 3.500 | 189.542 | 179.834–202.917 | 0.875 |
| Concrete · random | XGBoost · 3 | 104.64 | 4,089.375 | 112.417 | 4,203.250 | 3,565.958–4,515.542 | 12.667 |
| Concrete · random | sklearn · 1 | 0.57 | 1,065.958 | 363.209 | 1,429.167 | — | 26.917 |
| Concrete · grouped | TabRivet · 3 | 22.10 | 299.166 | 4.292 | 303.458 | 176.875–1,576.625 | 0.958 |
| Concrete · grouped | XGBoost · 3 | 286.91 | 6,832.959 | 126.208 | 6,959.167 | 4,166.459–20,306.041 | 38.875 |
| Concrete · grouped | sklearn · 1 | 0.57 | 1,085.125 | 279.292 | 1,364.417 | — | 28.917 |
| Adult | TabRivet · 3 | 51.72 | 289.417 | 4.541 | 293.583 | 292.334–301.999 | 1.125 |
| Adult | XGBoost · 3 | 521.50 | 5,036.542 | 128.958 | 5,165.500 | 5,045.208–5,207.000 | 24.375 |
| Adult | sklearn · 1 | 1.00 | 789.375 | 229.750 | 1,019.125 | — | 33.125 |
| ECG5000 | TabRivet · 3 | 97.64 | 329.125 | 4.708 | 333.833 | 331.166–362.583 | 2.041 |
| ECG5000 | XGBoost · 3 | 245.16 | 4,882.125 | 150.917 | 5,033.042 | 4,885.625–5,543.543 | 25.958 |
| ECG5000 | sklearn · 1 | 5.99 | 704.625 | 229.375 | 934.000 | — | 32.458 |
| Energy · heating | TabRivet · 3 | 22.08 | 190.875 | 3.208 | 194.417 | 174.417–298.708 | 0.959 |
| Energy · heating | XGBoost · 3 | 274.15 | 4,628.458 | 141.875 | 4,770.333 | 4,407.417–5,540.750 | 16.042 |
| Energy · heating | sklearn · 1 | 0.57 | 778.583 | 211.958 | 990.541 | — | 28.292 |
| Energy · cooling | TabRivet · 3 | 22.08 | 275.083 | 5.416 | 280.499 | 244.292–358.833 | 1.000 |
| Energy · cooling | XGBoost · 3 | 298.50 | 27,414.500 | 273.208 | 27,687.708 | 13,344.875–33,339.625 | 100.166 |
| Energy · cooling | sklearn · 1 | 0.57 | 1,062.292 | 281.209 | 1,343.501 | — | 29.458 |
| Ames · log price | TabRivet · 3 | 128.73 | 503.167 | 5.708 | 509.542 | 422.541–576.458 | 1.833 |
| Ames · log price | XGBoost · 3 | 350.28 | 6,128.584 | 173.958 | 6,302.542 | 5,473.499–7,493.584 | 26.167 |
| Ames · log price | sklearn · 1 | 2.13 | 1,312.083 | 343.542 | 1,655.625 | — | 28.083 |
| MolHIV | TabRivet · 3 | 58.00 | 220.750 | 3.750 | 224.708 | 217.374–227.917 | 0.917 |
| MolHIV | XGBoost · 3 | 297.90 | 3,584.625 | 99.125 | 3,690.042 | 3,613.333–4,230.208 | 13.209 |
| MolHIV | sklearn · 1 | 1.07 | 583.583 | 165.917 | 749.500 | — | 18.292 |
| Home Credit | TabRivet · 1 | 124.15 | 575.750 | 6.042 | 581.792 | — | 1.375 |
| Home Credit | XGBoost · 1 | 716.60 | 5,226.292 | 181.875 | 5,408.167 | — | 20.125 |
| Home Credit | sklearn · 1 | 1.99 | 601.292 | 193.000 | 794.292 | — | 22.375 |
| Santander | TabRivet · 1 | 130.75 | 281.167 | 4.083 | 285.250 | — | 1.209 |
| Santander | XGBoost · 1 | 940.34 | 4,389.584 | 104.959 | 4,494.543 | — | 18.459 |
| Santander | sklearn · 1 | 2.07 | 440.875 | 134.459 | 575.334 | — | 14.250 |
| Porto Seguro | TabRivet · 1 | 95.13 | 378.708 | 4.417 | 383.125 | — | 1.334 |
| Porto Seguro | XGBoost · 1 | 430.12 | 4,060.250 | 92.958 | 4,153.208 | — | 15.625 |
| Porto Seguro | sklearn · 1 | 1.63 | 492.167 | 147.875 | 640.042 | — | 16.042 |
| IEEE-CIS | TabRivet · 1 | 51.86 | 213.584 | 4.417 | 218.001 | — | 0.875 |
| IEEE-CIS | XGBoost · 1 | 775.37 | 4,655.083 | 101.625 | 4,756.708 | — | 17.625 |
| IEEE-CIS | sklearn · 1 | 0.98 | 625.125 | 204.250 | 829.375 | — | 32.250 |
| Rossmann | TabRivet · 1 | 44.48 | 221.458 | 3.083 | 224.541 | — | 0.792 |
| Rossmann | XGBoost · 1 | 264.12 | 3,637.542 | 113.500 | 3,751.042 | — | 13.042 |
| Rossmann | sklearn · 1 | 0.90 | 862.500 | 212.625 | 1,075.125 | — | 19.208 |
| Olist | TabRivet · 1 | 29.67 | 157.667 | 3.708 | 161.375 | — | 0.667 |
| Olist | XGBoost · 1 | 562.88 | 3,733.125 | 106.625 | 3,839.750 | — | 13.708 |
| Olist | sklearn · 1 | 0.68 | 638.375 | 193.667 | 832.042 | — | 18.625 |
| Yellow Taxi | TabRivet · 1 | 31.81 | 285.542 | 4.458 | 290.000 | — | 1.000 |
| Yellow Taxi | XGBoost · 1 | 285.52 | 6,077.000 | 150.833 | 6,227.833 | — | 44.083 |
| Yellow Taxi | sklearn · 1 | 0.71 | 853.750 | 243.666 | 1,097.416 | — | 33.042 |
| RelBench churn | TabRivet · 1 | 19.82 | 98.958 | 2.291 | 101.249 | — | 0.541 |
| RelBench churn | XGBoost · 1 | 239.25 | 2,661.667 | 69.125 | 2,730.792 | — | 6.709 |
| RelBench churn | sklearn · 1 | 0.54 | 459.625 | 124.458 | 584.083 | — | 12.208 |
| CIFAR-10 | TabRivet · 1 | 128.21 | 396.667 | 6.041 | 402.708 | — | 2.042 |
| CIFAR-10 | XGBoost · 1 | 2,781.82 | 8,779.333 | 192.958 | 8,972.291 | — | 48.250 |
| CIFAR-10 | sklearn · 1 | 15.54 | 616.417 | 176.375 | 792.792 | — | 22.666 |
| OGBN-Arxiv | TabRivet · 1 | 100.39 | 539.625 | 7.917 | 547.542 | — | 3.000 |
| OGBN-Arxiv | XGBoost · 1 | 6,944.12 | 20,725.583 | 493.500 | 21,219.083 | — | 295.875 |
| OGBN-Arxiv | sklearn · 1 | 40.66 | 985.666 | 206.625 | 1,192.291 | — | 55.917 |
| ESC-50 · fold 1 | TabRivet · 1 | 138.94 | 208.500 | 3.334 | 211.834 | — | 1.458 |
| ESC-50 · fold 1 | XGBoost · 1 | 5,756.37 | 19,294.750 | 426.833 | 19,721.583 | — | 181.666 |
| ESC-50 · fold 1 | sklearn · 1 | 75.70 | 427.666 | 126.000 | 553.666 | — | 15.625 |
| ESC-50 · fold 2 | TabRivet · 1 | 138.95 | 210.959 | 3.000 | 213.959 | — | 1.708 |
| ESC-50 · fold 2 | XGBoost · 1 | 6,714.45 | 22,501.708 | 440.041 | 22,941.749 | — | 200.750 |
| ESC-50 · fold 2 | sklearn · 1 | 75.70 | 721.458 | 193.666 | 915.124 | — | 21.917 |
| ESC-50 · fold 3 | TabRivet · 1 | 138.97 | 217.000 | 3.625 | 220.625 | — | 1.375 |
| ESC-50 · fold 3 | XGBoost · 1 | 9,027.75 | 30,966.500 | 670.208 | 31,636.708 | — | 297.833 |
| ESC-50 · fold 3 | sklearn · 1 | 75.70 | 461.833 | 130.667 | 592.500 | — | 14.875 |
| ESC-50 · fold 4 | TabRivet · 1 | 138.96 | 199.166 | 3.084 | 202.250 | — | 1.583 |
| ESC-50 · fold 4 | XGBoost · 1 | 6,409.26 | 19,714.000 | 435.542 | 20,149.542 | — | 195.958 |
| ESC-50 · fold 4 | sklearn · 1 | 75.70 | 438.416 | 117.083 | 555.499 | — | 15.583 |
| ESC-50 · fold 5 | TabRivet · 1 | 138.95 | 404.334 | 6.916 | 411.250 | — | 3.042 |
| ESC-50 · fold 5 | XGBoost · 1 | 8,291.68 | 64,055.375 | 1,396.167 | 65,451.542 | — | 760.334 |
| ESC-50 · fold 5 | sklearn · 1 | 75.70 | 2,381.375 | 301.833 | 2,683.208 | — | 228.708 |

[Pass history](trends.md) · [Rebuild from numbered reports](README.md#generate-and-verify-a-report)
