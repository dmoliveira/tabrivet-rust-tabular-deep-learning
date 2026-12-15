<!-- ANCHOR: iris -->
**Inputs:** 4 numeric + 0 categorical → **8 fitted channels**.

| Split | Rows | Missing | Label counts · ID 0 first |
| --- | ---: | ---: | --- |
| Train | 90 | 0 | 30 / 30 / 30 |
| Validation | 30 | 0 | 10 / 10 / 10 |
| Test | 30 | 0 | 10 / 10 / 10 |

[`multiclass.toml`](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/iris/multiclass.toml) · `species` · trained **0.561 s · 9.81 MiB** · best epoch **21** of 29 completed.

| Log loss ↓ | Class prior | TabRivet | Accuracy ↑ | Macro F1 ↑ |
| --- | ---: | ---: | ---: | ---: |
| Validation | 1.09861 | **0.10076** | 96.67% | 0.9666 |
| Test | 1.09861 | **0.13352** | 93.33% | 0.9327 |

[`binary.toml`](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/iris/binary.toml) · `virginica` · trained **0.425 s · 9.25 MiB** · best epoch **14** of 22 completed.

| Log loss ↓ | Class prior | TabRivet | Accuracy ↑ | Macro F1 ↑ |
| --- | ---: | ---: | ---: | ---: |
| Validation | 0.63651 | **0.09979** | 96.67% | 0.9634 |
| Test | 0.63651 | **0.15527** | 93.33% | 0.9282 |

<details>
<summary>Settings, evaluation time and peak RAM</summary>

**multiclass.toml** · seed 42 · width 32 · blocks 1 · batch 16 · shuffle batches 4 · learning rate 0.005 · epoch limit 50 · patience 8 · CPU threads 1.

| Process | Wall ms ↓ | Peak MiB ↓ |
| --- | ---: | ---: |
| Validation · reference | 5.11 | 8.11 |
| Validation · evaluate | 4.89 | 7.98 |
| Test · reference | 5.43 | 8.09 |
| Test · evaluate | 4.85 | 7.98 |

**binary.toml** · seed 42 · width 32 · blocks 1 · batch 16 · shuffle batches 4 · learning rate 0.005 · epoch limit 50 · patience 8 · CPU threads 1.

| Process | Wall ms ↓ | Peak MiB ↓ |
| --- | ---: | ---: |
| Validation · reference | 4.06 | 8.03 |
| Validation · evaluate | 4.38 | 7.97 |
| Test · reference | 3.41 | 8.06 |
| Test · evaluate | 3.48 | 8.02 |

`cargo xtask atlas --archive --only iris`

</details>
<!-- ANCHOR_END: iris -->

<!-- ANCHOR: wine -->
**Inputs:** 13 numeric + 0 categorical → **26 fitted channels**.

| Split | Rows | Missing | Label counts · ID 0 first |
| --- | ---: | ---: | --- |
| Train | 109 | 0 | 36 / 43 / 30 |
| Validation | 35 | 0 | 12 / 14 / 9 |
| Test | 34 | 0 | 11 / 14 / 9 |

[`classifier.yaml`](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/wine/classifier.yaml) · `cultivar` · trained **0.651 s · 9.83 MiB** · best epoch **24** of 30 completed.

| Log loss ↓ | Class prior | TabRivet | Accuracy ↑ | Macro F1 ↑ |
| --- | ---: | ---: | ---: | ---: |
| Validation | 1.08364 | **0.05186** | 97.14% | 0.9743 |
| Test | 1.08293 | **0.04256** | 100.00% | 1.0000 |

<details>
<summary>Settings, evaluation time and peak RAM</summary>

**classifier.yaml** · seed 42 · width 16 · blocks 1 · batch 16 · shuffle batches 16 · learning rate 0.003 · epoch limit 40 · patience 6 · CPU threads 1.

| Process | Wall ms ↓ | Peak MiB ↓ |
| --- | ---: | ---: |
| Validation · reference | 4.34 | 8.50 |
| Validation · evaluate | 4.23 | 8.03 |
| Test · reference | 4.28 | 8.56 |
| Test · evaluate | 3.89 | 7.94 |

`cargo xtask atlas --archive --only wine`

</details>
<!-- ANCHOR_END: wine -->

<!-- ANCHOR: digits -->
**Inputs:** 64 numeric + 0 categorical → **128 fitted channels**.

| Split | Rows | Missing | Classes | Smallest class | Largest class |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 3,054 | 0 | 10 | 280 | 320 |
| Validation | 769 | 0 | 10 | 62 | 100 |
| Test | 1,797 | 0 | 10 | 174 | 183 |

[`classifier.yaml`](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/digits/classifier.yaml) · `class` · trained **0.444 s · 14.33 MiB** · best epoch **8** of 14 completed.

| Log loss ↓ | Class prior | TabRivet | Accuracy ↑ | Macro F1 ↑ |
| --- | ---: | ---: | ---: | ---: |
| Validation | 2.30752 | **0.05143** | 98.57% | 0.9858 |
| Test | 2.30282 | **0.14461** | 95.66% | 0.9566 |

<details>
<summary>Settings, evaluation time and peak RAM</summary>

**classifier.yaml** · seed 42 · width 96 · blocks 2 · batch 128 · shuffle batches 16 · learning rate 0.003 · epoch limit 40 · patience 6 · CPU threads 2.

| Process | Wall ms ↓ | Peak MiB ↓ |
| --- | ---: | ---: |
| Validation · reference | 11.59 | 8.61 |
| Validation · evaluate | 6.54 | 8.81 |
| Test · reference | 9.14 | 8.64 |
| Test · evaluate | 7.90 | 8.66 |

`cargo xtask atlas --archive --only digits`

</details>
<!-- ANCHOR_END: digits -->

<!-- ANCHOR: letters -->
**Inputs:** 16 numeric + 0 categorical → **32 fitted channels**.

| Split | Rows | Missing | Classes | Smallest class | Largest class |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 12,136 | 0 | 26 | 432 | 509 |
| Validation | 1,891 | 0 | 26 | 61 | 88 |
| Test | 3,010 | 0 | 26 | 91 | 134 |

[`classifier.yaml`](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/letters/classifier.yaml) · `class` · trained **1.304 s · 13.77 MiB** · best epoch **25** of 31 completed.

| Log loss ↓ | Class prior | TabRivet | Accuracy ↑ | Macro F1 ↑ |
| --- | ---: | ---: | ---: | ---: |
| Validation | 3.25913 | **0.12241** | 96.40% | 0.9637 |
| Test | 3.25918 | **0.13278** | 95.85% | 0.9586 |

<details>
<summary>Settings, evaluation time and peak RAM</summary>

**classifier.yaml** · seed 42 · width 96 · blocks 2 · batch 256 · shuffle batches 16 · learning rate 0.003 · epoch limit 40 · patience 6 · CPU threads 2.

| Process | Wall ms ↓ | Peak MiB ↓ |
| --- | ---: | ---: |
| Validation · reference | 7.33 | 8.53 |
| Validation · evaluate | 6.86 | 8.64 |
| Test · reference | 7.69 | 8.55 |
| Test · evaluate | 8.42 | 8.62 |

`cargo xtask atlas --archive --only letters`

</details>
<!-- ANCHOR_END: letters -->

<!-- ANCHOR: motion -->
**Inputs:** 36 numeric + 0 categorical → **72 fitted channels**.

| Split | Rows | Missing | Label counts · ID 0 first |
| --- | ---: | ---: | --- |
| Train | 5,962 | 0 | 1,006 / 871 / 790 / 1,041 / 1,110 / 1,144 |
| Validation | 1,390 | 0 | 220 / 202 / 196 / 245 / 264 / 263 |
| Test | 2,947 | 0 | 496 / 471 / 420 / 491 / 532 / 537 |

[`classifier.yaml`](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/motion/classifier.yaml) · `activity` · trained **0.373 s · 11.89 MiB** · best epoch **1** of 11 completed.

| Log loss ↓ | Class prior | TabRivet | Accuracy ↑ | Macro F1 ↑ |
| --- | ---: | ---: | ---: | ---: |
| Validation | 1.78541 | **0.44708** | 81.44% | 0.8066 |
| Test | 1.79002 | **0.50209** | 77.71% | 0.7698 |

<details>
<summary>Settings, evaluation time and peak RAM</summary>

**classifier.yaml** · seed 42 · width 64 · blocks 1 · batch 128 · shuffle batches 64 · learning rate 0.003 · epoch limit 80 · patience 10 · CPU threads 1.

| Process | Wall ms ↓ | Peak MiB ↓ |
| --- | ---: | ---: |
| Validation · reference | 12.92 | 8.61 |
| Validation · evaluate | 6.26 | 8.17 |
| Test · reference | 14.80 | 8.58 |
| Test · evaluate | 9.53 | 8.23 |

`cargo xtask atlas --archive --only motion`

</details>
<!-- ANCHOR_END: motion -->

<!-- ANCHOR: banknote -->
**Inputs:** 4 numeric + 0 categorical → **8 fitted channels**.

| Split | Rows | Missing | Label counts · ID 0 first |
| --- | ---: | ---: | --- |
| Train | 829 | 0 | 449 / 380 |
| Validation | 151 | 0 | 97 / 54 |
| Test | 203 | 0 | 112 / 91 |

[`classifier.yaml`](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/banknote/classifier.yaml) · `class` · trained **0.818 s · 9.66 MiB** · best epoch **35** of 35 completed.

| Log loss ↓ | Class prior | TabRivet | Accuracy ↑ | Macro F1 ↑ |
| --- | ---: | ---: | ---: | ---: |
| Validation | 0.67287 | **0.01233** | 100.00% | 1.0000 |
| Test | 0.68799 | **0.00072** | 100.00% | 1.0000 |

<details>
<summary>Settings, evaluation time and peak RAM</summary>

**classifier.yaml** · seed 42 · width 16 · blocks 1 · batch 32 · shuffle batches 16 · learning rate 0.003 · epoch limit 35 · patience 6 · CPU threads 1.

| Process | Wall ms ↓ | Peak MiB ↓ |
| --- | ---: | ---: |
| Validation · reference | 4.44 | 8.58 |
| Validation · evaluate | 3.78 | 8.03 |
| Test · reference | 4.30 | 8.58 |
| Test · evaluate | 4.37 | 7.94 |

`cargo xtask atlas --archive --only banknote`

</details>
<!-- ANCHOR_END: banknote -->

<!-- ANCHOR: maintenance -->
**Inputs:** 5 numeric + 1 categorical → **15 fitted channels**.

| Split | Rows | Missing | Label counts · ID 0 first |
| --- | ---: | ---: | --- |
| Train | 6,000 | 0 | 5,745 / 255 |
| Validation | 1,500 | 0 | 1,471 / 29 |
| Test | 1,250 | 0 | 1,226 / 24 |

[`classifier.yaml`](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/maintenance/classifier.yaml) · `failure` · trained **0.805 s · 10.44 MiB** · best epoch **40** of 40 completed.

| Log loss ↓ | Class prior | TabRivet | Accuracy ↑ | Macro F1 ↑ |
| --- | ---: | ---: | ---: | ---: |
| Validation | 0.10365 | **0.05290** | 98.40% | 0.7459 |
| Test | 0.10323 | **0.03765** | 98.32% | 0.6776 |

<details>
<summary>Settings, evaluation time and peak RAM</summary>

**classifier.yaml** · seed 42 · width 32 · blocks 1 · batch 128 · shuffle batches 16 · learning rate 0.003 · epoch limit 40 · patience 6 · CPU threads 2.

| Process | Wall ms ↓ | Peak MiB ↓ |
| --- | ---: | ---: |
| Validation · reference | 5.32 | 8.56 |
| Validation · evaluate | 4.73 | 8.31 |
| Test · reference | 5.41 | 8.56 |
| Test · evaluate | 4.25 | 8.31 |

`cargo xtask atlas --archive --only maintenance`

</details>
<!-- ANCHOR_END: maintenance -->

<!-- ANCHOR: msnbc -->
**Inputs:** 4 numeric + 5 categorical → **103 fitted channels**.

| Split | Rows | Missing | Classes | Smallest class | Largest class |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 172,530 | 0 | 17 | 414 | 29,581 |
| Validation | 37,053 | 0 | 17 | 95 | 6,336 |
| Test | 37,276 | 0 | 17 | 108 | 6,269 |

[`next.yaml`](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/msnbc/next.yaml) · `next` · trained **2.531 s · 11.92 MiB** · best epoch **16** of 16 completed.

| Log loss ↓ | Class prior | TabRivet | Accuracy ↑ | Macro F1 ↑ |
| --- | ---: | ---: | ---: | ---: |
| Validation | 2.53116 | **1.09999** | 68.64% | 0.6301 |
| Test | 2.53712 | **1.10646** | 68.29% | 0.6385 |

<details>
<summary>Settings, evaluation time and peak RAM</summary>

**next.yaml** · seed 42 · width 32 · blocks 1 · batch 512 · shuffle batches 16 · learning rate 0.003 · epoch limit 16 · patience 3 · CPU threads 1.

| Process | Wall ms ↓ | Peak MiB ↓ |
| --- | ---: | ---: |
| Validation · reference | 26.25 | 8.52 |
| Validation · evaluate | 28.38 | 8.44 |
| Test · reference | 28.09 | 8.58 |
| Test · evaluate | 27.66 | 8.39 |

`cargo xtask atlas --archive --only msnbc`

</details>
<!-- ANCHOR_END: msnbc -->

<!-- ANCHOR: energy -->
**Inputs:** 10 numeric + 2 categorical → **55 fitted channels**.

| Split | Rows | Missing | Mean | SD | Min | Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 12,669 | 0 | 97.37 | 104.56 | 10.00 | 1070.00 |
| Validation | 3,024 | 0 | 94.82 | 94.04 | 20.00 | 870.00 |
| Test | 3,024 | 0 | 96.53 | 90.16 | 20.00 | 850.00 |

[`forecast.yaml`](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/energy/forecast.yaml) · `appliances_wh` · trained **0.377 s · 10.95 MiB** · best epoch **3** of 11 completed.

| RMSE ↓ | Mean 97.37 | TabRivet | MAE ↓ | R² ↑ |
| --- | ---: | ---: | ---: | ---: |
| Validation | 94.08 | **86.32** | 48.87 | 0.1575 |
| Test | 90.16 | **83.02** | 51.19 | 0.1521 |

<details>
<summary>Settings, evaluation time and peak RAM</summary>

**forecast.yaml** · seed 42 · width 48 · blocks 1 · batch 128 · shuffle batches 128 · learning rate 0.003 · epoch limit 60 · patience 8 · CPU threads 1.

| Process | Wall ms ↓ | Peak MiB ↓ |
| --- | ---: | ---: |
| Validation · reference | 10.24 | 8.56 |
| Validation · evaluate | 6.70 | 8.16 |
| Test · reference | 10.15 | 8.53 |
| Test · evaluate | 6.32 | 8.11 |

`cargo xtask atlas --archive --only energy`

</details>
<!-- ANCHOR_END: energy -->

<!-- ANCHOR: mpg -->
**Inputs:** 6 numeric + 1 categorical → **17 fitted channels**.

| Split | Rows | Missing | Mean | SD | Min | Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 280 | 2 | 20.68 | 6.29 | 9.00 | 43.10 |
| Validation | 58 | 2 | 29.39 | 8.04 | 15.50 | 46.60 |
| Test | 60 | 2 | 31.05 | 5.44 | 17.60 | 44.00 |

[`regression.yaml`](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/mpg/regression.yaml) · `mpg` · trained **0.714 s · 10.30 MiB** · best epoch **36** of 40 completed.

| RMSE ↓ | Mean 20.68 | TabRivet | MAE ↓ | R² ↑ |
| --- | ---: | ---: | ---: | ---: |
| Validation | 11.86 | **4.17** | 3.18 | 0.7311 |
| Test | 11.70 | **4.59** | 3.82 | 0.2891 |

[`quantile.yaml`](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/mpg/quantile.yaml) · `mpg` · trained **0.201 s · 9.73 MiB** · best epoch **3** of 11 completed.

| Pinball loss ↓ | P90 · 29.50 | TabRivet | At or below ◎ |
| --- | ---: | ---: | ---: |
| Validation | 3.32431 | **1.15499** | 70.69% |
| Test | 3.02217 | **0.61935** | 85.00% |

<details>
<summary>Settings, evaluation time and peak RAM</summary>

**regression.yaml** · seed 42 · width 32 · blocks 1 · batch 32 · shuffle batches 16 · learning rate 0.003 · epoch limit 40 · patience 8 · CPU threads 1.

| Process | Wall ms ↓ | Peak MiB ↓ |
| --- | ---: | ---: |
| Validation · reference | 4.88 | 8.52 |
| Validation · evaluate | 4.12 | 8.03 |
| Test · reference | 4.55 | 8.52 |
| Test · evaluate | 3.78 | 7.97 |

**quantile.yaml** · seed 42 · width 32 · blocks 1 · batch 32 · shuffle batches 16 · learning rate 0.003 · epoch limit 40 · patience 8 · CPU threads 1.

| Process | Wall ms ↓ | Peak MiB ↓ |
| --- | ---: | ---: |
| Validation · reference | 4.57 | 8.67 |
| Validation · evaluate | 4.09 | 8.03 |
| Test · reference | 4.16 | 8.67 |
| Test · evaluate | 4.55 | 7.97 |

`cargo xtask atlas --archive --only mpg`

</details>
<!-- ANCHOR_END: mpg -->

<!-- ANCHOR: abalone -->
**Inputs:** 7 numeric + 1 categorical → **19 fitted channels**.

| Split | Rows | Missing | Mean | SD | Min | Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 2,440 | 0 | 9.96 | 3.26 | 3.00 | 29.00 |
| Validation | 453 | 0 | 10.03 | 3.12 | 4.00 | 23.00 |
| Test | 664 | 0 | 9.80 | 3.08 | 3.00 | 25.00 |

[`regression.yaml`](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/abalone/regression.yaml) · `rings` · trained **0.537 s · 10.00 MiB** · best epoch **19** of 27 completed.

| RMSE ↓ | Mean 9.96 | TabRivet | MAE ↓ | R² ↑ |
| --- | ---: | ---: | ---: | ---: |
| Validation | 3.12 | **2.00** | 1.42 | 0.5887 |
| Test | 3.08 | **2.07** | 1.51 | 0.5488 |

[`lower.yaml`](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/abalone/lower.yaml) · `rings` · trained **0.429 s · 9.84 MiB** · best epoch **13** of 21 completed.

| Pinball loss ↓ | P10 · 6.00 | TabRivet | At or below ◎ |
| --- | ---: | ---: | ---: |
| Validation | 0.46247 | **0.25309** | 8.83% |
| Test | 0.46461 | **0.25517** | 9.64% |

[`upper.yaml`](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/abalone/upper.yaml) · `rings` · trained **0.809 s · 9.84 MiB** · best epoch **36** of 40 completed.

| Pinball loss ↓ | P90 · 14.00 | TabRivet | At or below ◎ |
| --- | ---: | ---: | ---: |
| Validation | 0.67086 | **0.39871** | 90.51% |
| Test | 0.65919 | **0.40921** | 89.76% |

<details>
<summary>Settings, evaluation time and peak RAM</summary>

**regression.yaml** · seed 42 · width 32 · blocks 1 · batch 64 · shuffle batches 16 · learning rate 0.003 · epoch limit 40 · patience 8 · CPU threads 1.

| Process | Wall ms ↓ | Peak MiB ↓ |
| --- | ---: | ---: |
| Validation · reference | 5.66 | 8.48 |
| Validation · evaluate | 4.72 | 8.08 |
| Test · reference | 5.54 | 8.52 |
| Test · evaluate | 4.38 | 8.08 |

**lower.yaml** · seed 42 · width 32 · blocks 1 · batch 64 · shuffle batches 16 · learning rate 0.003 · epoch limit 40 · patience 8 · CPU threads 1.

| Process | Wall ms ↓ | Peak MiB ↓ |
| --- | ---: | ---: |
| Validation · reference | 5.25 | 8.66 |
| Validation · evaluate | 4.18 | 8.05 |
| Test · reference | 5.16 | 8.69 |
| Test · evaluate | 5.11 | 8.06 |

**upper.yaml** · seed 42 · width 32 · blocks 1 · batch 64 · shuffle batches 16 · learning rate 0.003 · epoch limit 40 · patience 8 · CPU threads 1.

| Process | Wall ms ↓ | Peak MiB ↓ |
| --- | ---: | ---: |
| Validation · reference | 4.48 | 8.66 |
| Validation · evaluate | 3.95 | 7.97 |
| Test · reference | 4.22 | 8.62 |
| Test · evaluate | 3.92 | 8.00 |

`cargo xtask atlas --archive --only abalone`

</details>
<!-- ANCHOR_END: abalone -->

<!-- ANCHOR: bikes -->
**Inputs:** 4 numeric + 7 categorical → **54 fitted channels**.

| Split | Rows | Missing | Mean | SD | Min | Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 547 | 0 | 3986.80 | 1710.08 | 431.00 | 8362.00 |
| Validation | 92 | 0 | 6920.47 | 915.66 | 4073.00 | 8714.00 |
| Test | 92 | 0 | 5165.41 | 1919.52 | 22.00 | 8156.00 |

[`poisson.yaml`](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/bikes/poisson.yaml) · `cnt` · trained **0.261 s · 9.92 MiB** · best epoch **4** of 14 completed.

| Poisson deviance ↓ | Mean 3986.80 | TabRivet | MAE ↓ | RMSE ↓ |
| --- | ---: | ---: | ---: | ---: |
| Validation | 1893.34 | **105.49** | 654.14 | 838.74 |
| Test | 1204.13 | **306.69** | 707.29 | 1004.30 |

<details>
<summary>Settings, evaluation time and peak RAM</summary>

**poisson.yaml** · seed 42 · width 32 · blocks 1 · batch 32 · shuffle batches 18 · learning rate 0.003 · epoch limit 60 · patience 10 · CPU threads 1.

| Process | Wall ms ↓ | Peak MiB ↓ |
| --- | ---: | ---: |
| Validation · reference | 4.85 | 8.52 |
| Validation · evaluate | 4.18 | 8.05 |
| Test · reference | 4.79 | 8.52 |
| Test · evaluate | 4.06 | 8.05 |

`cargo xtask atlas --archive --only bikes`

</details>
<!-- ANCHOR_END: bikes -->

<!-- ANCHOR: hourly-bike -->
**Inputs:** 61 numeric + 0 categorical → **122 fitted channels**.

| Split | Rows | Missing | Mean | SD | Min | Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 13,003 | 0 | 167.71 | 160.78 | 1.00 | 957.00 |
| Validation | 2,208 | 0 | 288.35 | 231.05 | 2.00 | 977.00 |
| Test | 2,168 | 0 | 219.20 | 201.59 | 1.00 | 963.00 |

`seed-7.toml` · `cnt` · trained **1.407 s · 13.95 MiB** · best epoch **21** of 31 completed.

| RMSE ↓ | Mean 167.71 | TabRivet | MAE ↓ | R² ↑ |
| --- | ---: | ---: | ---: | ---: |
| Validation | 260.65 | **61.29** | 42.20 | 0.9296 |
| Test | 208.06 | **69.90** | 47.90 | 0.8798 |

<details>
<summary>Settings, evaluation time and peak RAM</summary>

**seed-7.toml** · seed 7 · width 64 · blocks 1 · batch 128 · shuffle batches 128 · learning rate 0.003 · epoch limit 80 · patience 10 · CPU threads 1.

| Process | Wall ms ↓ | Peak MiB ↓ |
| --- | ---: | ---: |
| Validation · reference | 15.20 | 8.12 |
| Validation · evaluate | 6.90 | 8.25 |
| Test · reference | 16.07 | 8.16 |
| Test · evaluate | 7.25 | 8.28 |

`cargo xtask atlas --archive --only hourly-bike`

</details>
<!-- ANCHOR_END: hourly-bike -->

<!-- ANCHOR: cars -->
**Inputs:** 0 numeric + 6 categorical → **33 fitted channels**.

| Split | Rows | Missing | Queries | With gain | Rows/query | Positive rows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 1,152 | 0 | 32 | 32 | 36 | 368 |
| Validation | 288 | 0 | 8 | 8 | 36 | 69 |
| Test | 288 | 0 | 8 | 8 | 36 | 81 |

[`classifier.yaml`](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/cars/classifier.yaml) · `grade` · trained **0.932 s · 10.56 MiB** · best epoch **39** of 40 completed.

| Log loss ↓ | Class prior | TabRivet | Accuracy ↑ | Macro F1 ↑ |
| --- | ---: | ---: | ---: | ---: |
| Validation | 0.69572 | **0.10008** | 95.14% | 0.9369 |
| Test | 0.81717 | **0.05752** | 98.26% | 0.9863 |

[`ranking.yaml`](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/cars/ranking.yaml) · `grade` · trained **0.371 s · 9.83 MiB** · best epoch **13** of 16 completed.

| NDCG@10 ↑ | Random order | TabRivet | MRR@10 ↑ |
| --- | ---: | ---: | ---: |
| Validation | 0.24166 | **0.99288** | 1.0000 |
| Test | 0.24780 | **0.99572** | 1.0000 |

<details>
<summary>Settings, evaluation time and peak RAM</summary>

**classifier.yaml** · seed 42 · width 32 · blocks 1 · batch 128 · shuffle batches 16 · learning rate 0.003 · epoch limit 40 · patience 6 · CPU threads 2.

| Process | Wall ms ↓ | Peak MiB ↓ |
| --- | ---: | ---: |
| Validation · reference | 4.52 | 8.56 |
| Validation · evaluate | 4.46 | 8.31 |
| Test · reference | 4.16 | 8.58 |
| Test · evaluate | 4.24 | 8.36 |

**ranking.yaml** · seed 42 · width 32 · blocks 1 · batch 48 · shuffle batches 8 · learning rate 0.003 · epoch limit 16 · patience 4 · CPU threads 1.

| Process | Wall ms ↓ | Peak MiB ↓ |
| --- | ---: | ---: |
| Validation · reference | 5.31 | 8.61 |
| Validation · evaluate | 4.62 | 8.02 |
| Test · reference | 4.39 | 8.59 |
| Test · evaluate | 4.62 | 8.06 |

`cargo xtask atlas --archive --only cars`

</details>
<!-- ANCHOR_END: cars -->

<!-- ANCHOR: restaurants -->
**Inputs:** 0 numeric + 8 categorical → **38 fitted channels**.

| Split | Rows | Missing | Queries | With gain | Rows/query | Positive rows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 610 | 103 | 72 | 72 | 3–16 | 509 |
| Validation | 238 | 65 | 28 | 23 | 3–18 | 177 |
| Test | 251 | 10 | 28 | 26 | 3–18 | 196 |

[`ranking.yaml`](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/restaurants/ranking.yaml) · `rating` · trained **0.117 s · 9.70 MiB** · best epoch **1** of 6 completed.

| NDCG@10 ↑ | Random order | TabRivet | MRR@10 ↑ |
| --- | ---: | ---: | ---: |
| Validation | 0.83782 | **0.85571** | 0.9457 |
| Test | 0.80639 | **0.84813** | 0.9423 |

<details>
<summary>Settings, evaluation time and peak RAM</summary>

**ranking.yaml** · seed 42 · width 16 · blocks 1 · batch 64 · shuffle batches 16 · learning rate 0.003 · epoch limit 25 · patience 5 · CPU threads 1.

| Process | Wall ms ↓ | Peak MiB ↓ |
| --- | ---: | ---: |
| Validation · reference | 4.46 | 8.59 |
| Validation · evaluate | 4.18 | 8.05 |
| Test · reference | 4.39 | 8.58 |
| Test · evaluate | 4.08 | 8.05 |

`cargo xtask atlas --archive --only restaurants`

</details>
<!-- ANCHOR_END: restaurants -->

<!-- ANCHOR: shelf -->
**Inputs:** 0 numeric + 3 categorical → **14 fitted channels**.

| Split | Rows | Missing | Queries | With gain | Rows/query | Positive rows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 40 | 0 | 12 | 12 | 3–4 | 28 |
| Validation | 9 | 0 | 3 | 3 | 3 | 6 |
| Test | 9 | 0 | 3 | 3 | 3 | 6 |

[`recommend.yaml`](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/shelf/recommend.yaml) · `relevance` · trained **0.258 s · 9.97 MiB** · best epoch **5** of 13 completed.

| NDCG@10 ↑ | Random order | TabRivet | MRR@10 ↑ |
| --- | ---: | ---: | ---: |
| Validation | 0.75728 | **1.00000** | 1.0000 |
| Test | 0.76989 | **1.00000** | 1.0000 |

<details>
<summary>Settings, evaluation time and peak RAM</summary>

**recommend.yaml** · seed 7 · width 16 · blocks 1 · batch 8 · shuffle batches 5 · learning rate 0.012 · epoch limit 30 · patience 8 · CPU threads 1.

| Process | Wall ms ↓ | Peak MiB ↓ |
| --- | ---: | ---: |
| Validation · reference | 3.88 | 8.52 |
| Validation · evaluate | 3.65 | 7.98 |
| Test · reference | 4.07 | 8.55 |
| Test · evaluate | 3.86 | 8.03 |

`cargo xtask atlas --archive --only shelf`

</details>
<!-- ANCHOR_END: shelf -->

<!-- ANCHOR: retail -->
**Inputs:** 6 numeric + 0 categorical → **12 fitted channels**.

| Split | Rows | Missing | Queries | With gain | Rows/query | Positive rows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 241,152 | 0 | 1,884 | 1,884 | 128 | 14,456 |
| Validation | 373,760 | 0 | 2,920 | 1,161 | 128 | 9,215 |
| Test | 428,928 | 0 | 3,351 | 1,521 | 128 | 11,327 |

[`ranking.yaml`](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/retail/ranking.yaml) · `bought` · trained **2.050 s · 10.08 MiB** · best epoch **5** of 8 completed.

| NDCG@10 ↑ | Random order | TabRivet | MRR@10 ↑ |
| --- | ---: | ---: | ---: |
| Validation | 0.07732 | **0.51305** | 0.6443 |
| Test | 0.07458 | **0.45583** | 0.5708 |

<details>
<summary>Settings, evaluation time and peak RAM</summary>

**ranking.yaml** · seed 42 · width 16 · blocks 1 · batch 128 · shuffle batches 64 · learning rate 0.001 · epoch limit 10 · patience 3 · CPU threads 1.

| Process | Wall ms ↓ | Peak MiB ↓ |
| --- | ---: | ---: |
| Validation · reference | 116.07 | 8.53 |
| Validation · evaluate | 112.74 | 8.06 |
| Test · reference | 130.24 | 8.58 |
| Test · evaluate | 140.98 | 8.05 |

`cargo xtask atlas --archive --only retail`

</details>
<!-- ANCHOR_END: retail -->

<!-- ANCHOR: msweb -->
**Inputs:** 8 numeric + 0 categorical → **16 fitted channels**.

| Split | Rows | Missing | Queries | With gain | Rows/query | Positive rows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 184,928 | 0 | 5,779 | 5,779 | 32 | 5,779 |
| Validation | 989,271 | 0 | 3,398 | 3,398 | 273–293 | 3,398 |
| Test | 1,004,991 | 0 | 3,453 | 3,453 | 267–293 | 3,453 |

[`ranking.yaml`](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/msweb/ranking.yaml) · `visited` · trained **3.042 s · 9.78 MiB** · best epoch **6** of 6 completed.

| NDCG@10 ↑ | Random order | TabRivet | MRR@10 ↑ |
| --- | ---: | ---: | ---: |
| Validation | 0.01561 | **0.54914** | 0.4794 |
| Test | 0.01561 | **0.55750** | 0.4898 |

[`votes.yaml`](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/msweb/votes.yaml) · `visited` · trained **3.025 s · 9.70 MiB** · best epoch **6** of 6 completed.

| NDCG@10 ↑ | Random order | TabRivet | MRR@10 ↑ |
| --- | ---: | ---: | ---: |
| Validation | 0.01561 | **0.56576** | 0.4951 |
| Test | 0.01561 | **0.57104** | 0.5011 |

<details>
<summary>Settings, evaluation time and peak RAM</summary>

**ranking.yaml** · seed 42 · width 16 · blocks 1 · batch 32 · shuffle batches 64 · learning rate 0.001 · epoch limit 6 · patience 2 · CPU threads 1.

| Process | Wall ms ↓ | Peak MiB ↓ |
| --- | ---: | ---: |
| Validation · reference | 336.52 | 8.58 |
| Validation · evaluate | 390.41 | 8.08 |
| Test · reference | 328.48 | 8.58 |
| Test · evaluate | 422.88 | 8.11 |

**votes.yaml** · seed 42 · width 16 · blocks 1 · batch 32 · shuffle batches 64 · learning rate 0.001 · epoch limit 6 · patience 2 · CPU threads 1.

| Process | Wall ms ↓ | Peak MiB ↓ |
| --- | ---: | ---: |
| Validation · reference | 314.04 | 8.56 |
| Validation · evaluate | 365.75 | 8.05 |
| Test · reference | 314.66 | 8.59 |
| Test · evaluate | 361.43 | 8.08 |

`cargo xtask atlas --archive --only msweb`

</details>
<!-- ANCHOR_END: msweb -->
