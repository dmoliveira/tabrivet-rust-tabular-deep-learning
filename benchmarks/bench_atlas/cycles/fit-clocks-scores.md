# Training time and worker CPU

How much time elapsed during training, and how many CPU seconds did the workers use? These clocks include startup, input, validation and saving. They exclude shared preparation, exports, serving and companion jobs. A change in the gap between them cannot identify a cause on a shared host.

## All 227 supervised fits

Totals in seconds. Gap is wall minus user and system CPU; helper threads can make it negative. A dash means no CPU measurement. The [comparison](fit-clocks.md) uses consecutive passes with both clocks. The [cost flags](trends.md) still compare against the original study.

| Pass | Revision | Wall | User | System | Gap |
|---|---|---:|---:|---:|---:|
| [001](001.md) | `81a7af8` | 2,295.646 | — | — | — |
| [002](002.md) | `82c5d54` | 2,213.749 | — | — | — |
| [003](003.md) | `c52ed6f` | 2,481.692 | — | — | — |
| [004](004.md) | `3128ce0` | 2,932.853 | 2,568.750 | 56.608 | 307.495 |
| [005](005.md) | `d02c0e8` | 2,522.164 | 2,330.753 | 48.026 | 143.385 |

## Pass 005 minus pass 004

These totals include every successful supervised fit. All time columns show changes in seconds. User + system + gap equals wall before rounding.

| Engine | Fits | Δ wall | Δ user | Δ system | Δ gap |
|---|---:|---:|---:|---:|---:|
| TabRivet | 87 | -47.738 | -17.677 | -0.384 | -29.676 |
| TabRivet + ramps | 18 | +36.059 | +23.236 | +1.160 | +11.663 |
| XGBoost | 84 | -392.044 | -245.445 | -8.261 | -138.338 |
| sklearn | 38 | -6.967 | +1.890 | -1.097 | -7.760 |
| All | 227 | -410.689 | -237.997 | -8.582 | -164.110 |

### Largest changes in total fit wall

Ten groups by absolute wall change, summing all their fits. A group can move the total even when the median changes little.

| Track · split | Engine | Fits | Δ wall | Δ user | Δ system | Δ gap |
|---|---|---:|---:|---:|---:|---:|
| main · 20 Newsgroups | XGBoost | 3 | -193.793 | -124.009 | -4.802 | -64.982 |
| main · Fashion-MNIST | XGBoost | 3 | -102.059 | -61.196 | -0.796 | -40.067 |
| main · Forest Cover | TabRivet + ramps | 3 | +38.075 | +25.769 | +1.344 | +10.962 |
| main · Santander | XGBoost | 1 | -32.209 | -8.131 | -0.772 | -23.305 |
| main · CIFAR-10 | XGBoost | 1 | -23.214 | -19.520 | -0.336 | -3.359 |
| main · Forest Cover | TabRivet | 3 | +21.892 | +14.018 | +0.838 | +7.037 |
| main · Forest Cover | XGBoost | 3 | +21.377 | +19.139 | +0.999 | +1.239 |
| main · Porto Seguro | XGBoost | 1 | -17.123 | -8.692 | -0.836 | -7.595 |
| main · Home Credit | TabRivet | 1 | -16.949 | -5.377 | -0.338 | -11.233 |
| main · Porto Seguro | TabRivet | 1 | -15.234 | -4.772 | -0.231 | -10.231 |

### Which clocks changed together?

**121 of 121 groups** matched on models, training lengths, checkpoints, predictions and scalar scores for every seed.

Each clock must rise by at least 25% and 1 s between medians and on a strict majority of seeds. For a fall, reverse the comparison. **Joint** requires a majority of seeds crossing both limits on both clocks. The last three columns count individual fits crossing the limits, even when a median misses. One fit gives no replication.

**Increases** · 14 wall, 10 CPU, 10 joint.

| Track · split | Engine | Screen | Median wall s | Median CPU s | Wall | CPU | Both |
|---|---|---|---:|---:|---:|---:|---:|
| main · Forest Cover | TabRivet | Joint | 14.974 → 21.711 | 14.446 → 20.591 | 2/3 | 2/3 | 2/3 |
| main · Forest Cover | TabRivet + ramps | Joint | 21.104 → 29.523 | 20.525 → 28.418 | 3/3 | 3/3 | 3/3 |
| main · Fashion-MNIST | sklearn | Joint | 9.666 → 15.015 | 9.210 → 13.969 | 1/1 | 1/1 | 1/1 |
| main · Adult | TabRivet | Wall | 2.591 → 4.747 | 2.024 → 2.610 | 3/3 | 0/3 | 0/3 |
| main · Energy · cooling | sklearn | Wall | 1.841 → 3.026 | 1.694 → 1.893 | 1/1 | 0/1 | 0/1 |
| main · Ames · log price | sklearn | Wall | 1.113 → 2.330 | 1.102 → 1.991 | 1/1 | 0/1 | 0/1 |
| main · MolHIV | TabRivet | Wall | 2.311 → 3.550 | 1.931 → 2.640 | 2/3 | 0/3 | 0/3 |
| main · Yellow Taxi | sklearn | Joint | 3.157 → 6.184 | 2.926 → 4.458 | 1/1 | 1/1 | 1/1 |
| main · OGBN-Arxiv | sklearn | Joint | 3.934 → 6.169 | 3.747 → 5.744 | 1/1 | 1/1 | 1/1 |
| main · ESC-50 · fold 5 | XGBoost | Joint | 15.119 → 24.642 | 15.085 → 22.085 | 1/1 | 1/1 | 1/1 |
| main · ESC-50 · fold 5 | sklearn | Joint | 1.174 → 3.230 | 1.166 → 2.536 | 1/1 | 1/1 | 1/1 |
| followup · Concrete · grouped | sklearn | Joint | 0.718 → 1.941 | 0.713 → 1.723 | 1/1 | 1/1 | 1/1 |
| followup · Housing | TabRivet | Joint | 1.674 → 3.066 | 1.117 → 2.462 | 2/3 | 2/3 | 2/3 |
| followup · Housing | sklearn | Joint | 0.738 → 1.850 | 0.730 → 1.772 | 1/1 | 1/1 | 1/1 |

**Decreases** · 29 wall, 24 CPU, 24 joint.

| Track · split | Engine | Screen | Median wall s | Median CPU s | Wall | CPU | Both |
|---|---|---|---:|---:|---:|---:|---:|
| main · Card fraud | TabRivet | Joint | 9.342 → 6.080 | 8.417 → 5.863 | 3/3 | 3/3 | 3/3 |
| main · 20 Newsgroups | XGBoost | Wall | 212.150 → 167.769 | 198.612 → 166.923 | 3/3 | 2/3 | 2/3 |
| main · 20 Newsgroups | sklearn | Joint | 6.317 → 3.747 | 5.374 → 3.595 | 1/1 | 1/1 | 1/1 |
| main · Bike Sharing | sklearn | Joint | 2.362 → 0.972 | 2.000 → 0.949 | 1/1 | 1/1 | 1/1 |
| main · ECG5000 | sklearn | Wall | 4.627 → 3.191 | 2.001 → 2.133 | 1/1 | 0/1 | 0/1 |
| main · Home Credit | TabRivet | Joint | 29.458 → 12.509 | 17.952 → 12.236 | 1/1 | 1/1 | 1/1 |
| main · Home Credit | XGBoost | Joint | 34.276 → 19.641 | 28.274 → 19.471 | 1/1 | 1/1 | 1/1 |
| main · Home Credit | sklearn | Joint | 6.665 → 2.992 | 4.792 → 2.951 | 1/1 | 1/1 | 1/1 |
| main · Santander | TabRivet | Joint | 21.336 → 12.415 | 16.636 → 11.982 | 1/1 | 1/1 | 1/1 |
| main · Santander | XGBoost | Joint | 62.952 → 30.743 | 38.519 → 29.615 | 1/1 | 1/1 | 1/1 |
| main · Santander | sklearn | Joint | 6.467 → 1.388 | 2.619 → 1.232 | 1/1 | 1/1 | 1/1 |
| main · Porto Seguro | TabRivet | Joint | 27.995 → 12.761 | 17.363 → 12.360 | 1/1 | 1/1 | 1/1 |
| main · Porto Seguro | XGBoost | Joint | 33.581 → 16.458 | 25.924 → 16.396 | 1/1 | 1/1 | 1/1 |
| main · Porto Seguro | sklearn | Joint | 10.495 → 7.105 | 8.869 → 6.498 | 1/1 | 1/1 | 1/1 |
| main · IEEE-CIS | TabRivet | Joint | 20.809 → 14.802 | 19.466 → 14.380 | 1/1 | 1/1 | 1/1 |
| main · IEEE-CIS | XGBoost | Joint | 21.731 → 11.877 | 18.784 → 11.841 | 1/1 | 1/1 | 1/1 |
| main · IEEE-CIS | sklearn | Joint | 5.123 → 2.540 | 3.820 → 2.374 | 1/1 | 1/1 | 1/1 |
| main · Rossmann | TabRivet | Joint | 26.147 → 11.988 | 17.863 → 11.725 | 1/1 | 1/1 | 1/1 |
| main · Rossmann | XGBoost | Joint | 19.228 → 8.643 | 12.158 → 8.526 | 1/1 | 1/1 | 1/1 |
| main · Rossmann | sklearn | Wall | 3.581 → 2.349 | 2.823 → 2.253 | 1/1 | 0/1 | 0/1 |
| main · Olist | TabRivet | Wall | 3.196 → 1.943 | 2.506 → 1.705 | 1/1 | 0/1 | 0/1 |
| main · Yellow Taxi | TabRivet | Joint | 35.789 → 24.385 | 30.212 → 23.846 | 1/1 | 1/1 | 1/1 |
| main · RelBench churn | XGBoost | Joint | 17.364 → 11.032 | 16.675 → 10.980 | 1/1 | 1/1 | 1/1 |
| main · RelBench churn | sklearn | Joint | 2.830 → 1.391 | 2.405 → 1.198 | 1/1 | 1/1 | 1/1 |
| main · CIFAR-10 | TabRivet | Joint | 7.553 → 4.599 | 6.895 → 4.293 | 1/1 | 1/1 | 1/1 |
| main · CIFAR-10 | XGBoost | Joint | 48.224 → 25.010 | 44.718 → 24.862 | 1/1 | 1/1 | 1/1 |
| main · CIFAR-10 | sklearn | Joint | 6.263 → 2.886 | 5.225 → 2.830 | 1/1 | 1/1 | 1/1 |
| main · OGBN-Arxiv | TabRivet | Wall | 10.505 → 8.393 | 9.969 → 7.984 | 1/1 | 0/1 | 0/1 |
| main · ESC-50 · fold 1 | XGBoost | Joint | 17.140 → 12.443 | 16.917 → 12.407 | 1/1 | 1/1 | 1/1 |

[Job durations](durations.md) · [CPU clock definition](README.md#cpu-time-in-supervised-fits)
