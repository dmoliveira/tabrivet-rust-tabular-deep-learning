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
| [006](006.md) | `7763b03` | 2,398.039 | 2,221.390 | 45.908 | 130.742 |

## Pass 006 minus pass 005

These totals include every successful supervised fit. All time columns show changes in seconds. User + system + gap equals wall before rounding.

| Engine | Fits | Δ wall | Δ user | Δ system | Δ gap |
|---|---:|---:|---:|---:|---:|
| TabRivet | 87 | -96.316 | -70.653 | -3.617 | -22.045 |
| TabRivet + ramps | 18 | -35.213 | -21.128 | -1.195 | -12.890 |
| XGBoost | 84 | +33.805 | +0.383 | +6.070 | +27.351 |
| sklearn | 38 | -26.399 | -17.964 | -3.376 | -5.059 |
| All | 227 | -124.124 | -109.363 | -2.118 | -12.643 |

### Largest changes in total fit wall

Ten groups by absolute wall change, summing all their fits. A group can move the total even when the median changes little.

| Track · split | Engine | Fits | Δ wall | Δ user | Δ system | Δ gap |
|---|---|---:|---:|---:|---:|---:|
| main · 20 Newsgroups | XGBoost | 3 | +104.192 | +75.965 | +4.941 | +23.287 |
| main · Fashion-MNIST | XGBoost | 3 | +94.734 | +54.333 | +3.560 | +36.840 |
| main · IMDb | XGBoost | 3 | -53.659 | -34.644 | -0.542 | -18.473 |
| main · OGBN-Arxiv | XGBoost | 1 | -34.079 | -30.296 | -0.386 | -3.396 |
| main · Forest Cover | TabRivet + ramps | 3 | -30.859 | -18.883 | -0.928 | -11.048 |
| main · Fashion-MNIST | TabRivet | 3 | -27.015 | -23.320 | -1.285 | -2.411 |
| main · Forest Cover | TabRivet | 3 | -14.494 | -7.188 | -0.418 | -6.888 |
| main · Santander | XGBoost | 1 | -12.576 | -11.129 | -0.441 | -1.006 |
| main · ESC-50 · fold 5 | XGBoost | 1 | -11.381 | -8.398 | -0.442 | -2.541 |
| main · Adult | TabRivet | 3 | -10.076 | -3.997 | -0.235 | -5.844 |

### Which clocks changed together?

**121 of 121 groups** matched on models, training lengths, checkpoints, predictions and scalar scores for every seed.

Each clock must rise by at least 25% and 1 s between medians and on a strict majority of seeds. For a fall, reverse the comparison. **Joint** requires a majority of seeds crossing both limits on both clocks. The last three columns count individual fits crossing the limits, even when a median misses. One fit gives no replication.

**Increases** · 0 wall, 0 CPU, 0 joint.

**Decreases** · 34 wall, 30 CPU, 30 joint.

| Track · split | Engine | Screen | Median wall s | Median CPU s | Wall | CPU | Both |
|---|---|---|---:|---:|---:|---:|---:|
| main · Fashion-MNIST | TabRivet | Joint | 24.685 → 14.315 | 23.546 → 13.938 | 3/3 | 3/3 | 3/3 |
| main · IMDb | XGBoost | Joint | 43.220 → 26.726 | 36.671 → 26.487 | 2/3 | 2/3 | 2/3 |
| main · MovieLens 100K | TabRivet | Joint | 5.270 → 2.490 | 4.869 → 2.199 | 3/3 | 3/3 | 3/3 |
| main · MovieLens 100K | sklearn | Joint | 2.273 → 0.779 | 2.119 → 0.768 | 1/1 | 1/1 | 1/1 |
| main · Housing | TabRivet + ramps | Wall | 2.553 → 1.478 | 1.832 → 0.839 | 2/3 | 1/3 | 1/3 |
| main · Concrete · grouped | sklearn | Joint | 2.280 → 0.736 | 1.766 → 0.731 | 1/1 | 1/1 | 1/1 |
| main · Adult | TabRivet | Joint | 4.747 → 1.590 | 2.610 → 1.143 | 3/3 | 3/3 | 3/3 |
| main · Adult | XGBoost | Wall | 1.792 → 0.571 | 1.299 → 0.563 | 2/3 | 0/3 | 0/3 |
| main · Adult | sklearn | Joint | 2.378 → 0.815 | 1.933 → 0.806 | 1/1 | 1/1 | 1/1 |
| main · ECG5000 | sklearn | Joint | 3.191 → 0.799 | 2.133 → 0.788 | 1/1 | 1/1 | 1/1 |
| main · Energy · heating | sklearn | Wall | 2.334 → 1.121 | 1.853 → 1.106 | 1/1 | 0/1 | 0/1 |
| main · Energy · cooling | sklearn | Joint | 3.026 → 0.838 | 1.893 → 0.825 | 1/1 | 1/1 | 1/1 |
| main · Ames · log price | sklearn | Joint | 2.330 → 0.917 | 1.991 → 0.901 | 1/1 | 1/1 | 1/1 |
| main · MolHIV | TabRivet | Joint | 3.550 → 1.778 | 2.640 → 1.512 | 2/3 | 2/3 | 2/3 |
| main · Home Credit | XGBoost | Joint | 19.641 → 14.902 | 19.471 → 14.802 | 1/1 | 1/1 | 1/1 |
| main · Santander | TabRivet | Joint | 12.415 → 9.066 | 11.982 → 8.859 | 1/1 | 1/1 | 1/1 |
| main · Santander | XGBoost | Joint | 30.743 → 18.167 | 29.615 → 18.045 | 1/1 | 1/1 | 1/1 |
| main · Porto Seguro | sklearn | Joint | 7.105 → 5.221 | 6.498 → 5.054 | 1/1 | 1/1 | 1/1 |
| main · IEEE-CIS | TabRivet | Joint | 14.802 → 10.669 | 14.380 → 10.356 | 1/1 | 1/1 | 1/1 |
| main · Yellow Taxi | TabRivet | Joint | 24.385 → 17.572 | 23.846 → 17.348 | 1/1 | 1/1 | 1/1 |
| main · Yellow Taxi | XGBoost | Wall | 16.244 → 12.301 | 12.227 → 12.094 | 1/1 | 0/1 | 0/1 |
| main · Yellow Taxi | sklearn | Joint | 6.184 → 3.000 | 4.458 → 2.779 | 1/1 | 1/1 | 1/1 |
| main · OGBN-Arxiv | XGBoost | Joint | 96.890 → 62.811 | 93.319 → 62.636 | 1/1 | 1/1 | 1/1 |
| main · OGBN-Arxiv | sklearn | Joint | 6.169 → 2.926 | 5.744 → 2.887 | 1/1 | 1/1 | 1/1 |
| main · ESC-50 · fold 2 | XGBoost | Joint | 16.329 → 12.086 | 16.178 → 12.073 | 1/1 | 1/1 | 1/1 |
| main · ESC-50 · fold 3 | XGBoost | Joint | 18.205 → 13.591 | 18.009 → 13.577 | 1/1 | 1/1 | 1/1 |
| main · ESC-50 · fold 4 | XGBoost | Joint | 15.772 → 11.973 | 15.652 → 11.957 | 1/1 | 1/1 | 1/1 |
| main · ESC-50 · fold 5 | XGBoost | Joint | 24.642 → 13.261 | 22.085 → 13.245 | 1/1 | 1/1 | 1/1 |
| main · ESC-50 · fold 5 | sklearn | Joint | 3.230 → 0.915 | 2.536 → 0.907 | 1/1 | 1/1 | 1/1 |
| followup · Bike Sharing | sklearn | Joint | 1.829 → 0.692 | 1.766 → 0.685 | 1/1 | 1/1 | 1/1 |
| followup · Concrete · random | sklearn | Joint | 1.784 → 0.674 | 1.722 → 0.667 | 1/1 | 1/1 | 1/1 |
| followup · Concrete · grouped | sklearn | Joint | 1.941 → 0.677 | 1.723 → 0.668 | 1/1 | 1/1 | 1/1 |
| followup · Housing | TabRivet | Joint | 3.066 → 1.657 | 2.462 → 1.083 | 2/3 | 2/3 | 2/3 |
| followup · Housing | sklearn | Joint | 1.850 → 0.697 | 1.772 → 0.689 | 1/1 | 1/1 | 1/1 |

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
