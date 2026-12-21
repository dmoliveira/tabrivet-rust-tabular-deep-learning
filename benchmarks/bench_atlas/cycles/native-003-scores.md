# Native pass 003 flags · paired results

**0 of four flags reproduced.** Original `7ed8b30` → pass 003 `c52ed6f`, six pairs per seed. Each cost must increase by at least 25% and 1 s per fit or 10 µs per 64-row request. Both limits must hold on the median of seed medians and on most seeds and most pairs in each order.

| Split | Cost | Median → median | Seeds | Original first | 003 first | Reproduced? |
|---|---|---:|---:|---:|---:|---|
| Santander | Fit s | 22.863 → 18.262 | 0/1 | 1/3 | 0/3 | No |
| IEEE-CIS | Fit s | 20.054 → 21.037 | 0/1 | 1/3 | 0/3 | No |
| ESC-50 · fold 3 | Batch p95 µs | 315.083 → 224.480 | 0/1 | 0/3 | 0/3 | No |
| Housing | Batch p95 µs | 115.022 → 67.562 | 0/3 | 0/9 | 1/9 | No |

Fit includes startup and input. The loop includes validation and checkpointing. CPU is fit child user + system time. Worker peaks are high-water marks. Fit wall includes the range in parentheses. Each serving p95 uses 512 timed singles or 128 timed batches per process.

## Santander

ROC-AUC ↑: 0.851567 on both releases (seed 42).

| Seed | Fit s | Loop s | CPU s | Fit MiB | Single p95 µs | Batch-64 p95 µs | Serve MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| 42 | 22.863 (15.121–37.871) → 18.262 (10.983–40.293) | 21.173 → 16.525 | 16.860 → 16.102 | 18.422 → 18.859 | 3.354 → 2.125 | 206.896 → 120.229 | 3.281 → 3.219 |

## IEEE-CIS

ROC-AUC ↑: 0.846691 on both releases (seed 42).

| Seed | Fit s | Loop s | CPU s | Fit MiB | Single p95 µs | Batch-64 p95 µs | Serve MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| 42 | 20.054 (12.149–67.814) → 21.037 (15.560–70.292) | 19.268 → 20.349 | 19.036 → 20.161 | 13.289 → 13.195 | 1.583 → 1.270 | 89.354 → 74.479 | 2.891 → 2.922 |

## ESC-50 · fold 3

Accuracy ↑: 0.347500 on both releases (seed 42).

| Seed | Fit s | Loop s | CPU s | Fit MiB | Single p95 µs | Batch-64 p95 µs | Serve MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| 42 | 0.960 (0.747–2.055) → 0.845 (0.719–2.946) | 0.899 → 0.793 | 0.508 → 0.483 | 16.531 → 17.453 | 4.188 → 2.938 | 315.083 → 224.480 | 3.289 → 3.305 |

* Seed 42, batch p95 ranges in µs: 248.250–541.250 → 163.292–385.083.

## Housing · ramps

RMSE ↓: 52683.547134 on both releases (mean over three seeds).

| Seed | Fit s | Loop s | CPU s | Fit MiB | Single p95 µs | Batch-64 p95 µs | Serve MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| 42 | 2.849 (2.269–5.296) → 2.403 (2.263–5.608) | 2.807 → 2.364 | 1.817 → 1.766 | 14.453 → 14.711 | 2.084 → 1.458 | 128.270 → 94.229 | 2.922 → 2.953 |
| 7 | 2.424 (1.987–2.606) → 2.311 (1.727–3.195) | 2.384 → 2.272 | 1.660 → 1.653 | 14.875 → 14.617 | 1.979 → 1.208 | 115.022 → 62.499 | 2.914 → 2.938 |
| 123 | 2.191 (1.831–5.089) → 2.524 (1.660–3.293) | 2.155 → 2.483 | 1.546 → 1.708 | 14.359 → 14.414 | 1.771 → 1.438 | 96.583 → 67.562 | 2.914 → 2.922 |

* Seed 42, batch p95 ranges in µs: 108.000–469.167 → 55.250–297.792.
* Seed 7, batch p95 ranges in µs: 72.917–163.500 → 32.458–128.791.
* Seed 123, batch p95 ranges in µs: 77.000–2164.667 → 56.083–88.709.

Santander and IEEE-CIS used complete, reverified exports from a preparation stopped for host pressure at 47.95 s (2,441.30 MiB sampled group peak). This preparation is outside the replay wall and fit clocks.

Host pressure stopped the first training attempt after 658.89 s (213.83 MiB sampled group peak). The first 19 pairs retain their original times. For IEEE-CIS in block 4, the first release finished and the second logged 2 epochs. Both ran again from the seed, back to back. The interrupted pair contributes no comparison.

Peak sampled group RSS: 260.66 MiB for the 224.16 s restarted group. All 72 paired fits matched the archived checkpoints, selected models and predictions. The six validation traces matched across fresh fits (1,536 epoch checks). Housing also matched the archived trajectories. The three scale archives retain only the selected metrics. All 2,050,704 test rows and 9,288 probe rows matched across repetitions. The 46,080 request clocks cover fixed inputs on a shared host. A miss does not prove equal speed or explain why a pass ran slowly.

[Protocol](native-003.md) · [Measurements](native-003.json) · [Reproduction](README.md)
