# OTTO · share the prefix across clicks, carts and orders

**Share the prefix for this workload.**
Generation time changed by -31.2%, block p95 by -25.4% and p99 by -24.3% (median paired percentages). 4/4 runs met both the total time and p95 targets.

All 773,986,740 positions per replay matched across three lists for 12,899,779 sessions. Weighted Recall@20 stayed at 0.900179. The history and successor list already filled all 20 slots in 12,173,445 sessions (94.37%).

Each pair shares one index. The control deduplicates successors for each action. The candidate adds them once, then fills any remaining slots from action popularity. Both look up the last product once. These measurements include all three output copies.

| Pair | Method | Generation s ↓ | Sessions/s ↑ | Block p50 / p95 / p99 ms ↓ |
|---|---|---:|---:|---:|
| 1 | separate | 4.398 | 2,933,076 | 1.434 / 1.961 / 2.163 |
| 1 | shared | 3.082 | 4,186,074 | 1.015 / 1.476 / 1.688 |
| 2 | separate | 3.686 | 3,499,552 | 1.229 / 1.708 / 1.944 |
| 2 | shared | 2.582 | 4,995,952 | 0.903 / 1.288 / 1.489 |
| 3 | separate | 4.004 | 3,222,113 | 1.292 / 1.689 / 1.791 |
| 3 | shared | 2.704 | 4,771,080 | 0.930 / 1.231 / 1.338 |
| 4 | separate | 2.726 | 4,731,337 | 0.833 / 1.211 / 1.308 |
| 4 | shared | 1.809 | 7,132,203 | 0.581 / 0.895 / 0.977 |

One thread per process. First method alternated across blocks and processes. The last block contains 1,475 sessions; all others contain 4,096. Wall time starts after archive verification and includes preparation and checks. RSS includes both methods. The group sample also includes the Python driver.

| Pair | First block starts with | Prepare s | Index s | Wall s | Worker MiB | Group sample MiB |
|---|---|---:|---:|---:|---:|---:|
| 1 | separate | 27.06 | 4.48 | 42.51 | 1,824.3 | 1,869.7 |
| 2 | shared | 28.07 | 3.58 | 40.27 | 1,823.1 | 1,867.5 |
| 3 | separate | 29.38 | 3.74 | 42.45 | 1,822.4 | 1,866.8 |
| 4 | shared | 29.78 | 2.78 | 38.83 | 1,822.5 | 1,866.7 |

[Protocol](shared.md) · [Measurements](shared.json) · [Quality comparison](successors-scores.md) · [Reproduction](README.md)
