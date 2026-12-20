# ESC-50 fold 2 · XGBoost training memory

**The recurring flag did not reproduce.**
Median worker peak 112.96 → 112.33 MiB. Both limits (+10% and +16 MiB) were crossed in 0/3 original-first and 0/3 pass-002-first pairs. Both workers used XGBoost 3.4.1.

| Pair | First worker | Fit peak MiB ↓ original → 002 | Fit wall s ↓ original → 002 |
|---|---|---:|---:|
| 1 | original | 113.64 → 112.03 | 24.634 → 19.102 |
| 2 | 002 | 114.67 → 112.38 | 28.095 → 15.463 |
| 3 | original | 113.66 → 112.28 | 21.603 → 16.710 |
| 4 | 002 | 112.20 → 111.98 | 15.514 → 15.064 |
| 5 | original | 111.94 → 112.64 | 14.727 → 16.002 |
| 6 | 002 | 112.28 → 113.59 | 16.483 → 21.589 |

All 12 fits matched all 157 validation losses, the round-137 model and 400 × 50 test scores. Accuracy 0.3650, macro F1 0.358203, log loss 2.405564. Fit used 1,200 clips. Validation and test each had 400 and shared two recording IDs.

The group sample peaked at 268.89 MiB across preparation, training and scoring (234.65 s overall). Fit wall includes startup and I/O. This one-seed comparison cannot establish equivalence or explain earlier peaks.

[Protocol](esc-memory.md) · [Measurements](esc-memory.json) · [Reproduction](README.md)
