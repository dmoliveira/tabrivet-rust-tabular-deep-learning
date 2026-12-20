# Bank Marketing and HAR · paired training replay

Four fresh fits per seed per build. Medians in `7ed8b30` → `82c5d54` order, with the full range of fit times. Loop includes validation and checkpointing. CPU is child user + system time. RSS is each worker’s high-water mark.

## Bank Marketing · ramps · flag did not reproduce

Median fit 1.718 → 1.795 s. Both thresholds crossed on 0/3 seeds, 0/6 pairs with the original first and 1/6 with the newer build first.

Mean test average precision ↑: 0.439674 for both builds across three seeds.

| Seed | Fit s | Loop s | CPU s | Fit MiB | Single p95 µs | Batch-64 p95 µs | Serve MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| 42 | 1.718 (1.618–2.237) → 1.795 (1.599–1.969) | 1.665 → 1.751 | 1.283 → 1.328 | 13.055 → 12.945 | 0.938 → 0.666 | 51.021 → 31.104 | 2.859 → 2.875 |
| 7 | 2.634 (2.156–2.803) → 2.725 (2.320–4.495) | 2.591 → 2.676 | 2.039 → 2.137 | 13.422 → 13.242 | 1.062 → 0.854 | 59.125 → 44.541 | 2.859 → 2.875 |
| 123 | 1.581 (1.384–2.122) → 1.665 (1.373–1.981) | 1.542 → 1.621 | 1.225 → 1.305 | 12.930 → 13.164 | 0.938 → 0.709 | 51.063 → 31.458 | 2.859 → 2.875 |

## Human Activity Recognition · flag did not reproduce

Median fit 3.077 → 3.168 s. Both thresholds crossed on 0/3 seeds, 0/6 pairs with the original first and 0/6 with the newer build first.

Mean test macro F1 ↑: 0.939205 for both builds across three seeds.

| Seed | Fit s | Loop s | CPU s | Fit MiB | Single p95 µs | Batch-64 p95 µs | Serve MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| 42 | 3.077 (3.010–4.023) → 3.168 (3.010–3.769) | 2.942 → 3.025 | 2.649 → 2.739 | 28.398 → 31.141 | 3.833 → 2.604 | 237.062 → 157.438 | 4.086 → 4.109 |
| 7 | 2.361 (2.007–2.889) → 2.210 (1.952–3.044) | 2.211 → 2.061 | 2.074 → 1.914 | 31.242 → 30.250 | 4.542 → 2.521 | 296.500 → 212.084 | 4.086 → 4.117 |
| 123 | 3.695 (3.125–4.785) → 3.413 (3.171–4.781) | 3.549 → 3.274 | 3.233 → 2.961 | 31.094 → 30.188 | 4.771 → 2.438 | 265.167 → 143.084 | 4.094 → 4.078 |

All 48 fits matched the original validation curves and selected models. Across repeats, that covers 1,000 epoch checks, 287,760 test rows and 6,192 probe rows. Each fit had 512 timed singles and 128 batches of 64. Only fit wall enters the decision. Shared-host results cannot establish equivalence or identify the cause of a slow run.

[Decision rule](classifiers.md) · [Measurements](classifiers.json) · [Reproduction](README.md)
