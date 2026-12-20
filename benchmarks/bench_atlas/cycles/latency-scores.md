# Single-row latency · did the two recurring flags reproduce?

Six pairs per saved model, alternating first worker. Each cell runs from the original study worker to the pass 002 worker. Medians across fresh processes, with the full range of single-row p95s. The library versions are fixed.

## Cancer · sklearn ridge · flag did not reproduce

Median single p95 12.521 → 12.854 µs. Both limits crossed on 0/1 model medians, 0/3 original-first pairs and 0/3 pass-002-first pairs.

| Model | Single p95 µs (range) | Batch-64 p95 µs | Worker peak MiB |
|---|---|---|---|
| linear | 12.521 (12.125–12.958) → 12.854 (12.250–13.375) | 13.208 → 15.146 | 145.391 → 145.477 |

## Fashion-MNIST · XGBoost · flag did not reproduce

Median single p95 47.499 → 44.999 µs. Both limits crossed on 0/3 model medians, 0/9 original-first pairs and 1/9 pass-002-first pairs.

| Model | Single p95 µs (range) | Batch-64 p95 µs | Worker peak MiB |
|---|---|---|---|
| tree-42 | 45.479 (43.209–50.000) → 44.999 (43.375–55.041) | 921.208 → 925.604 | 23.070 → 23.195 |
| tree-7 | 47.499 (43.667–58.959) → 48.938 (43.959–62.042) | 967.187 → 925.771 | 23.570 → 23.414 |
| tree-123 | 47.541 (43.083–69.625) → 44.604 (43.084–50.500) | 962.125 → 1010.792 | 24.117 → 24.289 |

All 48 processes reproduced their saved cold, single and batch outputs byte for byte. The 30,720 timed requests include Python prediction or a fresh DMatrix. The screen requires +25% and +1 µs for single p95. A negative result does not establish equivalence or explain why another run was slow.

[Protocol](latency.md) · [Measurements](latency.json) · [Reproduction](README.md)
