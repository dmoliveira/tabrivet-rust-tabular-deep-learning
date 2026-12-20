# Width 64 · paired CPU measurements

**Adopt Fixed.** Concrete Dense 64 passed
the [primary rule](protocol.md). 16 of 16 affected cases met the warm-time rule.
Cases exceeding the warm, p95 or peak limit: none.
Paired p99 increases above 5%, including controls: Bank · Cached 64.

Apple M5 Pro, Rust 1.100.1, one thread. Same seed-42 validation rows and model on both sides.
Lower time and peak RSS are better. Δ uses the median of six paired differences;
percentages divide that by the Generic median. The two side medians may come from
different pairs. The cap includes a short last batch where needed. Cached controls
run just the output head on previously computed embeddings.

| File · input | Cap | Warm µs · Generic → Fixed | Faster / 6 | Warm Δ | p95 µs · Generic → Fixed | p95 Δ | p99 Δ | Peak Δ KiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Concrete · Dense | 64 | 64.033 → 46.613 | 6 | -31.89% | 72.688 → 49.980 | -31.21% | -21.50% | +16.0 |
| Concrete · CSR | 64 | 63.040 → 44.238 | 6 | -31.91% | 75.709 → 49.501 | -34.07% | -28.14% | +16.0 |
| Concrete · Dense | 1 | 1.084 → 0.816 | 6 | -25.78% | 1.250 → 0.958 | -25.00% | -27.69% | +0.0 |
| Concrete · CSR | 1 | 1.144 → 0.803 | 6 | -32.70% | 1.167 → 0.855 | -26.82% | -31.70% | +8.0 |
| Concrete · Cached | 64 | 2.015 → 1.998 | 3 | +2.20% | 2.167 → 2.167 | +0.95% | +4.34% | +16.0 |
| Cancer · Dense | 64 | 43.316 → 29.364 | 6 | -32.21% | 88.250 → 57.834 | -35.29% | -25.92% | +24.0 |
| Cancer · CSR | 64 | 34.929 → 22.173 | 6 | -37.48% | 69.354 → 40.625 | -43.17% | -35.75% | +16.0 |
| Cancer · Dense | 1 | 1.338 → 0.993 | 6 | -26.46% | 1.542 → 1.063 | -29.73% | -29.99% | +16.0 |
| Cancer · CSR | 1 | 1.115 → 0.732 | 6 | -33.87% | 1.208 → 0.750 | -37.90% | -35.53% | +24.0 |
| Cancer · Cached | 64 | 1.489 → 1.460 | 3 | -2.45% | 3.125 → 3.062 | -2.66% | +0.62% | -8.0 |
| Bank · Dense | 64 | 59.345 → 38.694 | 6 | -34.71% | 63.521 → 39.666 | -37.55% | -37.08% | +16.0 |
| Bank · CSR | 64 | 56.392 → 36.027 | 6 | -36.29% | 63.938 → 38.854 | -36.76% | -37.63% | +8.0 |
| Bank · Dense | 1 | 0.985 → 0.698 | 6 | -28.85% | 1.000 → 0.730 | -27.05% | -26.94% | +0.0 |
| Bank · CSR | 1 | 0.849 → 0.565 | 6 | -31.98% | 1.000 → 0.625 | -37.50% | -36.52% | +0.0 |
| Bank · Cached | 64 | 2.208 → 2.181 | 4 | -1.84% | 2.542 → 2.604 | +1.63% | +7.88% | +24.0 |
| Ames · Dense | 64 | 70.763 → 44.408 | 6 | -37.34% | 87.000 → 55.562 | -36.14% | -28.84% | +8.0 |
| Ames · CSR | 64 | 72.714 → 39.603 | 6 | -45.53% | 71.459 → 40.916 | -44.34% | -46.84% | -8.0 |
| Ames · Dense | 1 | 1.358 → 0.909 | 6 | -33.33% | 1.542 → 1.104 | -27.04% | -26.77% | -40.0 |
| Ames · CSR | 1 | 1.263 → 0.753 | 6 | -39.95% | 1.500 → 0.938 | -37.47% | -35.45% | +0.0 |
| Ames · Cached | 64 | 1.277 → 1.641 | 2 | +1.10% | 1.355 → 1.355 | -1.55% | -1.43% | +8.0 |

Per clock: 11,311,824 measured requests and 27,492,960 rows. Each process
verified the full validation CSV digest. Across all 40 allocation probes both
builds matched on hidden bits, predictions, heap requests and allocated bytes.
See [per-round measurements](results.json) and the [replay guide](README.md).
