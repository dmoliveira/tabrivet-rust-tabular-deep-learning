# Ridge · four dense rows at a time

**Use the four-row operator for dense fits from 128 columns on macOS AArch64.**
All 84 pairs matched on parameters, predictions, probes, iterations, residuals and workspace. The eight regression splits also matched the [earlier Rust fits](scores.md). Synthetic cases measure numerical behavior and cost.

Solver time starts after loading. Process wall includes input and model I/O. Times below are medians in ms, scalar → four-row, with the full solver range. Δ divides the median paired difference by the scalar median. Peak Δ is the median paired change in worker high-water RSS. Lower is better for all costs.

| Split or width | Steps | Solver ms (min–max) | Δ | Faster / 6 | Process ms | Peak MiB | Peak Δ KiB |
|---|---:|---|---:|---:|---|---|---:|
| MovieLens 100K | 66 | 8.610 (7.841–9.929) → 8.657 (8.219–10.078) | +0.6% | 3 | 15.160 → 14.782 | 6.109 → 6.125 | +16.0 |
| Bike Sharing | 7 | 0.859 (0.835–0.882) → 0.836 (0.804–0.875) | -2.9% | 5 | 7.146 → 6.798 | 3.328 → 3.328 | +0.0 |
| Housing | 16 | 3.377 (3.158–3.571) → 3.160 (3.138–3.530) | -1.0% | 5 | 10.309 → 9.879 | 4.516 → 4.508 | -8.0 |
| Concrete · random | 8 | 0.069 (0.060–0.071) → 0.069 (0.061–0.070) | +0.6% | 2 | 5.887 → 5.584 | 2.125 → 2.125 | +0.0 |
| Concrete · grouped | 8 | 0.067 (0.066–0.068) → 0.067 (0.067–0.068) | +0.8% | 2 | 6.258 → 6.413 | 2.125 → 2.125 | +0.0 |
| Energy · heating | 9 | 0.056 (0.049–0.062) → 0.049 (0.046–0.051) | -11.2% | 4 | 6.410 → 6.585 | 2.094 → 2.062 | -16.0 |
| Energy · cooling | 8 | 0.049 (0.045–0.053) → 0.046 (0.046–0.047) | -3.1% | 5 | 6.199 → 6.725 | 2.094 → 2.078 | -16.0 |
| Ames · log price | 299 | 141.451 (130.811–144.652) → 65.464 (61.180–68.902) | -52.0% | 6 | 149.817 → 73.630 | 5.203 → 5.203 | +0.0 |
| dense-127 | 30 | 4.264 (4.218–4.756) → 4.221 (4.208–4.741) | -0.5% | 5 | 10.963 → 10.980 | 2.984 → 3.000 | +16.0 |
| dense-128 | 31 | 4.305 (4.238–4.367) → 2.096 (2.080–2.122) | -51.0% | 6 | 11.318 → 8.448 | 3.016 → 3.031 | +16.0 |
| dense-129 | 31 | 4.309 (3.974–4.369) → 2.126 (2.110–2.277) | -48.1% | 6 | 11.488 → 9.714 | 3.016 → 3.031 | +16.0 |
| dense-256 | 42 | 11.797 (11.678–11.967) → 5.612 (5.551–5.773) | -51.7% | 6 | 19.612 → 13.062 | 4.000 → 4.016 | +16.0 |
| dense-416 | 65 | 29.430 (28.823–29.521) → 13.734 (13.699–13.947) | -53.3% | 6 | 36.821 → 21.170 | 5.219 → 5.234 | +16.0 |
| dense-1024 | 289 | 291.775 (192.153–315.665) → 127.646 (90.574–149.630) | -55.7% | 6 | 301.179 → 136.028 | 9.891 → 9.891 | +0.0 |

Control increases above both 10% and 1 ms: none. These six alternating pairs on a shared host measure the native fit only. Prediction code and the sparse operator are the same in both builds.

[Decision rule](wide.md) · [Measurements](wide.json) · [Reproduction](README.md)
