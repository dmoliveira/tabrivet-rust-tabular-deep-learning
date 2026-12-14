| Input | Method | Embed ms ↓ | Predict ms ↓ | Both ms ↓ | Wall ms ↓ | Peak MiB ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Dense · 1 thread | Separate | 9.30 | 15.27 | 24.55 | 44.29 | 10.33 |
| Dense · 1 thread | Reuse | 9.25 | 6.49 | 15.72 | 35.34 | 10.32 |
| CSR · 1 thread | Separate | 7.92 | 14.00 | 21.91 | 36.53 | 8.07 |
| CSR · 1 thread | Reuse | 7.93 | 6.48 | 14.40 | 28.80 | 8.03 |
| CSR · 4 threads | Separate | 2.57 | 6.02 | 8.59 | 23.02 | 8.29 |
| CSR · 4 threads | Reuse | 2.35 | 4.09 | 6.46 | 20.84 | 8.27 |
