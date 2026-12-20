# Fashion-MNIST · memory during split preparation

**Use checked byte blocks.**
Peak RSS fell in 4/4 pairs. Median peak 2,266.60 → 601.38 MiB (-73.5% paired). Median preparation 4.734 → 4.937 s (+2.8% paired). Percentages divide the median paired difference by the original median.

Each process reproduced the exact 51,000 / 9,000 / 10,000 rows, ordered IDs, class counts, schema, 155,216,395 CSV bytes and 280,000 label bytes. No missing values or feature matches across the checked boundaries.

| Pair | Reader | Preparation s ↓ | Peak MiB ↓ | After return MiB | Group sample MiB |
|---|---|---:|---:|---:|---:|
| 1 | original | 4.721 | 2,265.91 | 2,265.91 | 2,265.88 |
| 1 | byte | 5.074 | 600.88 | 600.88 | 600.81 |
| 2 | byte | 5.057 | 601.88 | 601.88 | 601.81 |
| 2 | original | 4.738 | 2,265.38 | 2,265.38 | 2,265.34 |
| 3 | original | 4.731 | 2,288.72 | 2,288.72 | 2,288.69 |
| 3 | byte | 4.674 | 603.16 | 603.16 | 603.12 |
| 4 | byte | 4.816 | 600.38 | 600.38 | 600.34 |
| 4 | original | 5.779 | 2,267.30 | 2,267.30 | 2,267.27 |

Peak covers the Python process through preparation, including imports. The next column is a single RSS reading after the split returned. Group samples can miss short peaks. These trials exclude model fitting, encoding and prediction. They cannot attribute the whole-job peak in [pass 002](002.md#run-log) to a single phase.

[Protocol](fashion.md) · [Measurements](fashion.json) · [Reproduction](README.md)
