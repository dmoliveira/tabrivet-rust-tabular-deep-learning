# HIGGS · formatting 11 million rows

**Keep the pandas writer.**
Rust reduced preparation time in 3/3 pairs. The median paired saving was 61.3% of median pandas time. Median parent peak plus the largest Rust formatter peak changed by +610.16 MiB against pandas alone.

The same verified gzip was decoded and clipped in 110 blocks per trial. Pandas parsed every CSV block back to float32. All 3,083,879,418 CSV bytes matched the earlier partition digests and all six test-label hashes agreed.

| Pair | Writer | Prepare s ↓ | Format s | Other prep s | Parent MiB | Child MiB | Group sample MiB | Free disk MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | pandas | 160.23 | 94.03 | 66.19 | 1,362.19 | — | 1,335.12 | 4,597.7 |
| 1 | rust | 66.43 | 7.56 | 58.87 | 1,774.56 | 1.98 | 1,774.56 | 4,302.2 |
| 2 | rust | 125.27 | 13.97 | 111.30 | 1,695.00 | 2.00 | 1,675.97 | 4,366.4 |
| 2 | pandas | 270.60 | 155.48 | 115.12 | 1,081.31 | — | 1,050.25 | 4,810.1 |
| 3 | pandas | 216.69 | 128.40 | 88.29 | 1,086.84 | — | 1,086.20 | 4,691.1 |
| 3 | rust | 83.96 | 9.27 | 74.69 | 1,575.47 | 2.00 | 1,568.52 | 5,505.2 |

Fresh processes in table order. Format includes the Rust pipe and process startup. Other preparation includes verification, decoding, readback, writes and hashes. Parent and formatter high-water marks may occur at different times. Group samples cover the entire job, including the single fit in pair 1.

The first Rust split reproduced all four validation losses, epoch 4, model content and the 500,000 test predictions from [pass 001](../bench_atlas/cycles/001.md). ROC-AUC 0.841557, accuracy 0.757552, log loss 0.488654. Fit 121.33 s; warm p95 0.750 µs for one row and 33.000 µs for 64. Trainer/server peaks 13.19/2.80 MiB. These clocks are outside preparation.

[Decision rule](format.md) · [Measurements](format.json) · [Reproduction](README.md)
