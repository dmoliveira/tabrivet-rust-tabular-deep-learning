# HIGGS · dense and CSR inputs to the online classifier

**Dense met the pilot adoption rule.**
Worker RSS was lower in 4/4 pairs. Median paired saving: 1,073.44 MiB (44.5% of the CSR median). Clocks exceeding both slowdown limits: none.

| Layout | Worker peak MiB | Fit s | Inference ms | Whole process s |
|---|---:|---:|---:|---:|
| CSR | 2,411.531 (2,411.531–2,411.547) | 14.911 (14.653–16.093) | 123.483 (114.262–133.042) | 15.885 (15.582–17.111) |
| Dense | 1,338.094 (1,338.094–1,338.109) | 14.897 (14.352–15.739) | 123.909 (118.286–133.162) | 15.414 (14.851–16.282) |

Medians (ranges) over four fresh processes per layout. Each fits one shuffled epoch on 10 million rows, validates on 500,000 and scores 500,000 in one probability call. Whole-process wall includes the binary handoff, matrix construction and output. The input file is decoded once outside those clocks.

| Pair | First | Worker MiB · CSR → dense | Fit s · CSR → dense | Inference ms · CSR → dense |
|---|---|---:|---:|---:|
| 1 | csr | 2,411.547 → 1,338.094 | 15.130 → 14.534 | 127.685 → 118.286 |
| 2 | dense | 2,411.531 → 1,338.109 | 14.692 → 14.352 | 114.262 → 118.958 |
| 3 | csr | 2,411.531 → 1,338.094 | 14.653 → 15.261 | 119.281 → 133.162 |
| 4 | dense | 2,411.531 → 1,338.094 | 16.093 → 15.739 | 133.042 → 128.859 |

The eight fits matched all 994 parameters and both losses. Every export matched the retained pass 003 worker byte for byte. ROC-AUC 0.764671453, accuracy 0.697188 (348,594 correct), log loss 0.579182628.

The replay took 195.34 s including decoding, the reference and all eight fits. The largest group sample was 2,648.64 MiB including the driver, separate from the worker high-water marks. This measures only the native pilot worker. XGBoost and sklearn still prepare their own matrices in a full pass.

[Protocol](layout.md) · [Measurements](layout.json) · [Reproduction](README.md#compare-pilot-layouts)
