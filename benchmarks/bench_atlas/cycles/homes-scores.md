# Housing and Ames · serving the same saved models

Six alternating pairs per model, original worker → pass 002 worker. The screen requires a p95 increase of at least 25% and 1 µs for one row or 10 µs for 64. Both limits must hold on the median of model medians, on most models and in most pairs in each order.

| Flag | Rows | Median p95 µs ↓ | Models | Original first | 002 first | Reproduced? |
|---|---:|---|---:|---:|---:|---|
| Housing · XGBoost | 1 | 18.708 → 18.729 | 0/3 | 2/9 | 0/9 | No |
| Housing · XGBoost | 64 | 209.917 → 200.625 | 0/3 | 0/9 | 0/9 | No |
| Ames · XGBoost | 64 | 294.062 → 352.083 | 0/3 | 2/9 | 2/9 | No |
| Ames · sklearn ridge | 64 | 26.625 → 23.896 | 0/1 | 0/3 | 1/3 | No |

| Model | Single p95 µs (range) | Batch-64 p95 µs (range) | Worker peak MiB |
|---|---|---|---|
| housing-tree-42 | 16.812 (14.667–23.250) → 17.000 (13.709–49.917) | 218.729 (171.125–245.250) → 200.625 (152.375–260.666) | 9.547 → 9.555 |
| housing-tree-7 | 18.708 (14.125–37.334) → 18.729 (14.334–35.375) | 209.917 (149.417–279.417) → 197.542 (133.917–290.375) | 9.562 → 9.562 |
| housing-tree-123 | 19.709 (13.042–25.458) → 18.792 (15.167–44.959) | 207.750 (143.542–263.583) → 208.188 (135.917–251.791) | 9.531 → 9.578 |
| ames-tree-42 | 18.688 (13.167–28.125) → 16.563 (13.167–19.250) | 284.271 (208.334–367.000) → 352.083 (211.083–450.458) | 8.180 → 8.242 |
| ames-tree-7 | 15.042 (10.542–21.666) → 16.834 (11.916–21.167) | 294.062 (173.208–366.750) → 266.792 (220.709–412.583) | 7.945 → 7.773 |
| ames-tree-123 | 19.001 (13.458–26.667) → 29.979 (13.167–90.916) | 379.270 (213.167–475.791) → 358.396 (269.333–422.000) | 8.945 → 8.820 |
| ames-linear | 18.125 (16.125–22.000) → 17.188 (11.000–76.459) | 26.625 (21.542–29.292) → 23.896 (15.917–53.584) | 145.898 → 145.883 |

All 84 processes reproduced their 129 saved outputs byte for byte. The largest Ames ridge difference against the full test export was 9.5367431640625e-07, within the original tolerance. The 53,760 timed requests include the Python boundary or a fresh DMatrix. Each range spans six process p95s. Other request sizes are descriptive. A negative result cannot establish equivalence or explain a previous slowdown.

[Protocol](homes.md) · [Measurements](homes.json) · [Reproduction](README.md)
