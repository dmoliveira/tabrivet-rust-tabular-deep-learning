# MovieLens 100K · predicting ratings for unseen movies

**Personal genres beat both controls on blocked RMSE.**
Each movie was absent from both fit and validation in the block where it was scored. The five blocks cover 20,000 ratings of 1,410 movies by 459 users per seed. The training sets overlap. These are known ratings, not a catalogue retrieval test.

| Method | Pooled RMSE ↓ | MAE ↓ | Equal-movie MSE ↓ | Ordinary cold RMSE ↓ |
|---|---:|---:|---:|---:|
| User only | 1.081578 | 0.881290 | 1.320272 | 1.252131 |
| Global genres | 1.066428 | 0.856585 | 1.348876 | 1.356071 |
| Personal genres | 1.048904 | 0.840402 | 1.255401 | 1.172900 |

Cells average three seed scores. Pooled errors count each rating once. Equal-movie MSE weights each movie equally. The last column uses the original split: just 36 ratings of 36 unseen movies from 15 users. The other 19,964 predictions were byte-identical to the [original factor scores](scores.md) on each seed.

Across all 20,000 ratings on the **ordinary split**, mean RMSE was 0.943831 with the user fallback, 0.944089 with global genres and 0.943648 with personal genres. Only 0.18% of the ratings used the fallback.

## Personal genres versus each control

| Control | Seeds won | Blocks won | Lower / tied / higher user MSE (42 · 7 · 123) |
|---|---:|---:|---|
| User only | 3/3 | 5/5 | 339 / 0 / 120 · 335 / 0 / 124 · 338 / 0 / 121 |
| Global genres | 3/3 | 5/5 | 307 / 0 / 152 · 307 / 0 / 152 · 311 / 0 / 148 |

The [rule](cold-items.md#decision) requires lower mean pooled RMSE and at least two seed and four block wins against each control. Block wins compare mean RMSE across seeds. The ordinary cold slice is descriptive only.

| Block | Test ratings | User only ↓ | Global genres ↓ | Personal genres ↓ |
|---|---:|---:|---:|---:|
| 0 | 3,916 | 1.113302 | 1.106237 | 1.086621 |
| 1 | 3,930 | 1.052427 | 1.032724 | 1.019382 |
| 2 | 4,013 | 1.076023 | 1.057853 | 1.040303 |
| 3 | 4,318 | 1.076897 | 1.062158 | 1.046377 |
| 4 | 3,823 | 1.089232 | 1.072750 | 1.051333 |

## Cost on the five held-out blocks

Median (range) over 15 fits or serving processes per method. Fit includes training, validation, computing both kinds of genre offsets and saving both models. Serving uses mapped inputs, loading either the factor model or the standalone genre table.

| Whole fit ms | Factor fit ms | Genre table ms | Fit peak MiB |
|---:|---:|---:|---:|
| 123.681 (97.435–138.592) | 107.649 (84.309–119.969) | 0.742 (0.675–0.972) | 4.578 (4.500–4.875) |

| Method | Saved KiB | Load + first µs | Single p95 µs | Batch-64 p95 µs | Serve peak MiB |
|---|---:|---:|---:|---:|---:|
| User only | 1120.867 (1117.618–1123.337) | 3592.458 (3489.083–4111.917) | 0.042 (0.042–0.042) | 0.209 (0.167–0.292) | 3.875 (3.828–3.969) |
| Personal genres | 367.043 (351.855–367.745) | 1129.667 (1017.417–1419.375) | 0.042 (0.042–0.042) | 0.334 (0.334–0.458) | 2.812 (2.781–2.859) |

After 64 warm-ups per size, 6,161 of 15,360 singles and 0 of 3,840 batches took zero ticks, as did 4 of 30 first calls. Nearest ranks include unresolved intervals. All p95s resolved. Differences below a timer tick are not measurable.

The full collection, including the ordinary split, took 6.028 s. The largest process-group sample was 111.78 MiB. One thread, Darwin arm64, Python 3.12.16.

[Protocol](cold-items.md) · [Measurements](cold-items.json) · [Reproduction](README.md)
