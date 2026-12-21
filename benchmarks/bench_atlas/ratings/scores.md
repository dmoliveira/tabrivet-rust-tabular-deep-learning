# MovieLens 100K · explicit rating predictions

**The factor model beat both controls on RMSE.**
It had lower test RMSE on 3/3 paired seeds against biases alone and 3/3 against the scalar network. The [rule](protocol.md) also requires a lower three-seed mean against each. This is a known holdout.

## Errors and ranking

| Model | Fits | RMSE ↓ | MAE ↓ | Known item RMSE ↓ | Cold item RMSE ↓ | NDCG@10 ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Bias only | 3 | 0.957785 | 0.756766 | 0.957222 | 1.230918 | 0.826216 |
| Bias + factors | 3 | 0.943831 | 0.743328 | 0.943184 | 1.252131 | 0.837286 |
| Scalar network | 3 | 0.955103 | 0.752092 | 0.954625 | 1.191159 | 0.827062 |
| XGBoost 3.4.1 | 3 | 1.060741 | 0.879369 | 1.060416 | 1.227927 | 0.809758 |
| sklearn ridge | 1 | 0.962057 | 0.763902 | 0.961653 | 1.164775 | 0.825477 |

The first two rows are fresh fits. The other three use the [original prediction files](../scores.md). Cells average metrics across seeds. Fit / validation / test: 68,000 / 12,000 / 20,000. All test users were known. The cold slice has only 36 ratings; the other 19,964 concern known movies. For a missing movie the new models use the fit mean plus the user bias.

On **unseen movies**, the factor model had higher RMSE than biases alone on all three seeds.

NDCG ranks **rated test movies only** for each user. Four or five stars count as relevant. Ties use the smaller movie ID. All 459 users count, including three with zero relevant movies. This does not measure retrieval from the full catalogue.

| Seed | Epoch · bias / factors | RMSE · bias / factors / network | Users vs bias ↓ / = / ↑ | Users vs network ↓ / = / ↑ |
|---|---:|---:|---:|---:|
| 42 | 35 / 25 | 0.957789 / 0.946130 / 0.955092 | 267 / 0 / 192 | 255 / 0 / 204 |
| 7 | 30 / 28 | 0.957740 / 0.944034 / 0.955302 | 284 / 0 / 175 | 269 / 0 / 190 |
| 123 | 36 / 26 | 0.957826 / 0.941329 / 0.954915 | 273 / 0 / 186 | 271 / 0 / 188 |

User counts compare per-user mean squared errors: lower, equal or higher with factors. Every rating has equal weight in the main RMSE. The user counts weight every user equally.

## Fresh costs

| Model | Solver ms | Whole fit ms | Fit peak MiB | Model KiB | Numeric workspace KiB |
|---|---|---|---|---|---:|
| Bias only | 22.748 (20.739–26.537) | 32.702 (28.329–765.722) | 4.172 (4.172–4.172) | 50.285 (50.273–50.302) | 306.02 |
| Bias + factors | 107.948 (106.685–109.934) | 118.332 (116.531–120.338) | 4.641 (4.641–4.641) | 1282.696 (1282.191–1282.958) | 1267.89 |

The longest fit took 765.722 ms (0 factors, seed 42). Its solver took 20.739 ms. The clocks do not separate the other costs of that process.

| Model | Restore ms | One p95 µs | Batch-64 p95 µs | Serve peak MiB | Zero ticks · one / batch |
|---|---|---|---|---|---:|
| Bias only | 0.180 (0.153–0.180) | 0.042 (0.042–0.042) | 0.291 (0.209–0.291) | 2.312 (2.312–2.328) | 719 / 0 |
| Bias + factors | 3.638 (3.622–3.664) | 0.042 (0.042–0.042) | 0.459 (0.459–0.500) | 3.844 (3.844–3.844) | 623 / 0 |

Darwin arm64, Python 3.12.16, one thread. Medians (ranges) over three seeds. Fit includes startup, mapped input, training, validation and saving JSON. Fresh serving processes timed 512 singles and 128 batches on mapped IDs after 64 warm-ups per size. Zeros are unresolved clock intervals, not free predictions. Worker peaks are separate high-water marks.

The timer recorded zero for 1,342 of 3,072 warm singles and 1 of six first calls. The single-call percentiles cannot resolve differences below a tick.

The collection took 2.038 s. The highest sampled group RSS was 56.59 MiB (samples: 1). Sampling can miss short peaks.

Python independently rebuilt all 192,000 validation and test scores from the six selected models (largest absolute difference 8.9e-16). Each retained the earliest validation minimum. The first call and both exported batches matched the full scores exactly.

[Design](protocol.md) · [Aggregates](ratings.json) · [Reproduction](README.md)
