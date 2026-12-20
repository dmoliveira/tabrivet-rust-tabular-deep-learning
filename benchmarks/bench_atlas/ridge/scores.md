# Native ridge · eight regression splits

Rust ridge beat both the scalar network and XGBoost on **2/2 Energy targets**. The scalar network had lower error on 6/6 remaining splits. Both Energy targets share the same three held-out building geometries. All tests were already known.

All **28,681 test predictions** across eight splits agreed with the float64 LSQR control within the [preset tolerances](protocol.md). Three repeats per engine gave identical model and prediction hashes within each engine. These repeats measure costs, not uncertainty over new samples.

## Prediction error

Lower is better. The first three columns of scores come from the [original study](../scores.md). Network and XGBoost 3.4.1 scores are three-seed means. The old ridge control used float32 LSQR with a looser stopping rule. The last two columns are fresh deterministic fits.

| Split | Fit / test | Error | Scalar net | Trees | Old ridge | LSQR f64 | Rust ridge |
|---|---:|---|---:|---:|---:|---:|---:|
| MovieLens 100K | 68,000 / 20,000 | RMSE ↓ | 0.955103 | 1.060741 | 0.962057 | 0.962056 | 0.962056 |
| Bike Sharing | 11,817 / 3,476 | MAE ↓ | 104.650514 | 63.292410 | 160.663134 | 160.663137 | 160.663137 |
| Housing | 14,035 / 4,128 | RMSE ↓ | 60,731.111542 | 46,908.150386 | 69,951.938365 | 69,951.933612 | 69,951.933612 |
| Concrete · random | 696 / 206 | RMSE ↓ | 6.344770 | 5.943980 | 9.744652 | 9.744653 | 9.744653 |
| Concrete · grouped | 674 / 195 | RMSE ↓ | 5.579265 | 5.198996 | 9.738904 | 9.738900 | 9.738900 |
| Energy · heating | 448 / 192 | RMSE ↓ | 5.271907 | 12.844339 | 3.866387 | 3.866398 | 3.866398 |
| Energy · cooling | 448 / 192 | RMSE ↓ | 5.985386 | 12.064427 | 4.195073 | 4.195057 | 4.195057 |
| Ames · log price | 992 / 292 | RMSE ↓ | 0.141908 | 0.138821 | 0.150417 | 0.150430 | 0.150430 |

MovieLens uses two-hot CSR and α=10. The seven dense tasks use α=1. Both solvers fit the original scalar channels with a free intercept. Bike scores hourly rentals, Housing dollars, Concrete MPa and Ames log prices.

## Cost per process

Rust took less time from process start through model export on 8/8 splits. Timing only the solver, Rust met the reduction rule on 6/8. Exceptions: Housing, Ames · log price.

Darwin arm64, one thread, Python 3.12.16, NumPy 2.3.5, SciPy 1.18.1, scikit-learn 1.8.0. Cells show **Rust / LSQR** medians (min–max) and the number of pairs where Rust was lower. Count a reduction only with a lower median and at least two wins.

Fit wall includes imports, loading the encoded data and writing the model. Solver time covers just the fit call, including its internal allocations. RSS is process high-water memory. Solver workspace counts Rust’s five numeric buffers only.

| Split | Solver ms | Fit wall ms | Fit peak MiB |
|---|---:|---:|---:|
| MovieLens 100K | 11.661 (11.268–15.024) / 33.018 (21.875–33.124) · 3/3 | 20.091 (19.898–33.975) / 1,454.241 (1,170.603–1,491.792) · 3/3 | 6.12 (6.11–6.42) / 153.55 (151.39–155.05) · 3/3 |
| Bike Sharing | 1.069 (0.927–1.250) / 3.060 (1.888–3.482) · 3/3 | 9.457 (9.236–11.663) / 1,560.408 (1,536.848–2,077.453) · 3/3 | 3.34 (3.31–3.44) / 148.03 (147.84–148.11) · 3/3 |
| Housing | 4.582 (4.085–4.766) / 4.227 (3.653–4.475) · 1/3 | 15.149 (14.447–15.772) / 1,653.473 (1,287.529–1,678.098) · 3/3 | 4.52 (4.50–4.66) / 152.34 (151.67–152.36) · 3/3 |
| Concrete · random | 0.077 (0.062–0.077) / 1.129 (1.032–1.214) · 3/3 | 8.405 (7.199–9.472) / 1,494.888 (1,423.359–1,622.851) · 3/3 | 2.11 (2.11–2.14) / 146.06 (145.86–146.20) · 3/3 |
| Concrete · grouped | 0.059 (0.055–0.060) / 0.852 (0.796–1.039) · 3/3 | 7.261 (7.150–8.973) / 1,196.969 (1,183.046–1,291.952) · 3/3 | 2.14 (2.11–2.14) / 145.70 (145.39–145.72) · 3/3 |
| Energy · heating | 0.057 (0.052–0.078) / 0.932 (0.856–1.252) · 3/3 | 8.640 (8.269–9.254) / 1,288.322 (1,282.069–1,431.794) · 3/3 | 2.08 (2.06–2.09) / 145.70 (145.66–145.94) · 3/3 |
| Energy · cooling | 0.040 (0.040–0.040) / 0.825 (0.793–1.182) · 3/3 | 6.764 (6.656–15.968) / 1,271.896 (1,219.079–2,059.102) · 3/3 | 2.08 (2.06–2.09) / 145.58 (145.17–146.03) · 3/3 |
| Ames · log price | 145.962 (138.723–159.989) / 23.212 (20.238–28.520) · 0/3 | 156.117 (148.203–171.855) / 1,565.840 (1,329.485–1,857.590) · 3/3 | 5.20 (5.20–5.20) / 154.77 (153.95–154.80) · 3/3 |

Warm p95 is per request, including the Python call for LSQR. Each process timed 512 rotating single rows and 128 batches of 64 after 64 warm-ups per size. No parsing or file I/O in the request clock.

| Split | One row µs | 64 rows µs | Serving peak MiB |
|---|---:|---:|---:|
| MovieLens 100K | 0.042 (0.042–0.042) / 19.667 (15.375–74.791) · 3/3 | 0.125 (0.125–0.167) / 29.583 (20.959–32.958) · 3/3 | 2.19 (2.19–2.20) / 145.75 (145.39–145.75) · 3/3 |
| Bike Sharing | 0.042 (0.042–0.042) / 23.709 (22.875–45.500) · 3/3 | 0.292 (0.250–0.334) / 25.708 (17.833–25.834) · 3/3 | 2.06 (2.05–2.06) / 145.30 (145.23–146.11) · 3/3 |
| Housing | 0.084 (0.042–0.084) / 39.208 (25.667–78.542) · 3/3 | 0.625 (0.542–0.709) / 39.416 (39.375–57.417) · 3/3 | 2.08 (2.06–2.08) / 145.91 (145.58–146.19) · 3/3 |
| Concrete · random | 0.042 (0.042–0.042) / 28.917 (19.875–43.209) · 3/3 | 0.334 (0.250–0.375) / 24.917 (21.167–47.417) · 3/3 | 2.06 (2.06–2.08) / 146.25 (146.06–146.36) · 3/3 |
| Concrete · grouped | 0.042 (0.042–0.042) / 17.666 (15.959–19.500) · 3/3 | 0.250 (0.250–0.292) / 22.625 (16.708–29.333) · 3/3 | 2.06 (2.05–2.06) / 145.97 (145.31–146.06) · 3/3 |
| Energy · heating | 0.042 (0.042–0.042) / 36.125 (34.084–46.625) · 3/3 | 0.292 (0.250–0.292) / 56.792 (42.584–58.584) · 3/3 | 2.05 (2.05–2.06) / 145.80 (145.67–146.09) · 3/3 |
| Energy · cooling | 0.042 (0.042–0.042) / 62.000 (20.333–76.666) · 3/3 | 0.250 (0.250–0.292) / 38.667 (23.709–152.000) · 3/3 | 2.06 (2.06–2.08) / 145.94 (145.55–147.00) · 3/3 |
| Ames · log price | 0.458 (0.375–0.500) / 34.333 (17.209–71.459) · 3/3 | 20.459 (19.500–23.375) / 35.250 (32.959–36.042) · 3/3 | 2.42 (2.41–2.42) / 145.77 (145.41–145.80) · 3/3 |

* Rust: 2,324/12,288 singles and 0/3,072 batches measured zero nanoseconds.
* LSQR: 0/12,288 singles and 0/3,072 batches measured zero nanoseconds.

The timer could not resolve these calls. All samples count toward the percentiles. A p95 close to one clock tick cannot resolve smaller differences.

## Numerical agreement

The residual is the relative normal-equation residual, recomputed with NumPy/SciPy from the saved model. Maximum absolute differences are in the original target units.

| Split | Columns | Workspace B | Steps Rust / LSQR | Residual Rust / LSQR | Max test difference |
|---|---:|---:|---:|---:|---:|
| MovieLens 100K | 2,569 | 102,760 | 66 / 72 | 9.81e-11 / 1.24e-11 | 6.56446e-10 |
| Bike Sharing | 14 | 560 | 7 / 7 | 1.19e-14 / 3.31e-15 | 2.27374e-12 |
| Housing | 23 | 920 | 16 / 17 | 2.23e-11 / 7.1e-14 | 1.52408e-05 |
| Concrete · random | 16 | 640 | 8 / 8 | 2.2e-15 / 1.17e-15 | 9.9476e-14 |
| Concrete · grouped | 16 | 640 | 8 / 8 | 1.64e-14 / 1.53e-14 | 8.81073e-13 |
| Energy · heating | 16 | 640 | 9 / 9 | 1.85e-13 / 2.09e-13 | 1.30171e-11 |
| Energy · cooling | 16 | 640 | 8 / 9 | 9.45e-11 / 7.36e-14 | 1.50315e-10 |
| Ames · log price | 416 | 16,640 | 299 / 356 | 8.04e-11 / 1.69e-12 | 3.63303e-09 |

[Replay instructions](README.md) · [Aggregate measurements](results.json)
