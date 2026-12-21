# Native ridge · four classification splits

**Rust ridge beat the scalar network and XGBoost on Cancer and HAR.**
The two float64 solvers met the [agreement rule](classification.md) on 4/4 tasks. The comparison covers 16,604 test rows and 58,496 class margins. These holdouts were already known. Repeats measure costs, not generalization.

| Task | Metric | Scalar net | XGBoost | Old ridge | LSQR f64 | Rust ridge | Rust accuracy |
|---|---|---:|---:|---:|---:|---:|---:|
| Cancer | ROC-AUC ↑ | 0.996032 | 0.993607 | 0.997685 | 0.997685 | 0.997685 | 0.982456 |
| HAR | Macro-F1 ↑ | 0.939205 | 0.935813 | 0.968504 | 0.968504 | 0.968504 | 0.968103 |
| Bank | AP ↑ | 0.436577 | 0.466312 | 0.409911 | 0.410035 | 0.410035 | 0.893288 |
| ECG5000 | Macro-F1 ↑ | 0.429818 | 0.532902 | 0.498730 | 0.498730 | 0.498730 | 0.927778 |

The first two scores are [three-seed means](../scores.md). Old ridge used float32 LSQR at tolerance 1e-5. All ridge models have a free intercept and α=1. Margins are not probabilities.

XGBoost scored higher on Bank and ECG5000.

Across nine held-out HAR participants, Rust macro-F1 averaged 0.966343 (0.915641–1.000000). ECG recalls in ID order: 0.9924, 0.9566, 0.2907, 0.1257, 0.0000. The final class had just one fit example.

## Numerical checks

| Task | Max margin gap | Class changes vs LSQR / old | Worst residual Rust / LSQR | Rust buffers KiB | Pass? |
|---|---:|---:|---:|---:|---|
| Cancer | 3.29e-11 | 0 / 0 | 6.07e-12 / 5.91e-13 | 2.39 | Yes |
| HAR | 3.43e-08 | 0 / 0 | 9.93e-11 / 1.82e-11 | 87.94 | Yes |
| Bank | 7.43e-11 | 0 / 0 | 3.52e-11 / 1.3e-11 | 2.94 | Yes |
| ECG5000 | 7.14e-08 | 0 / 0 | 8.11e-11 / 2.94e-11 | 19.92 | Yes |

Residuals are recomputed from saved parameters. The largest absolute mean training error was 1.04e-16. The last column compares Rust to fresh LSQR. The older model is context only. Buffers exclude inputs and allocator overhead.

## Cost per process

Rust took less time for the whole fit on 3/4 splits and for the solver alone on 1/4. It had lower single-row p95 on 4/4 and lower batch p95 on 2/4. A reduction requires a lower median and at least two paired wins.

Cells show Rust / scikit-learn 1.8.0 medians (ranges) and Rust wins out of three matched pairs. Fit includes startup, reading the encoded rows and saving the model. Solver clocks exclude those steps. Memory is each process’s high-water RSS.

| Task | Fit ms | Solver ms | Fit MiB |
|---|---|---|---|
| Cancer | 7.527 (7.221–7.860) / 775.082 (766.452–813.264) · 3/3 | 0.632 (0.614–0.699) / 1.831 (1.731–2.064) · 3/3 | 2.266 (2.266–2.266) / 145.344 (145.219–145.484) · 3/3 |
| HAR | 28,383.224 (21,112.871–33,814.831) / 15,354.260 (11,938.478–15,679.092) · 0/3 | 28,359.479 (21,096.189–33,788.241) / 14,239.739 (11,116.349–14,352.620) · 0/3 | 52.656 (52.656–52.688) / 370.859 (370.812–371.531) · 3/3 |
| Bank | 83.379 (83.040–104.125) / 1,111.534 (975.830–1,447.674) · 3/3 | 74.406 (74.276–93.647) / 31.249 (29.049–33.768) · 0/3 | 20.016 (20.016–20.016) / 223.312 (223.297–223.375) · 3/3 |
| ECG5000 | 70.777 (48.648–70.918) / 888.404 (885.149–1,216.343) · 3/3 | 64.016 (43.373–64.061) / 24.921 (24.447–31.662) · 0/3 | 3.047 (3.047–3.047) / 145.891 (145.859–146.000) · 3/3 |

| Task | One p95 µs | Batch-64 p95 µs | Serve MiB |
|---|---|---|---|
| Cancer | 0.042 (0.042–0.042) / 16.208 (14.500–16.791) · 3/3 | 0.792 (0.792–0.833) / 17.167 (16.542–17.417) · 3/3 | 2.125 (2.125–2.141) / 145.406 (145.188–145.484) · 3/3 |
| HAR | 4.709 (3.417–5.125) / 19.875 (18.625–24.875) · 3/3 | 308.791 (256.000–322.125) / 44.750 (37.583–46.917) · 0/3 | 3.203 (3.203–3.250) / 145.359 (145.312–145.469) · 3/3 |
| Bank | 0.042 (0.042–0.083) / 18.542 (17.792–22.250) · 3/3 | 1.209 (1.209–1.583) / 27.334 (22.750–30.542) · 3/3 | 2.156 (2.156–2.156) / 145.359 (145.219–145.656) · 3/3 |
| ECG5000 | 0.833 (0.584–0.834) / 15.792 (14.667–28.167) · 3/3 | 49.417 (36.333–60.958) / 25.167 (23.250–32.208) · 0/3 | 2.406 (2.391–2.422) / 145.438 (145.406–146.156) · 3/3 |

Load + first adds model restoration and the first prediction within each serving process. It excludes startup and preparing probes. Test export times the whole separate scoring process. Serving includes Python calls for LSQR. Warm p95 uses nearest ranks after 64 warm-ups per size.

| Task | Load + first µs | Test export ms | Unresolved singles / batches (Rust · LSQR) |
|---|---|---|---|
| Cancer | 26.917 (23.000–30.958) / 209.167 (197.291–267.751) · 3/3 | 6.522 (5.526–7.241) / 776.993 (734.157–803.042) · 3/3 | 649 / 0 · 0 / 0 |
| HAR | 264.375 (263.291–339.417) / 1,112.666 (902.416–1,224.167) · 3/3 | 26.565 (24.066–30.040) / 1,311.067 (1,100.845–1,736.407) · 3/3 | 0 / 0 · 0 / 0 |
| Bank | 26.125 (25.959–48.709) / 223.166 (222.084–270.541) · 3/3 | 6.388 (6.241–7.684) / 954.595 (898.862–1,147.672) · 3/3 | 378 / 0 · 0 / 0 |
| ECG5000 | 89.875 (63.834–94.292) / 370.291 (366.334–594.418) · 3/3 | 12.413 (9.325–12.901) / 907.215 (868.709–1,104.049) · 3/3 | 0 / 0 · 0 / 0 |

One thread, Darwin arm64, Python 3.12.16. Of 12,288 timed singles and 3,072 batches, 1,027 and 0 respectively recorded zero ticks. All are included. The timer cannot distinguish costs below a tick.

Collection took 164.118 s, including preparation, the workers and verification. Peak sampled group RSS was 791.00 MiB over 158 samples. Sampling can miss short peaks.

[Protocol](classification.md) · [Aggregates](classification.json) · [Reproduction](README.md)
