# Halving the hidden width · 15 new fits

[Protocol](compact.md) · [Deployment check](compact-serving.md) · [Measurements](compact.json) · [Replay](README.md)

Exploratory on known tests. Cancer uses ROC-AUC ↑, Concrete uses RMSE ↓ in MPa.
A loss flag means more than 0.001 lower mean AUC or more than 1% higher mean RMSE
at width 32. The two Concrete splits share source rows. Tree and ridge controls use
the scalar channels. See [the original scores](scores.md) for the wider networks.

## Test quality and training costs

Seed order: 42 / 7 / 123. Best validation checkpoint per seed. Report mean ± population SD;
Ridge has one fit. Wins compare 32 against 64 with the same inputs. Fit wall, peak RSS
and saved size are medians from separate runs. The slope changes in Ramps use 16 fitted bins.

| Split | Model | Test scores by seed | Mean ± SD | Accuracy ↑ | Log loss ↓ | Wins | Loss flag | Fit s | Fit MiB | Saved KiB |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| Cancer | XGBoost 3.4.1 | 0.99206 / 0.99372 / 0.99504 | 0.99361 ± 0.00122 | 0.95906 | 0.09635 | — | — | 0.070 | 14.28 | 108.30 |
| Cancer | Scalar 64 | 0.99570 / 0.99669 / 0.99570 | 0.99603 ± 0.00047 | 0.97661 | 0.07391 | — | — | 0.732 | 11.72 | 34.85 |
| Cancer | Scalar 32 | 0.99802 / 0.99603 / 0.99636 | 0.99680 ± 0.00087 | 0.97953 | 0.06755 | 2 | no | 0.791 | 11.38 | 14.97 |
| Cancer | Ridge | 0.99769 | 0.99769 | 0.98246 | — | — | — | 1.654 | 146.17 | 0.74 |
| Concrete · random | XGBoost 3.4.1 | 5.79865 / 6.07312 / 5.96018 | 5.94398 ± 0.11264 | — | — | — | — | 0.062 | 11.22 | 104.64 |
| Concrete · random | Scalar 64 | 6.78644 / 6.29404 / 5.95382 | 6.34477 ± 0.34180 | — | — | — | — | 0.821 | 11.25 | 22.10 |
| Concrete · random | Scalar 32 | 6.34185 / 7.39369 / 6.82174 | 6.85243 ± 0.42996 | — | — | 1 | yes | 0.982 | 10.97 | 7.71 |
| Concrete · random | Ramps 64 | 5.91933 / 5.56922 / 5.99892 | 5.82916 ± 0.18665 | — | — | — | — | 0.617 | 12.41 | 46.48 |
| Concrete · random | Ramps 32 | 5.55974 / 5.71793 / 5.67592 | 5.65120 ± 0.06690 | — | — | 2 | no | 0.868 | 11.62 | 20.73 |
| Concrete · random | Ridge | 9.74465 | 9.74465 | — | — | — | — | 3.225 | 145.69 | 0.57 |
| Concrete · grouped | XGBoost 3.4.1 | 5.28951 / 5.28695 / 5.02052 | 5.19900 ± 0.12620 | — | — | — | — | 0.106 | 12.53 | 286.91 |
| Concrete · grouped | Scalar 64 | 5.59775 / 5.56567 / 5.57438 | 5.57926 ± 0.01355 | — | — | — | — | 1.397 | 11.09 | 22.10 |
| Concrete · grouped | Scalar 32 | 5.93104 / 5.86857 / 6.01819 | 5.93927 ± 0.06136 | — | — | 0 | yes | 2.230 | 11.38 | 7.71 |
| Concrete · grouped | Ramps 64 | 5.09347 / 5.36709 / 6.13074 | 5.53044 ± 0.43893 | — | — | — | — | 0.483 | 11.88 | 45.96 |
| Concrete · grouped | Ramps 32 | 5.33384 / 5.28017 / 5.63867 | 5.41756 ± 0.15787 | — | — | 2 | no | 0.944 | 11.92 | 20.46 |
| Concrete · grouped | Ridge | 9.73890 | 9.73890 | — | — | — | — | 2.419 | 145.94 | 0.57 |

## Reading the serving tables

First 64 **validation** rows, one thread on Apple M5 Pro. Times in µs per request ↓.
Each model gets six fresh processes on Cancer and ten on each Concrete split per seed
and block. Take the median within seed, then across seeds. Paired Δ uses the median
within-round change in 64-row p95 relative to width 64. A useful cut requires ≥20%
and lower p95 on all three seeds. Faster than trees counts seeds beating in-place
XGBoost 3.4.1 at batch p95 in that block. Peak = serving process high-water RSS.
Compare within a block. Use the [paired kernel study](width64/) for the code change.

## Original Rust worker

| Split | Model | 64 p95 by seed · µs | 64 p95 | Paired Δ | Useful cut | Faster than trees | 64 p99 | 1 p95 | Peak MiB |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|
| Cancer | XGBoost 3.4.1 | 152.062 / 182.125 / 248.333 | 182.125 | — | — | — | 477.688 | 21.500 | 5.83 |
| Cancer | Scalar 64 | 147.583 / 101.250 / 124.770 | 124.770 | — | — | 3/3 | 564.062 | 1.520 | 2.82 |
| Cancer | Scalar 32 | 46.334 / 69.562 / 46.458 | 46.458 | -48.52% | yes | 3/3 | 157.375 | 0.875 | 2.74 |
| Concrete · random | XGBoost 3.4.1 | 90.375 / 74.292 / 79.874 | 79.874 | — | — | — | 177.479 | 12.750 | 5.66 |
| Concrete · random | Scalar 64 | 78.229 / 79.374 / 88.563 | 79.374 | — | — | 1/3 | 150.230 | 1.250 | 2.71 |
| Concrete · random | Scalar 32 | 28.312 / 27.562 / 31.584 | 28.312 | -61.26% | yes | 3/3 | 49.646 | 0.667 | 2.67 |
| Concrete · random | Ramps 64 | 111.980 / 128.895 / 123.000 | 123.000 | — | — | 0/3 | 245.875 | 1.730 | 2.88 |
| Concrete · random | Ramps 32 | 45.541 / 45.895 / 53.709 | 45.895 | -58.15% | yes | 3/3 | 99.980 | 1.000 | 2.81 |
| Concrete · grouped | XGBoost 3.4.1 | 135.750 / 192.667 / 202.020 | 192.667 | — | — | — | 445.271 | 20.500 | 6.54 |
| Concrete · grouped | Scalar 64 | 87.959 / 91.270 / 80.834 | 87.959 | — | — | 3/3 | 191.500 | 1.292 | 2.72 |
| Concrete · grouped | Scalar 32 | 29.792 / 35.375 / 31.834 | 31.834 | -58.38% | yes | 3/3 | 56.812 | 0.688 | 2.67 |
| Concrete · grouped | Ramps 64 | 156.167 / 129.708 / 125.416 | 129.708 | — | — | 2/3 | 244.438 | 1.770 | 2.89 |
| Concrete · grouped | Ramps 32 | 56.354 / 57.605 / 57.855 | 57.605 | -54.71% | yes | 3/3 | 165.270 | 0.959 | 2.81 |

## Optimized Rust worker

| Split | Model | 64 p95 by seed · µs | 64 p95 | Paired Δ | Useful cut | Faster than trees | 64 p99 | 1 p95 | Peak MiB |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|
| Cancer | XGBoost 3.4.1 | 113.105 / 120.541 / 110.438 | 113.105 | — | — | — | 151.917 | 20.958 | 5.91 |
| Cancer | Scalar 64 | 71.917 / 86.833 / 89.125 | 86.833 | — | — | 3/3 | 133.583 | 1.167 | 2.81 |
| Cancer | Scalar 32 | 28.416 / 32.834 / 31.834 | 31.834 | -53.38% | yes | 3/3 | 64.438 | 0.667 | 2.73 |
| Concrete · random | XGBoost 3.4.1 | 109.000 / 86.166 / 83.812 | 86.166 | — | — | — | 173.188 | 15.500 | 5.66 |
| Concrete · random | Scalar 64 | 101.500 / 77.959 / 71.542 | 77.959 | — | — | 3/3 | 290.541 | 1.000 | 2.73 |
| Concrete · random | Scalar 32 | 35.104 / 19.438 / 21.042 | 21.042 | -73.20% | yes | 3/3 | 40.021 | 0.542 | 2.69 |
| Concrete · random | Ramps 64 | 101.355 / 115.500 / 84.875 | 101.355 | — | — | 1/3 | 210.563 | 1.292 | 2.88 |
| Concrete · random | Ramps 32 | 35.354 / 29.812 / 39.749 | 35.354 | -55.66% | yes | 3/3 | 77.438 | 0.750 | 2.83 |
| Concrete · grouped | XGBoost 3.4.1 | 153.605 / 153.229 / 214.480 | 153.605 | — | — | — | 233.355 | 21.812 | 6.53 |
| Concrete · grouped | Scalar 64 | 60.334 / 59.709 / 57.041 | 59.709 | — | — | 3/3 | 87.563 | 1.000 | 2.72 |
| Concrete · grouped | Scalar 32 | 20.312 / 20.625 / 21.709 | 20.625 | -62.18% | yes | 3/3 | 35.520 | 0.542 | 2.68 |
| Concrete · grouped | Ramps 64 | 82.084 / 77.479 / 83.167 | 82.084 | — | — | 3/3 | 103.729 | 1.271 | 2.87 |
| Concrete · grouped | Ramps 32 | 37.041 / 29.395 / 30.105 | 30.105 | -58.45% | yes | 3/3 | 55.541 | 0.750 | 2.84 |
