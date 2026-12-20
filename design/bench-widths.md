| Split | Model | Test score | 1 row p95 µs ↓ | 64 rows p95 µs ↓ | Serve MiB ↓ |
|---|---|---:|---:|---:|---:|
| Cancer | XGBoost 3.4.1 | 0.99361 | 20.958 | 113.105 | 5.91 |
| Cancer | Scalar 64 | 0.99603 | 1.167 | 86.833 | 2.81 |
| Cancer | Scalar 32 | 0.99680 | 0.667 | 31.834 | 2.73 |
| Concrete · random | XGBoost 3.4.1 | 5.94398 | 15.500 | 86.166 | 5.66 |
| Concrete · random | Scalar 64 | 6.34477 | 1.000 | 77.959 | 2.73 |
| Concrete · random | Scalar 32 | 6.85243 | 0.542 | 21.042 | 2.69 |
| Concrete · random | Ramps 64 | 5.82916 | 1.292 | 101.355 | 2.88 |
| Concrete · random | Ramps 32 | 5.65120 | 0.750 | 35.354 | 2.83 |
| Concrete · grouped | XGBoost 3.4.1 | 5.19900 | 21.812 | 153.605 | 6.53 |
| Concrete · grouped | Scalar 64 | 5.57926 | 1.000 | 59.709 | 2.72 |
| Concrete · grouped | Scalar 32 | 5.93927 | 0.542 | 20.625 | 2.68 |
| Concrete · grouped | Ramps 64 | 5.53044 | 1.271 | 82.084 | 2.87 |
| Concrete · grouped | Ramps 32 | 5.41756 | 0.750 | 30.105 | 2.84 |
