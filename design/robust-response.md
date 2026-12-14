| Table | Labels | Model | p50 µs ↓ | p95 µs ↓ | p99 µs ↓ | Rows/s ↑ | Peak MiB ↓ |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Auto MPG | Original | MSE | 0.458 | 0.500 | 0.583 | 1952632 | 2.58 |
| Auto MPG | Original | δ 0.25 | 0.291 | 0.292 | 0.334 | 3249391 | 2.56 |
| Auto MPG | Original | δ 0.5 | 0.291 | 0.292 | 0.375 | 3245173 | 2.56 |
| Auto MPG | Original | δ 1 | 0.291 | 0.292 | 0.375 | 3354252 | 2.55 |
| Auto MPG | Original | XGBoost | 13.834 | 14.708 | 18.667 | 71246 | 9.78 |
| Auto MPG | Altered | MSE | 0.291 | 0.333 | 0.375 | 3222558 | 2.56 |
| Auto MPG | Altered | δ 0.25 | 0.250 | 0.292 | 0.375 | 3329494 | 2.56 |
| Auto MPG | Altered | δ 0.5 | 0.250 | 0.292 | 0.334 | 3298380 | 2.56 |
| Auto MPG | Altered | δ 1 | 0.291 | 0.292 | 0.334 | 3293355 | 2.56 |
| Auto MPG | Altered | XGBoost | 4.333 | 4.542 | 5.250 | 225336 | 5.98 |
| Abalone | Original | MSE | 0.291 | 0.333 | 0.375 | 3260294 | 2.73 |
| Abalone | Original | δ 0.25 | 0.291 | 0.292 | 0.334 | 3288348 | 2.73 |
| Abalone | Original | δ 0.5 | 0.291 | 0.292 | 0.375 | 3252826 | 2.73 |
| Abalone | Original | δ 1 | 0.291 | 0.292 | 0.334 | 3271582 | 2.73 |
| Abalone | Original | XGBoost | 5.459 | 5.792 | 6.916 | 178979 | 6.92 |
| Abalone | Altered | MSE | 0.291 | 0.292 | 0.375 | 3240047 | 2.73 |
| Abalone | Altered | δ 0.25 | 0.291 | 0.292 | 0.375 | 3203630 | 2.75 |
| Abalone | Altered | δ 0.5 | 0.291 | 0.292 | 0.375 | 3252914 | 2.73 |
| Abalone | Altered | δ 1 | 0.291 | 0.292 | 0.334 | 3282230 | 2.73 |
| Abalone | Altered | XGBoost | 4.292 | 4.541 | 5.291 | 229306 | 6.08 |
