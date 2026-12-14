| Table | Scale | Loss | p50 µs ↓ | p95 µs ↓ | p99 µs ↓ | Rows/s ↑ | Peak MiB ↓ |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Auto MPG · original | Standard | MSE | 0.292 | 0.334 | 0.375 | 3028773 | 2.58 |
| Auto MPG · original | Standard | cutoff 0.5 | 0.292 | 0.333 | 0.375 | 3098934 | 2.56 |
| Auto MPG · original | Standard | cutoff 1 | 0.292 | 0.334 | 0.375 | 3014697 | 2.56 |
| Auto MPG · original | Standard | cutoff 2 | 0.292 | 0.334 | 0.375 | 3038398 | 2.56 |
| Auto MPG · original | Raw | XGBoost | 15.583 | 18.541 | 38.000 | 60767 | 10.06 |
| Auto MPG · original | Robust | MSE | 0.291 | 0.292 | 0.334 | 3226240 | 2.56 |
| Auto MPG · original | Robust | cutoff 0.5 | 0.291 | 0.292 | 0.334 | 3239086 | 2.56 |
| Auto MPG · original | Robust | cutoff 1 | 0.291 | 0.292 | 0.334 | 3248116 | 2.58 |
| Auto MPG · original | Robust | cutoff 2 | 0.291 | 0.292 | 0.334 | 3223814 | 2.58 |
| Auto MPG · 14 altered | Standard | MSE | 0.291 | 0.333 | 0.375 | 3182897 | 2.56 |
| Auto MPG · 14 altered | Standard | cutoff 0.5 | 0.292 | 0.375 | 0.417 | 2953701 | 2.59 |
| Auto MPG · 14 altered | Standard | cutoff 1 | 0.250 | 0.292 | 0.333 | 3349803 | 2.55 |
| Auto MPG · 14 altered | Standard | cutoff 2 | 0.291 | 0.292 | 0.375 | 3139143 | 2.58 |
| Auto MPG · 14 altered | Raw | XGBoost | 4.375 | 5.083 | 7.084 | 221028 | 5.97 |
| Auto MPG · 14 altered | Robust | MSE | 0.500 | 0.542 | 0.583 | 1566958 | 2.58 |
| Auto MPG · 14 altered | Robust | cutoff 0.5 | 0.542 | 0.625 | 0.667 | 1584378 | 2.59 |
| Auto MPG · 14 altered | Robust | cutoff 1 | 0.583 | 0.666 | 0.709 | 1426330 | 2.62 |
| Auto MPG · 14 altered | Robust | cutoff 2 | 0.666 | 0.709 | 0.791 | 989927 | 2.58 |
| Abalone · original | Standard | MSE | 0.667 | 0.792 | 0.834 | 1242352 | 2.73 |
| Abalone · original | Standard | cutoff 0.5 | 0.792 | 0.875 | 0.958 | 1159964 | 2.75 |
| Abalone · original | Standard | cutoff 1 | 0.792 | 0.875 | 0.958 | 1106817 | 2.77 |
| Abalone · original | Standard | cutoff 2 | 0.791 | 0.875 | 0.917 | 1159202 | 2.77 |
| Abalone · original | Raw | XGBoost | 12.666 | 41.042 | 324.208 | 30909 | 7.00 |
| Abalone · original | Robust | MSE | 0.625 | 0.666 | 0.709 | 1480303 | 2.77 |
| Abalone · original | Robust | cutoff 0.5 | 0.584 | 0.625 | 0.750 | 1465864 | 2.77 |
| Abalone · original | Robust | cutoff 1 | 0.584 | 0.625 | 0.750 | 1514855 | 2.77 |
| Abalone · original | Robust | cutoff 2 | 0.625 | 0.667 | 0.709 | 1479308 | 2.78 |
| Abalone · 122 altered | Standard | MSE | 0.958 | 1.042 | 1.084 | 949750 | 2.75 |
| Abalone · 122 altered | Standard | cutoff 0.5 | 0.792 | 0.875 | 0.917 | 1149530 | 2.75 |
| Abalone · 122 altered | Standard | cutoff 1 | 0.792 | 0.834 | 0.917 | 1166935 | 2.73 |
| Abalone · 122 altered | Standard | cutoff 2 | 0.791 | 0.834 | 0.917 | 1166980 | 2.72 |
| Abalone · 122 altered | Raw | XGBoost | 11.417 | 12.375 | 20.292 | 83739 | 6.12 |
| Abalone · 122 altered | Robust | MSE | 0.792 | 0.833 | 0.917 | 1141048 | 2.75 |
| Abalone · 122 altered | Robust | cutoff 0.5 | 0.792 | 0.834 | 0.917 | 937731 | 2.77 |
| Abalone · 122 altered | Robust | cutoff 1 | 0.791 | 0.833 | 0.916 | 1145093 | 2.77 |
| Abalone · 122 altered | Robust | cutoff 2 | 0.792 | 0.833 | 0.917 | 1159717 | 2.77 |
