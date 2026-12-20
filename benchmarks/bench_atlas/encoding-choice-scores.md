# Choosing scalar inputs or ramps on validation

[Selection rule](encoding-choice.md) · [Original fits](results.json) · [Splits and costs](../bench-atlas-protocol.md)

Validation picked ramps on **6 of 6 splits**. The choice beat scalar inputs on **6** and XGBoost on **1** (Forest Cover). A gain requires a better test mean and wins on at least two matched seeds.

Every split chose the same encoding, so this replay cannot show whether validation would protect against a harmful switch. The tests were already known. The two Concrete splits share rows.

## What did validation pick?

Compare the mean loss at the selected checkpoints for seeds 42, 7 and 123. Lower wins; ties keep scalar inputs. A flip means dropping one seed changes the choice. These checks reuse the same validation rows.

| Split | Fit / validation / test | Loss ↓ | Scalar | Ramps | Ramp wins | Choice | Flips |
|---|---:|---|---:|---:|---:|---|---:|
| Bank | 30,742 / 5,426 / 9,043 | Log loss | 0.28289 | 0.27924 | 3/3 | Ramps | 0/3 |
| Forest Cover | 395,087 / 69,722 / 116,203 | Log loss | 0.34510 | 0.24555 | 3/3 | Ramps | 0/3 |
| Bike Sharing | 11,817 / 2,086 / 3,476 | RMSE | 144.47652 | 86.40266 | 3/3 | Ramps | 0/3 |
| Housing | 14,035 / 2,477 / 4,128 | RMSE | 60,437.69 | 54,269.46 | 3/3 | Ramps | 0/3 |
| Concrete · random | 696 / 128 / 206 | RMSE | 6.16854 | 5.22963 | 3/3 | Ramps | 0/3 |
| Concrete · grouped | 674 / 161 / 195 | RMSE | 5.81010 | 5.33797 | 3/3 | Ramps | 0/3 |

## How often did that choice win on test?

Mean ± population SD over the three fits. XGBoost 3.4.1 used the same seeds. The sklearn 1.8.0 ridge control ran once. The last two columns show the selected encoding’s paired wins; **bold** counts also meet the gain rule.

| Split | Metric | Scalar | Ramps | XGBoost | sklearn | vs scalar | vs XGBoost |
|---|---|---:|---:|---:|---:|---:|---:|
| Bank | AP ↑ | 0.43658 ± 0.00254 | 0.43967 ± 0.00018 | 0.46631 ± 0.00239 | 0.40991 | **2/3** | 0/3 |
| Forest Cover | Accuracy ↑ | 0.85986 ± 0.00083 | 0.90315 ± 0.00093 | 0.81410 ± 0.00179 | 0.69989 | **3/3** | **3/3** |
| Bike Sharing | MAE ↓ | 104.65051 ± 4.22533 | 63.93685 ± 0.03575 | 63.29241 ± 1.22297 | 160.66313 | **3/3** | 1/3 |
| Housing | RMSE ↓ | 60,731.11 ± 503.25960 | 52,683.55 ± 189.03183 | 46,908.15 ± 170.00157 | 69,951.94 | **3/3** | 0/3 |
| Concrete · random | RMSE ↓ | 6.34477 ± 0.34180 | 5.82916 ± 0.18665 | 5.94398 ± 0.11264 | 9.74465 | **2/3** | 1/3 |
| Concrete · grouped | RMSE ↓ | 5.57926 ± 0.01355 | 5.53044 ± 0.43893 | 5.19900 ± 0.12620 | 9.73890 | **2/3** | 1/3 |

On random Concrete, the lower mean RMSE hides two losses to XGBoost. On Bike the search used RMSE but the test measures MAE; on Bank it used log loss but the test measures average precision.

## What did the search cost?

Sum the original single-thread fit walls, including CSV scans and checkpoint writes. RSS is the largest trainer peak, not the sum. These fits ran in separate processes; the totals do not time the `tune` command.

| Split | Scalar · 3 fits (s) | Search · 6 fits (s) | Extra s | Scalar MiB | Search MiB |
|---|---:|---:|---:|---:|---:|
| Bank | 5.628 | 11.822 | 6.194 | 12.47 | 13.39 |
| Forest Cover | 62.850 | 163.257 | 100.407 | 13.73 | 17.31 |
| Bike Sharing | 4.015 | 7.737 | 3.722 | 12.11 | 12.61 |
| Housing | 3.854 | 8.621 | 4.767 | 12.12 | 13.89 |
| Concrete · random | 2.952 | 4.734 | 1.782 | 11.47 | 12.59 |
| Concrete · grouped | 4.063 | 5.902 | 1.840 | 11.50 | 12.12 |

## Which model would ship?

Use seed **42**, the first listed seed, for both columns. Each pair reads **scalar → selected**. Times are warm p95 per encoded request over 512 singles and 128 batches. Lower cost is better. Each model ran in its own process on a shared host.

| Split | Test score | File KiB | Serve MiB | 1 row µs | 64 rows µs |
|---|---:|---:|---:|---:|---:|
| Bank | 0.43434 → 0.43954 | 37.379 → 51.504 | 2.812 → 2.859 | 1.125 → 1.334 | 58.208 → 74.000 |
| Forest Cover | 0.86091 → 0.90329 | 49.605 → 88.496 | 2.891 → 3.203 | 2.000 → 3.291 | 304.167 → 671.458 |
| Bike Sharing | 98.94600 → 63.90834 | 21.543 → 29.809 | 2.703 → 2.734 | 1.250 → 1.125 | 60.334 → 60.750 |
| Housing | 60,502.61 → 52,420.92 | 24.059 → 55.895 | 2.719 → 2.922 | 0.792 → 1.417 | 47.250 → 75.375 |
| Concrete · random | 6.78644 → 5.91933 | 22.098 → 46.480 | 2.719 → 2.859 | 1.209 → 1.750 | 118.416 → 121.834 |
| Concrete · grouped | 5.59775 → 5.09347 | 22.098 → 45.957 | 2.703 → 2.844 | 1.000 → 1.292 | 53.125 → 87.916 |

Forest Cover gained accuracy at the cost of a larger model and more than twice the batch p95. All six batch p95 values rose. These are observations from the original study, not paired latency replays.

Check this analysis from the repository root:

```sh
python3 -B benchmarks/bench_atlas/encoding_choice.py
```
