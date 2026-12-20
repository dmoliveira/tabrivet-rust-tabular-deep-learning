# Olist · do numeric ramps help?

[Protocol](olist-ramps.md) · [Ramp results](olist-ramps.json) · [Scalar reference](olist-wait-scores.md) · [Replay](README.md#try-numeric-ramps-on-olist)

**Keep scalar inputs for TabRivet here.** Ramps lowered average precision
(AP) on all six seed comparisons. Original scalar XGBoost still led at
0.10982. For a queue of 96 reviews, Route ridge with ramps found the
most late orders (16). It is a single deterministic fit.

We held purchase dates, both four-week waits and raw inputs fixed.
Fit / validation / test: 63,661 / 11,543 / 9,695 orders. Only the numeric
encoding changes. All three engines use the same Rust transformation.
The 510 late orders arrived after the promised calendar day. This test
period was already known. A constant score gives AP 0.05260. Predicting
every order on time gives 94.74% accuracy.

## Test quality and training

Seeds 42 / 7 / 123. AP includes complete score ties. We show mean AP ±
population SD, then mean scores. Ridge returns margins. Fit time and
trainer peak RSS are medians. Rust reads CSV and saves checkpoints;
the other engines read encoded matrices. Scalar timings came from a
separate run. Compare costs within the ramp run only.
The two input sets trained concurrently on a shared host.

| Inputs | Model | AP by seed ↑ | Mean ± SD | ROC-AUC ↑ | Accuracy ↑ | Log loss ↓ | Fit s | Fit MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Original · scalar | TabRivet | 0.05505 / 0.05611 / 0.05817 | 0.05644 ± 0.00130 | 0.46912 | 0.94740 | 0.21892 | 5.896 | 11.97 |
| Original · scalar | XGBoost | 0.10316 / 0.10142 / 0.12489 | 0.10982 ± 0.01067 | 0.71561 | 0.94736 | 0.19315 | 1.632 | 74.30 |
| Original · scalar | Ridge | 0.07006 | 0.07006 | 0.57427 | 0.94740 | — | 7.463 | 190.92 |
| Route · scalar | TabRivet | 0.06593 / 0.06803 / 0.06600 | 0.06665 ± 0.00098 | 0.54531 | 0.94437 | 0.24649 | 6.080 | 12.06 |
| Route · scalar | XGBoost | 0.06161 / 0.06264 / 0.06275 | 0.06233 ± 0.00051 | 0.58484 | 0.94492 | 0.25206 | 1.868 | 119.75 |
| Route · scalar | Ridge | 0.06368 | 0.06368 | 0.54658 | 0.94740 | — | 6.673 | 219.25 |
| Original · ramps | TabRivet | 0.05256 / 0.05084 / 0.05205 | 0.05182 ± 0.00072 | 0.45330 | 0.94740 | 0.21889 | 1.630 | 13.69 |
| Original · ramps | XGBoost | 0.09715 / 0.10498 / 0.10664 | 0.10292 ± 0.00414 | 0.70710 | 0.94740 | 0.19463 | 1.471 | 210.86 |
| Original · ramps | Ridge | 0.07844 | 0.07844 | 0.60463 | 0.94740 | — | 1.037 | 277.61 |
| Route · ramps | TabRivet | 0.05668 / 0.05768 / 0.05412 | 0.05616 ± 0.00150 | 0.49012 | 0.94630 | 0.24381 | 2.460 | 14.83 |
| Route · ramps | XGBoost | 0.06324 / 0.06438 / 0.06362 | 0.06374 ± 0.00047 | 0.58417 | 0.94471 | 0.25297 | 1.277 | 263.80 |
| Route · ramps | Ridge | 0.06454 | 0.06454 | 0.54547 | 0.94740 | — | 0.939 | 309.19 |

First minimum validation log loss. Epochs for TabRivet and rounds for XGBoost.

| Inputs | Model | Scalar | Ramps |
|---|---|---:|---:|
| Original | TabRivet | 5 / 5 / 6 | 4 / 2 / 2 |
| Original | XGBoost | 68 / 67 / 61 | 59 / 80 / 61 |
| Route | TabRivet | 5 / 4 / 1 | 3 / 6 / 4 |
| Route | XGBoost | 68 / 78 / 65 | 63 / 78 / 72 |

## Did the gap close?

Subtract reference AP from ramp AP at each seed. A gain requires a
higher mean and at least two wins. TabRivet must clear every reference
for that input set, including the Original scalar trees.

| Inputs | Ramp model | Reference | Δ AP by seed ↑ | Mean Δ | Wins | Gain? |
|---|---|---|---:|---:|---:|---|
| Original | TabRivet | Scalar TabRivet | -0.00249 / -0.00527 / -0.00612 | -0.00463 | 0/3 | No |
| Original | TabRivet | Ramp XGBoost | -0.04459 / -0.05414 / -0.05459 | -0.05110 | 0/3 | No |
| Original | TabRivet | Scalar XGBoost | -0.05060 / -0.05058 / -0.07284 | -0.05801 | 0/3 | No |
| Original | XGBoost | Scalar XGBoost | -0.00601 / +0.00355 / -0.01825 | -0.00690 | 1/3 | No |
| Route | TabRivet | Scalar TabRivet | -0.00925 / -0.01036 / -0.01187 | -0.01050 | 0/3 | No |
| Route | TabRivet | Ramp XGBoost | -0.00656 / -0.00670 / -0.00949 | -0.00758 | 0/3 | No |
| Route | TabRivet | Scalar XGBoost | -0.00493 / -0.00496 / -0.00862 | -0.00617 | 0/3 | No |
| Route | XGBoost | Scalar XGBoost | +0.00163 / +0.00174 / +0.00087 | +0.00141 | 3/3 | Yes |
| Route | TabRivet | Original scalar XGBoost | -0.04648 / -0.04375 / -0.07076 | -0.05366 | 0/3 | No |

**Did TabRivet close the gap?** Original: no. Route: no.

## Review the top 96 with ramps

Rank by score, breaking ties by test order. Recall divides by 510 late
orders and precision by 96 reviews. [Compare scalar queues](olist-wait-scores.md#review-96-orders).

| Inputs | Model | Hits by seed ↑ | Mean hits ↑ | Recall ↑ | Precision ↑ |
|---|---|---:|---:|---:|---:|
| Original | TabRivet | 4 / 7 / 5 | 5.3 | 1.05% | 5.56% |
| Original | XGBoost | 13 / 10 / 12 | 11.7 | 2.29% | 12.15% |
| Original | Ridge | 15 | 15.0 | 2.94% | 15.62% |
| Route | TabRivet | 10 / 14 / 9 | 11.0 | 2.16% | 11.46% |
| Route | XGBoost | 6 / 5 / 7 | 6.0 | 1.18% | 6.25% |
| Route | Ridge | 16 | 16.0 | 3.14% | 16.67% |

## Paired serving

Apple M5 Pro, 64 GiB RAM, macOS 26.4.1.
First 64 encoded test rows, optimized TabRivet and in-place XGBoost 3.4.1.
One CPU thread. Times in µs per request ↓. Four alternating pairs per
seed, 512 timed singles and 128 timed batches per process after 64 warm-ups per size.
Medians within seed, then across seeds. Peak = process high-water RSS. No history
lookup, CSV parsing, normalization or network time. The primary study’s separate
DMatrix and pre-optimization measurements are in `arms`, these pairs in `trials`.

| Inputs | Model | 1 p95 by seed | 1 p95 | 64 p95 by seed | 64 p95 | 64 p99 | Peak MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| Original | TabRivet | 0.583 / 0.583 / 0.583 | 0.583 | 29.334 / 30.041 / 29.291 | 29.334 | 33.834 | 2.91 |
| Original | XGBoost | 5.771 / 6.646 / 5.688 | 5.771 | 43.146 / 50.375 / 44.334 | 44.334 | 56.125 | 6.33 |
| Route | TabRivet | 0.605 / 0.584 / 0.583 | 0.584 | 29.334 / 31.062 / 30.250 | 30.250 | 33.146 | 2.91 |
| Route | XGBoost | 6.083 / 6.354 / 6.083 | 6.083 | 43.166 / 51.438 / 48.563 | 48.563 | 56.562 | 6.39 |

All six optimized networks reproduced the complete test score files. Each Rust serving
process exported 129 responses for comparison. Each C API response was checked, including
warm-ups. The saved trees also matched under XGBoost 3.2.0 and 3.4.1. Across Rust CLI
builds the same checkpoints gave byte-identical CSVs.

For a consistent cost advantage, Rust must have a lower median than
in-place XGBoost on every seed. Counts below use unrounded medians.

| Inputs | Lower 1-row p95 | Lower 64-row p95 | Lower peak RSS |
|---|---:|---:|---:|
| Original | 3/3 | 3/3 | 3/3 |
| Route | 3/3 | 3/3 | 3/3 |

## How many values were clipped?

Prepare includes archive checks, the delayed-label audit and CSV export.
Encode covers all three CSV-to-float32 exports. Matches count test inputs
seen in fit or validation, excluding the target.

| Inputs | Features → channels | Missing cells | Matches | Prepare s | Encode s |
|---|---:|---:|---:|---:|---:|
| Original | 9 → 134 | 0 | 0 | 1.061 | 0.412 |
| Route | 13 → 168 | 0 | 2 | 2.117 | 0.383 |

Request 16 ramps per numeric feature. Repeated training quantiles merge.
NumPy independently reconstructed the saved knots and every float32 ramp.
The range counts below are a **post-hoc diagnostic**. Values strictly
outside the training range share an endpoint with other inputs. This
does not isolate a cause of the AP changes.

| Inputs | Channels: scalar → ramps | Rows clipped: fit / validation / test | Test cells clipped |
|---|---:|---:|---:|
| Original | 45 → 134 | 0 / 0 / 1,261 | 1,261 |
| Route | 75 → 168 | 0 / 0 / 1,367 | 2,628 |

| Inputs | Number | Fitted ramps | Test below minimum | Test above maximum |
|---|---|---:|---:|---:|
| Original | `month` | 10 | 0 | 0 |
| Original | `weekday` | 6 | 0 | 0 |
| Original | `day` | 16 | 0 | 0 |
| Original | `hour` | 16 | 0 | 0 |
| Original | `promised_days` | 15 | 1,260 | 0 |
| Original | `items` | 2 | 0 | 0 |
| Original | `price` | 16 | 1 | 0 |
| Original | `freight` | 16 | 0 | 0 |
| Route | `weekday` | 6 | 0 | 0 |
| Route | `hour` | 16 | 0 | 0 |
| Route | `promised_days` | 15 | 1,260 | 0 |
| Route | `weekdays` | 14 | 1,367 | 0 |
| Route | `items` | 2 | 0 | 0 |
| Route | `price` | 16 | 1 | 0 |
| Route | `freight` | 16 | 0 | 0 |
| Route | `sellers` | 1 | 0 | 0 |
| Route | `freight_share` | 16 | 0 | 0 |
| Route | `local` | 1 | 0 | 0 |
| Route | `near` | 1 | 0 | 0 |
