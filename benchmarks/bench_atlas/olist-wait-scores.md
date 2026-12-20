# Olist · does waiting for labels improve ranking?

[Schedule](olist-wait.md) · [Results](olist-wait.json) · [Replay](README.md#leave-four-weeks-for-deliveries)

TabRivet and XGBoost improved average precision (AP) on both input sets.
With Route inputs, TabRivet beat XGBoost on all three seeds. With Original
inputs, **XGBoost reached 0.10982**, widening its lead over Route TabRivet
(0.06665). At 96 reviews, Route TabRivet caught 13.3 late orders on average,
the most in the new schedule but the same as before. The earlier Route
ridge control caught 14.

This is an exploratory comparison on the same 9,695 previously scored
orders. A delivery counts as late if it arrived after the promised day.
The new schedule also changes the training sample and the validation
dates. Only the coverage comparison below holds purchase dates fixed.

## What did four extra weeks reveal?

For each set of purchases, count observed deliveries just before the
purchase window closed and again 28 days later. Percentages divide by
the final count in that row. The final column is retrospective.

| Purchases | Outcome | At close | Four weeks later | All observed |
|---|---|---:|---:|---:|
| Fit | All deliveries | 60,148 (94.07%) | 63,661 (99.57%) | 63,937 |
| Fit | Late deliveries | 3,546 (70.07%) | 4,804 (94.92%) | 5,061 |
| Validation | All deliveries | 9,517 (82.21%) | 11,543 (99.71%) | 11,577 |
| Validation | Late deliveries | 439 (82.36%) | 505 (94.75%) | 533 |

Start with 99,441 purchases. Set aside the 6,434 and 5,052 purchases
in the two gaps before checking any outcomes. Of the remaining 87,955,
2,746 had no observed delivery. Another 310 arrived too late to be used.

| Window | Published late / labels | With wait | Change in observed late rate |
|---|---:|---:|---:|
| Fit | 5,317 / 74,850 | 4,804 / 63,661 | 7.10% → 7.55% |
| Validation | 34 / 8,271 | 505 / 11,543 | 0.41% → 4.37% |
| Test | 510 / 9,695 | 510 / 9,695 | 5.26% → 5.26% |

Moving validation purchases four weeks earlier changed the visible
late count from 34 to 439. Waiting another four weeks for outcomes
revealed 66 more, bringing that count to 505.

## Test quality and fit cost

14 new fits. AP groups tied scores. Seed order 42 / 7 / 123. AP spread
is population SD across fits on one test period. Other scores are means.
Ridge produces margins. Fit time and peak RSS are medians. TabRivet reads
CSV and saves checkpoints; controls read encoded inputs.
The two recipes trained concurrently on a busy shared host.

| Inputs | Model | AP by seed ↑ | Mean ± SD | ROC-AUC ↑ | Accuracy ↑ | Log loss ↓ | Fit s | Fit MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Original | TabRivet | 0.05505 / 0.05611 / 0.05817 | 0.05644 ± 0.00130 | 0.46912 | 0.94740 | 0.21892 | 5.896 | 11.97 |
| Original | XGBoost | 0.10316 / 0.10142 / 0.12489 | 0.10982 ± 0.01067 | 0.71561 | 0.94736 | 0.19315 | 1.632 | 74.30 |
| Original | Ridge | 0.07006 | 0.07006 | 0.57427 | 0.94740 | — | 7.463 | 190.92 |
| Route | TabRivet | 0.06593 / 0.06803 / 0.06600 | 0.06665 ± 0.00098 | 0.54531 | 0.94437 | 0.24649 | 6.080 | 12.06 |
| Route | XGBoost | 0.06161 / 0.06264 / 0.06275 | 0.06233 ± 0.00051 | 0.58484 | 0.94492 | 0.25206 | 1.868 | 119.75 |
| Route | Ridge | 0.06368 | 0.06368 | 0.54658 | 0.94740 | — | 6.673 | 219.25 |

Constant scores give AP 0.05260. Predicting on time for every order already gives 94.74% accuracy.

### Checkpoints

Take the first minimum validation log loss. Epochs for Rust, rounds for XGBoost.

| Inputs | Model | Published | With wait |
|---|---|---:|---:|
| Original | TabRivet | 11 / 12 / 12 | 5 / 5 / 6 |
| Original | XGBoost | 145 / 144 / 128 | 68 / 67 / 61 |
| Route | TabRivet | 3 / 2 / 4 | 5 / 4 / 1 |
| Route | XGBoost | 172 / 165 / 171 | 68 / 78 / 65 |

### Paired AP changes

Subtract the reference AP from the four-week candidate. A gain requires
a higher mean and at least two seed wins. Published means the earlier
[schedule without the two gaps](olist-scores.md).

| Four-week candidate | Reference | Δ AP by seed ↑ | Mean Δ | Wins | Gain? |
|---|---|---:|---:|---:|---|
| Original TabRivet | Published Original TabRivet | +0.00881 / +0.00978 / +0.01122 | +0.00994 | 3/3 | Yes |
| Original XGBoost | Published Original XGBoost | +0.03013 / +0.02815 / +0.05387 | +0.03738 | 3/3 | Yes |
| Original TabRivet | Wait · Original XGBoost | -0.04811 / -0.04531 / -0.06672 | -0.05338 | 0/3 | No |
| Original TabRivet | Published Original XGBoost | -0.01799 / -0.01717 / -0.01285 | -0.01600 | 0/3 | No |
| Route TabRivet | Published Route TabRivet | +0.00115 / -0.00096 / +0.00709 | +0.00243 | 2/3 | Yes |
| Route XGBoost | Published Route XGBoost | +0.01316 / +0.01373 / +0.01303 | +0.01330 | 3/3 | Yes |
| Route TabRivet | Wait · Route XGBoost | +0.00432 / +0.00540 / +0.00325 | +0.00432 | 3/3 | Yes |
| Route TabRivet | Published Original XGBoost | -0.00710 / -0.00524 / -0.00502 | -0.00579 | 0/3 | No |

## Review 96 orders

Take the highest scores, breaking ties by test order. Recall divides hits
by 510 late orders. Precision divides by the 96 reviews.

| Inputs | Model | Hits by seed ↑ | Mean hits ↑ | Recall ↑ | Precision ↑ |
|---|---|---:|---:|---:|---:|
| Original | TabRivet | 6 / 12 / 15 | 11.0 | 2.16% | 11.46% |
| Original | XGBoost | 11 / 8 / 19 | 12.7 | 2.48% | 13.19% |
| Original | Ridge | 12 | 12.0 | 2.35% | 12.50% |
| Route | TabRivet | 15 / 12 / 13 | 13.3 | 2.61% | 13.89% |
| Route | XGBoost | 6 / 4 / 4 | 4.7 | 0.92% | 4.86% |
| Route | Ridge | 13 | 13.0 | 2.55% | 13.54% |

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
| Original | TabRivet | 1.812 / 1.626 / 1.605 | 1.626 | 313.146 / 384.833 / 178.271 | 313.146 | 688.042 | 2.76 |
| Original | XGBoost | 84.812 / 73.916 / 53.229 | 73.916 | 1695.354 / 1659.854 / 754.312 | 1659.854 | 2776.708 | 6.36 |
| Route | TabRivet | 1.583 / 1.292 / 1.812 | 1.583 | 226.896 / 170.584 / 327.417 | 226.896 | 540.771 | 2.84 |
| Route | XGBoost | 124.271 / 48.874 / 44.687 | 48.874 | 622.354 / 433.583 / 318.895 | 433.583 | 1176.688 | 6.40 |

All six optimized networks reproduced the complete test score files. Each Rust serving
process exported 129 responses for comparison. Each C API response was checked, including
warm-ups. The saved trees also matched under XGBoost 3.2.0 and 3.4.1. Across Rust CLI
builds the same checkpoints gave byte-identical CSVs.

Other builds were running on the host. We kept the first measurements.
Rust had lower Route batch p95 on seeds 42 and 7 but **higher on seed
123** (327.42 vs 318.90 µs). Compare within these pairs only.

## Preparation

Preparation includes the archive, gap and outcome checks, Rust label audit
and CSV export. Matches count test feature hashes seen in fit or validation.

| Inputs | Features → channels | Missing cells | Matches | Prepare s | Encode s |
|---|---:|---:|---:|---:|---:|
| Original | 9 → 45 | 0 | 0 | 5.713 | 0.693 |
| Route | 13 → 75 | 0 | 2 | 10.729 | 0.415 |

Two Route test orders had the same inputs as earlier validation orders.
All were on time. Neither recipe had a test feature match in the fit set.
The split uses distinct purchase records even when their features coincide.
