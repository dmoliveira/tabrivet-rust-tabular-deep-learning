# Olist · which orders will arrive late?

[Protocol](olist.md) · [Aggregate](olist.json) · [Replay](README.md#replay-olist)

Route features raised TabRivet average precision (AP) on **all three seeds**
and beat trees using the same inputs. **Original XGBoost still led on AP.**
Adding prior delivery times lowered TabRivet mean AP and caught fewer late
orders on every seed. Route also increased log loss over Original.

Exploratory comparison on a previously examined period. Three original results
plus 18 new fits. The cutoffs select for fast deliveries, especially in validation.

## Which labels were visible?

Of 99,441 purchases, 2,971 lacked a delivered status with an arrival date.
We kept the original purchase windows and required fit and validation orders
to arrive strictly before the next window. Test has no subsequent cutoff.
Late means delivery after the promised **calendar day**.

| Purchases | Visible late / orders | Rate | Excluded late / orders | Already overdue | Eventual late / orders | Rate |
|---|---:|---:|---:|---:|---:|---:|
| Fit | 5,317 / 74,850 | 7.10% | 542 / 2,124 | 97 | 5,859 / 76,974 | 7.61% |
| Validation | 34 / 8,271 | 0.41% | 131 / 1,530 | 20 | 165 / 9,801 | 1.68% |
| Test | 510 / 9,695 | 5.26% | 0 / 0 | 0 | 510 / 9,695 | 5.26% |

The cutoff excluded **79.4%** of eventual late validation deliveries.
Already overdue counts excluded orders whose promised day had ended at the cutoff.
The eventual column is retrospective. We used none of those excluded outcomes to
fit models, update histories or select checkpoints. Even the eventual validation
rate differs from test, so censoring alone does not explain the difference.

## Average precision and training

AP counts tied scores together. Seed order 42 / 7 / 123. Mean ± population SD describes
training variation on one holdout. Other scores are means. Ridge is a single
deterministic fit with margins. Fit wall and trainer peak RSS are medians.
TabRivet reads CSV and writes checkpoints. Controls read encoded files.
Recipes ran concurrently on a shared host; avoid training speed claims.

| Inputs | Model | AP by seed ↑ | Mean ± SD | ROC-AUC ↑ | Accuracy ↑ | Log loss ↓ | Fit s | Fit MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Original | TabRivet | 0.04624 / 0.04633 / 0.04695 | 0.04651 ± 0.00032 | 0.40434 | 0.94740 | 0.22790 | 4.480 | 12.34 |
| Original | XGBoost | 0.07303 / 0.07328 / 0.07102 | 0.07244 ± 0.00101 | 0.60568 | 0.94722 | 0.20666 | 1.619 | 84.48 |
| Original | Ridge | 0.06558 | 0.06558 | 0.54893 | 0.94740 | — | 2.560 | 200.02 |
| Route | TabRivet | 0.06478 / 0.06899 / 0.05891 | 0.06423 ± 0.00413 | 0.51597 | 0.94630 | 0.23553 | 2.986 | 12.41 |
| Route | XGBoost | 0.04845 / 0.04891 / 0.04972 | 0.04903 ± 0.00052 | 0.48333 | 0.94557 | 0.23890 | 2.014 | 133.64 |
| Route | Ridge | 0.06251 | 0.06251 | 0.54555 | 0.94740 | — | 1.953 | 234.91 |
| Prior deliveries | TabRivet | 0.05618 / 0.05402 / 0.05892 | 0.05637 ± 0.00200 | 0.50231 | 0.94038 | 0.25748 | 3.936 | 12.78 |
| Prior deliveries | XGBoost | 0.04714 / 0.04888 / 0.04910 | 0.04837 ± 0.00088 | 0.47095 | 0.94220 | 0.27476 | 3.082 | 164.84 |
| Prior deliveries | Ridge | 0.06216 | 0.06216 | 0.53706 | 0.94740 | — | 2.170 | 254.17 |

A constant score gives AP 0.05260. Predicting every order on time gives 94.74% accuracy.

## Paired changes

TabRivet minus reference AP. A gain requires a positive mean and at least
two seed wins. The last two rows put the matched-input comparisons in context.

| TabRivet | Reference | Δ by seed ↑ | Mean Δ ↑ | Wins | Gain? |
|---|---|---:|---:|---:|---|
| Route | TabRivet · Original | +0.01854 / +0.02266 / +0.01196 | +0.01772 | 3/3 | Yes |
| Prior deliveries | TabRivet · Route | -0.00860 / -0.01497 / +0.00001 | -0.00785 | 1/3 | No |
| Prior deliveries | TabRivet · Original | +0.00994 / +0.00770 / +0.01196 | +0.00987 | 3/3 | Yes |
| Route | XGBoost · Route | +0.01633 / +0.02008 / +0.00919 | +0.01520 | 3/3 | Yes |
| Prior deliveries | XGBoost · Prior deliveries | +0.00904 / +0.00514 / +0.00982 | +0.00800 | 3/3 | Yes |
| Route | XGBoost · Original | -0.00825 / -0.00429 / -0.01211 | -0.00822 | 0/3 | No |
| Prior deliveries | XGBoost · Original | -0.01685 / -0.01925 / -0.01210 | -0.01607 | 0/3 | No |

## Review the top 1%

Rank by score, breaking ties by test order. Precision divides hits by 96 reviews; recall divides by all 510 late orders.

| Inputs | Model | Hits by seed ↑ | Mean hits ↑ | Recall ↑ | Precision ↑ |
|---|---|---:|---:|---:|---:|
| Original | TabRivet | 5 / 6 / 5 | 5.3 | 1.05% | 5.56% |
| Original | XGBoost | 8 / 4 / 7 | 6.3 | 1.24% | 6.60% |
| Original | Ridge | 10 | 10.0 | 1.96% | 10.42% |
| Route | TabRivet | 16 / 12 / 12 | 13.3 | 2.61% | 13.89% |
| Route | XGBoost | 5 / 5 / 6 | 5.3 | 1.05% | 5.56% |
| Route | Ridge | 14 | 14.0 | 2.75% | 14.58% |
| Prior deliveries | TabRivet | 8 / 7 / 8 | 7.7 | 1.50% | 7.99% |
| Prior deliveries | XGBoost | 3 / 1 / 4 | 2.7 | 0.52% | 2.78% |
| Prior deliveries | Ridge | 13 | 13.0 | 2.55% | 13.54% |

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
| Route | TabRivet | 0.792 / 0.812 / 0.812 | 0.812 | 46.062 / 52.959 / 44.875 | 46.062 | 64.709 | 2.82 |
| Route | XGBoost | 19.249 / 28.646 / 22.479 | 22.479 | 187.979 / 184.167 / 220.605 | 187.979 | 220.542 | 7.85 |
| Prior deliveries | TabRivet | 0.854 / 0.834 / 0.833 | 0.834 | 50.146 / 60.375 / 58.272 | 58.272 | 69.458 | 2.84 |
| Prior deliveries | XGBoost | 35.500 / 22.104 / 20.771 | 22.104 | 318.667 / 253.042 / 232.041 | 253.042 | 291.021 | 8.38 |

All six optimized networks reproduced the complete test score files. Each Rust serving
process exported 129 responses for comparison. Each C API response was checked, including
warm-ups. The saved trees also matched under XGBoost 3.2.0 and 3.4.1. Across Rust CLI
builds the same checkpoints gave byte-identical CSVs.

## Preparation and history

Preparation reads the ZIP and exports CSV, including the Rust history pass and
its independent check where applicable. Encoding converts CSV to float32.
Matches count test feature hashes also found in fit or validation, excluding labels.

| Inputs | Features → channels | Missing cells | Matches | Prepare s | Encode s |
|---|---:|---:|---:|---:|---:|
| Original | 9 → 45 | 0 | 0 | 7.610 | 0.291 |
| Route | 13 → 75 | 0 | 3 | 10.684 | 0.281 |
| Prior deliveries | 22 → 93 | 18,076 | 0 | 14.192 | 0.318 |

Rust processed 92,816 purchases and 74,850 fit arrivals in **0.156 s**, peaking at **2.80 MiB**.
This includes reading the ordered stream and writing counts and means. Every value
matched a separate lookup over sorted fit arrivals strictly before purchase.
History froze before validation. A missing key has count zero and two missing features.

| Key | Distinct | No prior in fit | In validation | In test |
|---|---:|---:|---:|---:|
| First seller | 2,376 | 4,350 | 726 | 1,899 |
| State pair | 387 | 712 | 13 | 11 |
| Customer postal area | 847 | 1,325 | 0 | 2 |

Seller and customer locations are treated as static. The first seller inherits
the whole order’s delivery time, which can reflect other sellers, geography and
order volume. These associations do not identify responsibility for delays.

### Seller coverage · post hoc

Two views of the same test: number of sellers, then first seller’s fit deliveries.
AP is recomputed within each group and averaged over the three TabRivet seeds.
No AP for a group without positives. [Diagnostic only](olist-coverage.json); no refits.

| Orders | Late / total | Rate | Route AP | Prior deliveries AP |
|---|---:|---:|---:|---:|
| One seller | 510 / 9,520 | 5.36% | 0.06435 | 0.05648 |
| Multiple sellers | 0 / 175 | 0.00% | — | — |
| No prior delivery | 101 / 1,899 | 5.32% | 0.06673 | 0.05985 |
| 1–9 prior deliveries | 72 / 1,319 | 5.46% | 0.10084 | 0.06823 |
| 10+ prior deliveries | 337 / 6,477 | 5.20% | 0.06021 | 0.05621 |
