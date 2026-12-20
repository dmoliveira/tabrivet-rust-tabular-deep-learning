# Olist · did extra labels help training or checkpoint selection?

[Protocol](olist-controls.md) · [Three controls](olist-controls.json) · [Both waits](olist-wait.json) · [Replay](README.md#hold-purchases-fixed)

**Neither wait consistently improved average precision (AP).** With the same
Route inputs, waiting for training labels reversed the winner on every seed.
TabRivet barely moved. XGBoost lost about 0.0225 AP. With the Original
inputs, XGBoost led under every schedule.

Keep the same 66,248 fit purchases, 11,762 validation purchases and
9,695 labeled test orders. Drop purchases in both four-week gaps.
Only the last eligible delivery time changes. This differs from the
[earlier comparison](olist-wait-scores.md), which moved the purchase dates too.

| Wait four weeks for… | At close: late / observed | After waiting | Added late / added labels |
|---|---:|---:|---:|
| Fit | 3,546 / 60,148 | 4,804 / 63,661 | 1,258 / 3,513 |
| Validation | 439 / 9,517 | 505 / 11,543 | 66 / 2,026 |

## Average precision ↑

Means over seeds 42 / 7 / 123. **Fit only** waits for training outcomes
but stops counting validation outcomes at purchase close. **Validation only**
does the reverse. A consistent gain requires a higher mean and at least two
paired wins at each setting of the other cutoff. One previously evaluated
test period, no selection on these results.

| Inputs | Model | At close | Fit only | Validation only | Both | Consistent gain |
|---|---|---:|---:|---:|---:|---|
| Original | TabRivet | 0.05601 | 0.05711 | 0.05840 | 0.05644 | Neither |
| Original | XGBoost | 0.13118 | 0.11016 | 0.13185 | 0.10982 | Neither |
| Route | TabRivet | 0.06679 | 0.06665 | 0.06679 | 0.06665 | Neither |
| Route | XGBoost | 0.08480 | 0.06230 | 0.08480 | 0.06233 | Neither |

Waiting for training labels also changes sample size, preprocessing,
row shuffling and the number of updates. Waiting for validation labels
changes which examples decide early stopping and checkpoint choice.

The earlier XGBoost gain from 0.07244 to 0.10982 on Original combined two
changes. Moving the purchase windows and setting aside both gaps gave
0.13118 at close. Waiting for both sets of labels then **reduced** AP by
0.02136. These measurements describe one period, not a rule to drop late labels.

## Paired changes in AP

Right minus left. Tied test scores enter AP together. A zero counts as no win.

| Inputs | Model | Change | Δ by seed ↑ | Mean Δ | Wins | Gain? |
|---|---|---|---:|---:|---:|---|
| Original | TabRivet | At close → Fit only | +0.00121 / +0.00258 / -0.00052 | +0.00109 | 2/3 | Yes |
| Original | TabRivet | Validation only → Both | +0.00121 / -0.00330 / -0.00377 | -0.00195 | 1/3 | No |
| Original | TabRivet | At close → Validation only | +0.00000 / +0.00715 / +0.00000 | +0.00238 | 1/3 | No |
| Original | TabRivet | Fit only → Both | +0.00000 / +0.00127 / -0.00325 | -0.00066 | 1/3 | No |
| Original | TabRivet | At close → Both | +0.00121 / +0.00385 / -0.00377 | +0.00043 | 2/3 | Yes |
| Original | XGBoost | At close → Fit only | -0.02292 / -0.03327 / -0.00690 | -0.02103 | 0/3 | No |
| Original | XGBoost | Validation only → Both | -0.02423 / -0.03494 / -0.00690 | -0.02202 | 0/3 | No |
| Original | XGBoost | At close → Validation only | +0.00131 / +0.00067 / +0.00000 | +0.00066 | 2/3 | Yes |
| Original | XGBoost | Fit only → Both | +0.00000 / -0.00099 / +0.00000 | -0.00033 | 0/3 | No |
| Original | XGBoost | At close → Both | -0.02292 / -0.03427 / -0.00690 | -0.02136 | 0/3 | No |
| Route | TabRivet | At close → Fit only | +0.00379 / -0.00429 / +0.00009 | -0.00013 | 2/3 | No |
| Route | TabRivet | Validation only → Both | +0.00379 / -0.00429 / +0.00009 | -0.00013 | 2/3 | No |
| Route | TabRivet | At close → Validation only | +0.00000 / +0.00000 / +0.00000 | +0.00000 | 0/3 | No |
| Route | TabRivet | Fit only → Both | +0.00000 / +0.00000 / +0.00000 | +0.00000 | 0/3 | No |
| Route | TabRivet | At close → Both | +0.00379 / -0.00429 / +0.00009 | -0.00013 | 2/3 | No |
| Route | XGBoost | At close → Fit only | -0.02324 / -0.02277 / -0.02146 | -0.02249 | 0/3 | No |
| Route | XGBoost | Validation only → Both | -0.02324 / -0.02269 / -0.02146 | -0.02246 | 0/3 | No |
| Route | XGBoost | At close → Validation only | +0.00000 / +0.00000 / +0.00000 | +0.00000 | 0/3 | No |
| Route | XGBoost | Fit only → Both | +0.00000 / +0.00008 / +0.00000 | +0.00003 | 1/3 | No |
| Route | XGBoost | At close → Both | -0.02324 / -0.02269 / -0.02146 | -0.02246 | 0/3 | No |

## Checkpoints and late orders found

Earliest minimum validation log loss, by epoch or tree round. Review the top
96 orders by score, breaking ties by test order. There are 510 late orders.
Ridge uses one fit per cell, without validation.

Changing only validation left **17 of 24** checkpoint choices unchanged.
Every unchanged checkpoint gave identical models and test scores. Ridge predictions also
matched in all four validation comparisons.

The review queue tells a different story from AP. On Route, waiting for
training labels raised TabRivet’s mean hits from **11.3 to 13.3** and
lowered XGBoost’s from **8.3 to 4.7**, under either validation cutoff.

| Inputs | Wait for | Model | Epoch or round | Hits by seed ↑ | Mean hits ↑ |
|---|---|---|---:|---:|---:|
| Original | At close | TabRivet | 3 / 2 / 3 | 9 / 8 / 12 | 9.7 |
| Original | At close | XGBoost | 55 / 46 / 48 | 12 / 13 / 9 | 11.3 |
| Original | At close | Ridge | — | 9 | 9.0 |
| Original | Fit only | TabRivet | 5 / 4 / 4 | 6 / 13 / 16 | 11.7 |
| Original | Fit only | XGBoost | 68 / 74 / 61 | 11 / 10 / 19 | 13.3 |
| Original | Fit only | Ridge | — | 12 | 12.0 |
| Original | Validation only | TabRivet | 3 / 4 / 3 | 9 / 11 / 12 | 10.7 |
| Original | Validation only | XGBoost | 60 / 64 / 48 | 13 / 17 / 9 | 13.0 |
| Original | Validation only | Ridge | — | 9 | 9.0 |
| Original | Both | TabRivet | 5 / 5 / 6 | 6 / 12 / 15 | 11.0 |
| Original | Both | XGBoost | 68 / 67 / 61 | 11 / 8 / 19 | 12.7 |
| Original | Both | Ridge | — | 12 | 12.0 |
| Route | At close | TabRivet | 5 / 2 / 6 | 12 / 11 / 11 | 11.3 |
| Route | At close | XGBoost | 72 / 82 / 88 | 8 / 7 / 10 | 8.3 |
| Route | At close | Ridge | — | 11 | 11.0 |
| Route | Fit only | TabRivet | 5 / 4 / 1 | 15 / 12 / 13 | 13.3 |
| Route | Fit only | XGBoost | 68 / 61 / 65 | 6 / 4 / 4 | 4.7 |
| Route | Fit only | Ridge | — | 13 | 13.0 |
| Route | Validation only | TabRivet | 5 / 2 / 6 | 12 / 11 / 11 | 11.3 |
| Route | Validation only | XGBoost | 72 / 82 / 88 | 8 / 7 / 10 | 8.3 |
| Route | Validation only | Ridge | — | 11 | 11.0 |
| Route | Both | TabRivet | 5 / 4 / 1 | 15 / 12 / 13 | 13.3 |
| Route | Both | XGBoost | 68 / 78 / 65 | 6 / 4 / 4 | 4.7 |
| Route | Both | Ridge | — | 13 | 13.0 |

## All 56 fits

42 new fits and 14 retained. AP spread is population SD. Other scores are
means. Fit wall and trainer peak RSS are medians. Rust reads CSV and writes
checkpoints. XGBoost and ridge read encoded matrices. Ridge produces margins.
Both ran earlier on a busier host. Compare fit times within a schedule only.
See [paired serving](olist-wait-scores.md#paired-serving) for Both.

| Inputs · wait for | Model | AP by seed ↑ | Mean ± SD | ROC-AUC ↑ | Accuracy ↑ | Log loss ↓ | Fit s | Fit MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Original · At close | TabRivet | 0.05383 / 0.05226 / 0.06194 | 0.05601 ± 0.00424 | 0.49764 | 0.94740 | 0.21358 | 0.893 | 11.77 |
| Original · At close | XGBoost | 0.12608 / 0.13569 / 0.13178 | 0.13118 ± 0.00395 | 0.74349 | 0.94740 | 0.19010 | 0.288 | 68.66 |
| Original · At close | Ridge | 0.06034 | 0.06034 | 0.52244 | 0.94740 | — | 0.817 | 187.03 |
| Route · At close | TabRivet | 0.06213 / 0.07232 / 0.06591 | 0.06679 ± 0.00420 | 0.58501 | 0.94712 | 0.21730 | 1.278 | 11.94 |
| Route · At close | XGBoost | 0.08485 / 0.08532 / 0.08421 | 0.08480 ± 0.00046 | 0.65567 | 0.94726 | 0.21470 | 0.473 | 113.52 |
| Route · At close | Ridge | 0.06220 | 0.06220 | 0.56008 | 0.94740 | — | 0.800 | 214.45 |
| Original · Fit only | TabRivet | 0.05505 / 0.05485 / 0.06142 | 0.05711 ± 0.00305 | 0.46994 | 0.94740 | 0.22031 | 1.085 | 12.03 |
| Original · Fit only | XGBoost | 0.10316 / 0.10242 / 0.12489 | 0.11016 ± 0.01042 | 0.71583 | 0.94736 | 0.19306 | 0.374 | 71.80 |
| Original · Fit only | Ridge | 0.07006 | 0.07006 | 0.57427 | 0.94740 | — | 0.826 | 190.08 |
| Route · Fit only | TabRivet | 0.06593 / 0.06803 / 0.06600 | 0.06665 ± 0.00098 | 0.54531 | 0.94437 | 0.24649 | 1.256 | 12.16 |
| Route · Fit only | XGBoost | 0.06161 / 0.06256 / 0.06275 | 0.06230 ± 0.00050 | 0.58487 | 0.94544 | 0.25101 | 0.458 | 117.78 |
| Route · Fit only | Ridge | 0.06368 | 0.06368 | 0.54658 | 0.94740 | — | 1.016 | 220.91 |
| Original · Validation only | TabRivet | 0.05383 / 0.05941 / 0.06194 | 0.05840 ± 0.00339 | 0.51606 | 0.94740 | 0.21139 | 0.921 | 11.77 |
| Original · Validation only | XGBoost | 0.12739 / 0.13636 / 0.13178 | 0.13185 ± 0.00366 | 0.74539 | 0.94736 | 0.18947 | 0.313 | 69.34 |
| Original · Validation only | Ridge | 0.06034 | 0.06034 | 0.52244 | 0.94740 | — | 0.751 | 187.41 |
| Route · Validation only | TabRivet | 0.06213 / 0.07232 / 0.06591 | 0.06679 ± 0.00420 | 0.58501 | 0.94712 | 0.21730 | 1.318 | 12.08 |
| Route · Validation only | XGBoost | 0.08485 / 0.08532 / 0.08421 | 0.08480 ± 0.00046 | 0.65567 | 0.94726 | 0.21470 | 0.491 | 115.73 |
| Route · Validation only | Ridge | 0.06220 | 0.06220 | 0.56008 | 0.94740 | — | 0.931 | 215.92 |
| Original · Both | TabRivet | 0.05505 / 0.05611 / 0.05817 | 0.05644 ± 0.00130 | 0.46912 | 0.94740 | 0.21892 | 5.896 | 11.97 |
| Original · Both | XGBoost | 0.10316 / 0.10142 / 0.12489 | 0.10982 ± 0.01067 | 0.71561 | 0.94736 | 0.19315 | 1.632 | 74.30 |
| Original · Both | Ridge | 0.07006 | 0.07006 | 0.57427 | 0.94740 | — | 7.463 | 190.92 |
| Route · Both | TabRivet | 0.06593 / 0.06803 / 0.06600 | 0.06665 ± 0.00098 | 0.54531 | 0.94437 | 0.24649 | 6.080 | 12.06 |
| Route · Both | XGBoost | 0.06161 / 0.06264 / 0.06275 | 0.06233 ± 0.00051 | 0.58484 | 0.94492 | 0.25206 | 1.868 | 119.75 |
| Route · Both | Ridge | 0.06368 | 0.06368 | 0.54658 | 0.94740 | — | 6.673 | 219.25 |
