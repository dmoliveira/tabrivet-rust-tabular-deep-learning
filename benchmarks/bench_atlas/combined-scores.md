# Do ramps and domain features work better together?

[Protocol](combined.md) · [Aggregate measurements](combined.json) · [Replay](README.md#combine-ramps-and-domain-features)

Exploratory on known tests. Nine new TabRivet fits and nine XGBoost 3.2.0
fits, plus the [original expanded controls](scores.md). Same validation
and test rows for every recipe within each split. The two Concrete splits
share source rows. Lower errors and costs are better.
For signed differences, see [how much the test mix matters](#how-much-does-the-test-mix-matter).

## Test RMSE by input set

TabRivet, width 64, one block. Mean over seeds 42, 7, 123. Ramps use 16 bins
on the same eight original numeric columns; added features stay scalar.
A win requires lower mean RMSE and at least two same-seed wins. The last
two columns compare expanded ramps against expanded scalar and against
**both** versions of XGBoost on the expanded table.

| Split | Unit | Original | Original + ramps | Expanded | Expanded + ramps | Beats expanded scalar? | Beats both trees? |
|---|---|---:|---:|---:|---:|---|---|
| Housing | USD | 60,731.11 | 52,683.55 | 46,756.47 | 46,967.12 | no | no |
| Concrete · random | MPa | 6.34477 | 5.82916 | 5.69887 | 6.16575 | no | no |
| Concrete · grouped | MPa | 5.57926 | 5.53044 | 5.18729 | 4.82430 | yes | no |

## Expanded inputs: validation, test and fit costs

Validation uses the earliest minimum RMSE. Test RMSE is mean ± population SD.
Wins count seeds where the ramp model has lower test RMSE than that row.
Fit time, process peak RSS and saved size are medians. Fit runs shared a host
under different loads. Rust includes CSV preprocessing and checkpoints;
trees read encoded arrays. Use these as cost observations only.

### Housing · USD

Fit / validation / test: 14,035 / 2,477 / 4,128. Encoded channels: 93 → 213 with ramps.
One ridge control: test RMSE 65,059.21.

| Recipe | Validation RMSE | Test RMSE · 42 / 7 / 123 | Test RMSE | Test MAE | Ramp wins | Fit s | Peak MiB | Saved KiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TabRivet scalar | 49,236.90 | 45703.41 / 45696.29 / 48869.71 | 46,756.47 ± 1,494.29 | 30,880.20 | 1/3 | 6.666 | 13.19 | 44.20 |
| TabRivet ramps | 49,498.98 | 47995.47 / 46582.74 / 46323.14 | 46,967.12 ± 734.84 | 31,306.30 | — | 1.771 | 14.09 | 76.04 |
| XGBoost 3.2.0 | 46,342.48 | 43519.38 / 43748.46 / 43866.92 | 43,711.58 ± 144.26 | 28,358.99 | 0/3 | 0.541 | 56.42 | 852.23 |
| XGBoost 3.4.1 | 46,595.76 | 43839.87 / 43811.75 / 43969.57 | 43,873.73 ± 68.73 | 28,562.78 | 0/3 | 4.454 | 49.77 | 855.64 |

### Concrete · random · MPa

Fit / validation / test: 696 / 128 / 206. Encoded channels: 30 → 121 with ramps.
One ridge control: test RMSE 6.38314.

| Recipe | Validation RMSE | Test RMSE · 42 / 7 / 123 | Test RMSE | Test MAE | Ramp wins | Fit s | Peak MiB | Saved KiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TabRivet scalar | 4.96794 | 5.84232 / 5.45062 / 5.80367 | 5.69887 ± 0.17625 | 4.48433 | 2/3 | 0.491 | 11.50 | 26.10 |
| TabRivet ramps | 4.96222 | 7.57428 / 5.17875 / 5.74421 | 6.16575 ± 1.02239 | 4.77657 | — | 0.449 | 11.69 | 50.48 |
| XGBoost 3.2.0 | 4.28757 | 4.72427 / 5.01238 / 5.10263 | 4.94643 ± 0.16135 | 3.58104 | 0/3 | 0.035 | 13.89 | 128.17 |
| XGBoost 3.4.1 | 4.43394 | 5.02175 / 5.14624 / 5.13569 | 5.10123 ± 0.05636 | 3.59716 | 0/3 | 0.124 | 14.95 | 135.89 |

### Concrete · grouped · MPa

Fit / validation / test: 674 / 161 / 195. Encoded channels: 30 → 119 with ramps.
One ridge control: test RMSE 6.49875.

| Recipe | Validation RMSE | Test RMSE · 42 / 7 / 123 | Test RMSE | Test MAE | Ramp wins | Fit s | Peak MiB | Saved KiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TabRivet scalar | 5.25563 | 5.34248 / 5.18134 / 5.03807 | 5.18729 ± 0.12435 | 4.02852 | 3/3 | 1.066 | 11.36 | 26.10 |
| TabRivet ramps | 4.97827 | 4.84981 / 4.71477 / 4.90833 | 4.82430 ± 0.08105 | 3.63477 | — | 0.545 | 11.98 | 49.96 |
| XGBoost 3.2.0 | 5.31078 | 4.52042 / 4.60831 / 4.62357 | 4.58410 ± 0.04546 | 3.36764 | 0/3 | 0.053 | 15.56 | 266.67 |
| XGBoost 3.4.1 | 5.26069 | 4.73829 / 4.41845 / 4.62556 | 4.59410 ± 0.13245 | 3.35088 | 0/3 | 0.274 | 16.16 | 252.39 |

## Paired serving comparison

288 fresh processes, 184,320 timed requests. TabRivet `6da4a14` and both
in-place C APIs use the first 64 validation rows, already encoded. One thread.
Median of eight worker orders per seed, then median across seeds. Times in µs.
Δ is the median within-order difference in batch p95 from scalar TabRivet,
summarized in the same order. Wins count seed medians below each tree version;
the protocol requires all three to call a recipe faster.

| Split | Model | 1 p95 | 64 p95 · 42 / 7 / 123 | 64 p95 | Δ vs scalar | 64 p99 | MiB | Wins vs 3.2.0 | Wins vs 3.4.1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Housing | TabRivet scalar | 0.542 | 35.458 / 27.250 / 28.104 | 28.104 | +0.000 | 35.708 | 2.83 | 3/3 | 3/3 |
| Housing | TabRivet ramps | 0.750 | 39.750 / 40.021 / 38.146 | 39.750 | +10.542 | 54.063 | 2.98 | 3/3 | 3/3 |
| Housing | XGBoost 3.2.0 | 41.292 | 132.312 / 137.666 / 107.104 | 132.312 | +100.021 | 157.333 | 8.58 | — | — |
| Housing | XGBoost 3.4.1 | 11.562 | 127.479 / 119.916 / 112.688 | 119.916 | +87.188 | 172.458 | 8.69 | — | — |
| Concrete · random | TabRivet scalar | 0.459 | 21.916 / 21.875 / 22.000 | 21.916 | +0.000 | 26.042 | 2.70 | 3/3 | 3/3 |
| Concrete · random | TabRivet ramps | 0.584 | 29.396 / 29.250 / 29.354 | 29.354 | +7.584 | 33.854 | 2.84 | 1/3 | 0/3 |
| Concrete · random | XGBoost 3.2.0 | 9.458 | 29.417 / 25.188 / 23.562 | 25.188 | +3.584 | 38.562 | 5.58 | — | — |
| Concrete · random | XGBoost 3.4.1 | 5.229 | 26.521 / 24.563 / 22.334 | 24.563 | +2.604 | 38.479 | 5.75 | — | — |
| Concrete · grouped | TabRivet scalar | 0.417 | 22.146 / 21.917 / 21.938 | 21.938 | +0.000 | 26.500 | 2.70 | 3/3 | 3/3 |
| Concrete · grouped | TabRivet ramps | 0.584 | 28.458 / 29.458 / 29.729 | 29.458 | +6.521 | 32.417 | 2.84 | 3/3 | 3/3 |
| Concrete · grouped | XGBoost 3.2.0 | 13.624 | 42.396 / 38.354 / 48.312 | 42.396 | +19.020 | 52.104 | 6.13 | — | — |
| Concrete · grouped | XGBoost 3.4.1 | 6.542 | 39.666 / 37.396 / 47.312 | 39.666 | +16.896 | 56.250 | 6.31 | — | — |

## How much does the test mix matter?

[Method](stability.md) · [Aggregate checks](stability.json) · [Replay](README.md#vary-the-expanded-test-sample)

**Positive favors the first model**: the second model’s mean RMSE minus the first’s.
Each pair uses the same test units and three seeds. A unit is one mixture at
all its recorded ages, or a quarter-degree tile on Housing’s random test.
The first two checks keep each row’s weight. The last gives every unit equal
weight, however many rows it contains.

* **Middle 95%**: resample whole units 2,000 times with replacement.
  A range crossing zero leaves the ordering uncertain for these saved models.
* **Omit one**: smallest and largest gaps after leaving one unit out at a time.
  The count includes ties and reversals of the full-test mean, not changes
  to the earlier two-part seed rule. No units were removed from the main test.
* **Equal units**: average squared error within each unit, then across units,
  take the square root, then average the three seed scores.

These checks vary a known test. They do not measure retraining uncertainty.
The scalar vs 3.4.1 rows reproduce the [earlier ranges](sensitivity-scores.md).

### Housing · 307 quarter-degree tiles · USD

Equal-unit RMSE ↓: TabRivet scalar 49,175.92 · TabRivet ramps 49,932.38 · XGBoost 3.2.0 43,494.33 · XGBoost 3.4.1 43,493.21.

| First vs second | Full gap | Middle 95% | Omit one | Ties or reversals | Equal-unit gap |
|---|---:|---:|---:|---:|---:|
| TabRivet ramps vs TabRivet scalar | -210.64 | -823.51 to +297.72 | -327.71 to -104.85 | 0/307 | -756.46 |
| TabRivet ramps vs XGBoost 3.2.0 | -3,255.53 | -4,862.23 to -1,880.96 | -3,581.73 to -2,940.32 | 0/307 | -6,438.06 |
| TabRivet ramps vs XGBoost 3.4.1 | -3,093.39 | -4,707.26 to -1,798.44 | -3,338.26 to -2,775.54 | 0/307 | -6,439.18 |
| XGBoost 3.4.1 vs XGBoost 3.2.0 | -162.14 | -550.61 to +247.64 | -256.39 to -107.16 | 0/307 | +1.12 |
| TabRivet scalar vs XGBoost 3.4.1 | -2,882.74 | -4,349.90 to -1,691.59 | -3,130.22 to -2,555.15 | 0/307 | -5,682.72 |

### Concrete · random · 160 mixtures · MPa

Equal-unit RMSE ↓: TabRivet scalar 5.63650 · TabRivet ramps 6.03367 · XGBoost 3.2.0 4.91766 · XGBoost 3.4.1 5.09420.

| First vs second | Full gap | Middle 95% | Omit one | Ties or reversals | Equal-unit gap |
|---|---:|---:|---:|---:|---:|
| TabRivet ramps vs TabRivet scalar | -0.46688 | -0.96450 to +0.04327 | -0.54000 to -0.33976 | 0/160 | -0.39717 |
| TabRivet ramps vs XGBoost 3.2.0 | -1.21932 | -1.84902 to -0.59080 | -1.36450 to -1.09185 | 0/160 | -1.11600 |
| TabRivet ramps vs XGBoost 3.4.1 | -1.06452 | -1.83659 to -0.26410 | -1.27908 to -0.91877 | 0/160 | -0.93946 |
| XGBoost 3.4.1 vs XGBoost 3.2.0 | -0.15480 | -0.39464 to +0.08860 | -0.18435 to -0.08542 | 0/160 | -0.17654 |
| TabRivet scalar vs XGBoost 3.4.1 | -0.59764 | -1.23378 to +0.00361 | -0.74472 to -0.49032 | 0/160 | -0.54229 |

### Concrete · grouped · 86 mixtures · MPa

Equal-unit RMSE ↓: TabRivet scalar 5.80776 · TabRivet ramps 5.39203 · XGBoost 3.2.0 4.98255 · XGBoost 3.4.1 5.05194.

| First vs second | Full gap | Middle 95% | Omit one | Ties or reversals | Equal-unit gap |
|---|---:|---:|---:|---:|---:|
| TabRivet ramps vs TabRivet scalar | +0.36299 | -0.28964 to +0.99933 | +0.25704 to +0.56194 | 0/86 | +0.41573 |
| TabRivet ramps vs XGBoost 3.2.0 | -0.24021 | -1.07811 to +0.58564 | -0.39264 to -0.01240 | 0/86 | -0.40948 |
| TabRivet ramps vs XGBoost 3.4.1 | -0.23020 | -1.04939 to +0.55117 | -0.39270 to -0.00269 | 0/86 | -0.34009 |
| XGBoost 3.4.1 vs XGBoost 3.2.0 | -0.01000 | -0.20474 to +0.16631 | -0.04312 to +0.05319 | 5/86 | -0.06939 |
| TabRivet scalar vs XGBoost 3.4.1 | -0.59319 | -1.31192 to +0.13683 | -0.75321 to -0.47457 | 0/86 | -0.75582 |
