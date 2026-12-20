# Follow-up · five known holdouts

Exploratory. Frozen after seeing the original results and before these fits.
Do specific input changes or a rare-class loss improve the original native
score? Keep the existing partitions, target values, training order, seeds
42/7/123, checkpoint rule and cost measurements. Keep every outcome. No
search, recipe selection, pooled leaderboard or change to library defaults.
Report the test mean, SD, paired wins against the original scalar model and
the original ramps where available. Improvement requires a better mean
and at least two paired wins. These tests are no longer blind.

* **Bike:** retain all seven calendar inputs. Treat hour, month, day of week
  and season as categories. Add a category for hour × working-day status.
  No weather, rentals or future information.
* **Housing:** retain all original inputs. Add rooms and people per household,
  bedrooms per room and sine/cosine pairs for longitude and latitude at
  periods 0.08 × 2^j degrees, j = 0…7. Missing ratios stay missing. No
  learned geographic centers or neighborhood targets.
* **Concrete and Mixtures:** add log age, total binder (cement + slag +
  ash), water/binder, water/cement, cement/binder, slag/binder and aggregate
  (fine + coarse)/binder. Keep all original ingredients and age.
* **ECG5000:** only change the native loss. Set class weights in ID order
  to √(largest fit count / class fit count), no validation weighting. One
  training beat in the smallest class cannot establish reliable recall.
  Reuse the original tree and ridge controls without another fit.

Use the scalar recipe on the expanded inputs. For the four changed tables
refit XGBoost and ridge on exactly the same new channels as TabRivet. Reuse
the original serving, metric and runtime parity checks. `preparation_s` in
the follow-up measures just the additional input work, after the original
split. Changing inputs changes the workload: compare engines *within* that
workload and include the extra preparation cost when planning deployment.
