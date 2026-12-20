# Example data

The small CSV splits are included. Run the [recipes](../docs/recipes.md)
from the repository root. Select a model with `validation.csv`, then evaluate
on `test.csv`. The nineteen adapted UCI datasets (including [Iris](iris/README.md)) are available under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The creators and
UCI do not endorse these examples.

For a four-row example with no downloads, use the invented
[bell recordings](bells/README.md) to compare equal and weighted training.
Then run `cargo run --locked --no-default-features --example weighted_evaluation`
to compare [the same two predictions per recording and per listener](bells/README.md#change-who-counts-at-evaluation).

For grouped cross-validation, [hold out a bus stop](stops/README.md).
Start with nine invented trips, compare three ways to combine errors,
then fit on one stop and test on the other.

For delayed labels, [check six fictional orders](../docs/time-folds.md#which-labels-are-missing)
in [clock.csv](shipments/clock.csv). Move the cutoff from day 20 to day 21.
Which validation label becomes visible?

For unlabeled titles, `cargo run --locked --no-default-features --example story_search`
compares BM25 and TF-IDF on [six fictional harbor headlines](harbor/catalog.csv).
Edit [search.yaml](harbor/search.yaml) to change the second search.
The example saves both indexes in temporary files and checks every result
after reopening. To keep an index for another run, follow the
[three CLI commands](../docs/story-search.md#save-the-index-for-later).

For labeled text, [classify six restaurant reviews and find a similar sentence](reviews/README.md#find-an-earlier-review).
The [Rust example](review_neighbors.rs) shares one encoding between
the classifier and the search query.

| Folder | Credit and original archive | Train / validation / test | Changes |
| --- | --- | --- | --- |
| `wine` | S. Aeberhard and M. Forina, [Wine](https://doi.org/10.24432/C5PC7J) (1992), UCI [archive](https://archive.ics.uci.edu/static/public/109/wine.zip) | 109 / 35 / 34 | Add a header; subtract one from the cultivar ID. Sort by SHA-256 of the original line. Within each class, assign three of each five rows to train, one to validation, one to test. |
| `mpg` | R. Quinlan, [Auto MPG](https://doi.org/10.24432/C5859H) (1993), UCI [archive](https://archive.ics.uci.edu/static/public/9/auto+mpg.zip) | 280 / 58 / 60 | Add a header; drop names, keep missing horsepower as blank. Split by model year: 1970–78, 1979–80, 1981–82. |
| `cars` | M. Bohanec, [Car Evaluation](https://doi.org/10.24432/C5JP48) (1988), UCI [archive](https://archive.ics.uci.edu/static/public/19/car+evaluation.zip) | 1,152 / 288 / 288 | Add a header. Map unacc, acc, good, vgood to 0–3. Group by price, doors and boot. Sort query keys by SHA-256; allocate 32, 8 and 8 complete groups. Sort each split by query and option. |

The car grades come from a decision rule. The search queries are our
example construction, not observed user choices. Each option combines
maintenance, seating and safety. To reproduce the splits, extract the three
archives in one folder, then run:

```sh
cargo run --locked --example prepare -- path/to/extracted data/rebuilt
```

[`prepare.rs`](prepare.rs) verifies each source table by SHA-256 before
writing any CSV. Compare the generated files with the corresponding splits
under `examples/`. Existing files are protected.

## Choose a member count

Preview [two settings](cars/members.yaml), train them on the same three
seeds and [inspect one validation car](member_grid.rs) without refitting:

```sh
cargo run --locked --example member_grid
cargo tabrivet tune examples/cars/classifier.yaml --grid examples/cars/members.yaml --run runs/car-members
cargo run --locked --example member_grid -- --models runs/car-members
```

On seed 123 both models guessed grade 1 for car 133. Which gave the
correct grade (0) the higher probability? [Compare all six fits](../benchmarks/README.md#car-evaluation-member-grid).
For a grid on a [separate drive](../docs/config.md#use-an-external-drive),
pass `--grid @data/cars/members.yaml` to both `tune` and the example.
The base recipe still locates the train and validation CSVs.

## Four-way calibration splits

| Folder | Credit and original archive | Train / validation / calibration / test |
| --- | --- | --- |
| `abalone` | W. Nash, T. Sellers, S. Talbot, A. Cawthorn and W. Ford, [Abalone](https://doi.org/10.24432/C55C7W) (1994), UCI [archive](https://archive.ics.uci.edu/static/public/1/abalone.zip) | 2,440 / 453 / 620 / 664 |
| `banknote` | V. Lohweg, [Banknote Authentication](https://doi.org/10.24432/C55P57) (2012), UCI [archive](https://archive.ics.uci.edu/static/public/267/banknote+authentication.zip) | 829 / 151 / 189 / 203 |

We added column names and kept the original feature values and targets
(ring count and class ID). To verify the bundled splits with Rust:

```sh
cargo xtask calibration-data examples
```

This checks each ZIP's SHA-256 before reading it. For offline use, set
`ABALONE_ARCHIVE` and `BANKNOTE_ARCHIVE` to local ZIP paths. Omit `examples`
to rebuild under `data/calibration`. The [splitter](../xtask/src/datasets.rs)
hashes the features only: raw category bytes and little-endian float32
measurements with zero normalized to positive zero. Sort by SHA-256.
Read the first eight digest bytes as a big-endian integer modulo 100:
0–59 train, 60–69 validation, 70–84 calibration, 85–99 test. Identical
inputs stay together, even when labels differ. These are demonstrations
of [intervals and class sets](../docs/calibration.md) on small tables.

To adjust the confidence of a [three-member classifier](banknote/shared.yaml):

```sh
cargo tabrivet train examples/banknote/shared.yaml --run runs/notes
cargo run --locked --no-default-features --example shared_temperature -- runs/notes
```

The [example](shared_temperature.rs) fits a single temperature on the
mean probabilities using 189 calibration notes. It writes a new
`temperature.json` in the run folder. Compare test log loss ↓, Brier ↓
and the review queue, then [use the same JSON with the CLI](../docs/classification.md#adjust-a-shared-classifier).
It also checks the top label and its probability against the full result
on four notes, using raw rows, fitted dense inputs and CSR.
[Choose a shortlist method](../docs/classification.md#choose-a-shortlist-by-input)
or [compare heap use](../docs/shared-scratch.md).

To compare three CPU input formats, [score the first two Abalone
validation rows](score_rows.rs) without training support in the application:

```sh
cargo tabrivet train examples/abalone/regression.yaml --run runs/shells
cargo run --locked --release --no-default-features --example score_rows -- runs/shells/best.safetensors
```

The example checks feature order, compares predictions and prints the
payload size of each matrix. [Compare warm requests, p99 and process
RAM](../docs/row-projection.md) for all 453 validation rows.

## Recognize a letter

D. Slate, [Letter Recognition](https://doi.org/10.24432/C5ZP40) (1991),
UCI [archive](https://archive.ics.uci.edu/static/public/59/letter+recognition.zip),
CC BY 4.0. We added headers, mapped A–Z to 0–25 and kept all 16 shape
measurements. Each original row describes a distorted capital letter.
Hash the 16 unsigned feature bytes with SHA-256, then use the same
four-way split rule above. We keep identical inputs together instead of
using the original 16,000/4,000 split. This gives 12,136 training, 1,891
validation, 2,963 calibration and 3,010 test examples.

```sh
cargo xtask letters examples
```

This verifies the ZIP digest and all four CSVs. Set `LETTERS_ARCHIVE` to
use a local ZIP. Omit `examples` to rebuild under `data/recognition/letters`.
Try the [three-letter shortlist](../docs/classification.md#shortlist-three-letters),
[find the closest training rows](../docs/letter-neighbors.md#save-every-match-from-the-command-line)
or [calibrate probabilities](../docs/confidence.md) on the separate 2,963 letters.

## Handwritten digits

E. Alpaydin and C. Kaynak, [Optical Recognition of Handwritten
Digits](https://doi.org/10.24432/C50P49) (1998), UCI
[archive](https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip),
licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
We added a header to the processed tables. Each `pRC` counts the
ink pixels in a 4 × 4 block, at row R and column C of the 8 × 8 grid.
Counts run from 0 to 16. `class` is the original digit 0–9.

```sh
cargo xtask digits examples
cargo playbook --only digits
```

The [splitter](../xtask/src/datasets/digits.rs) preserves the original
`optdigits.tes` in order: all 1,797 examples from 13 separate writers.
For each of the 3,823 `optdigits.tra` examples from 30 writers, hash the
64 unsigned input bytes, in row order, with SHA-256. Read the first
eight digest bytes as a big-endian unsigned integer modulo 100. Buckets
0–79 go to training (3,054), 80–99 to validation (769). Keep source order
within each file and check that no input crosses splits. Only the test
split holds out writers.

`cargo xtask digits examples` verifies the downloaded ZIP and all three
CSVs. Set `DIGITS_ARCHIVE` to a local ZIP for offline use. Omit `examples`
to rebuild under `data/recognition/digits`.

To see why the third guess matters, fit [three seeds](ensemble.yaml)
and run the [inference-only example](digit_shortlist.rs):

```sh
cargo tabrivet tune examples/digits/classifier.yaml --grid examples/ensemble.yaml --run runs/numbers
cargo run --locked --no-default-features --example digit_shortlist -- runs/numbers/trial-001 414
```

Try rows 64, 414 and 34. The correct digit appeared at ranks 2, 3 and 5,
respectively. [Explore the guesses and export a CSV](../docs/ensemble-review.md#shortlist-three-digits).

## Smartphone activities

J. Reyes-Ortiz, D. Anguita, A. Ghio, L. Oneto and X. Parra,
[Human Activity Recognition Using Smartphones](https://doi.org/10.24432/C54S4K)
(2013), UCI Machine Learning Repository, [archive](https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

One row represents **2.56 seconds** of motion recorded by a waist-worn
phone at **50 Hz**. The UCI team filtered and segmented the signals into
128-sample windows with 50% overlap. We summarize the three axes of
body acceleration, angular velocity and total acceleration using the
mean, population standard deviation, minimum and maximum. These **36**
inputs are computed from the inertial signals, not the supplied
561-feature table. We parse `f32` samples, accumulate moments in `f64`
and round each result to `f32`. No inputs are missing.

| Split | People | Windows | Walk | Up | Down | Sit | Stand | Lie |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Training | 17 | 5,962 | 1,006 | 871 | 790 | 1,041 | 1,110 | 1,144 |
| Validation | 4 | 1,390 | 220 | 202 | 196 | 245 | 264 | 263 |
| Test | 9 | 2,947 | 496 | 471 | 420 | 491 | 532 | 537 |

Subtract one from the original class ID to obtain `activity` 0–5, in
table order. Preserve the original test subjects **2, 4, 9, 10, 12, 13,
18, 20 and 24**. Sort the 21 development subject IDs and use every fifth
one for validation: **7, 16, 23 and 29**. Keep source order within each
file. `subject` is for auditing only. Randomly splitting the windows
could put overlapping samples on both sides of a split.

For a [five-fold split by participant](../docs/folds.md), preview
`cargo tabrivet group-folds examples/motion/classifier.yaml --group subject`.
Only the 5,962 training windows enter the folds. The paired comparison
uses the original validation file to choose when to stop each fit.

```sh
cargo playbook --only motion
cargo xtask motion examples
```

The first command runs offline. The [preparer](../xtask/src/datasets/motion.rs)
checks the UCI ZIP hash, rebuilds the features with
[`SignalStats`](../src/features/signal.rs) and compares the CSVs byte
for byte. Omit `examples` to rebuild under `data/signals/motion`, or
set `MOTION_ARCHIVE` to the original outer ZIP for an offline check.

## Spambase

Mark Hopkins, Erik Reeber, George Forman and Jaap Suermondt,
[Spambase](https://doi.org/10.24432/C53G6X) (1999), UCI,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The [original archive](https://archive.ics.uci.edu/static/public/94/spambase.zip)
contains message statistics, not email text. The [spam recipe](spam/classifier.yaml)
uses all 57 measurements. The target `spam` is 1 for spam, 0 otherwise.

| Split | Messages | Spam | Distinct input vectors |
| --- | ---: | ---: | ---: |
| Train | 2,871 | 1,126 | 2,560 |
| Validation | 875 | 333 | 829 |
| Test | 855 | 354 | 818 |

We added a header, gave the six punctuation columns descriptive names
and normalized line endings. The first 48 fields are percentages of
words and the next six percentages of characters (`; ( [ ! $ #`).
`0.5` means half a percent. The last three are mean and maximum capital
run length and total capital letters. Zeros count as observations.

The [Rust preparer](../xtask/src/datasets/spam.rs) hashes just the 57
inputs in source order as little-endian float32 bytes (both zeros become
`+0`). Sort by SHA-256, preserving source order within ties. The first
eight bytes as a big-endian integer modulo 100 assign 0–59 to training,
60–79 to validation and 80–99 to test. We retain all 4,601 rows, even
the three pairs with identical measurements and opposite labels. No
vector crosses splits. Senders, topics and near copies may still overlap.
Names, area codes and workplace terms may identify this mail collection.

```sh
cargo xtask spam examples
```

Set `SPAM_ARCHIVE` to the downloaded ZIP for offline verification.
Omit `examples` to rebuild under `data/review/spam`.

To [compare review queues](../docs/ensemble-review.md), train three
seeds and run the [inference-only Rust example](ensemble_review.rs):

```sh
cargo tabrivet tune examples/spam/classifier.yaml --grid examples/ensemble.yaml --run runs/inbox
cargo run --locked --no-default-features --example ensemble_review -- runs/inbox/trial-001
```

On validation, one queue gives 87 places, while rounding down the same
10% within each `word_freq_make` group gives 67 in total.

## Bank Marketing

S. Moro, P. Rita and P. Cortez, [Bank Marketing](https://doi.org/10.24432/C5K306)
(2014), UCI, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
See also Moro, Cortez and Rita,
[A Data-Driven Approach to Predict the Success of Bank Telemarketing](https://doi.org/10.1016/j.dss.2014.03.001).
Use `bank-additional-full.csv` inside `bank-additional.zip` from the
[outer archive](https://archive.ics.uci.edu/static/public/222/bank+marketing.zip).

| Split | Source rows (1-based) | Contacts | Subscriptions |
| --- | --- | ---: | ---: |
| Train | 1–24,712 | 24,712 | 1,188 |
| Validation | 24,713–32,950 | 8,238 | 912 |
| Test | 32,951–41,188 | 8,238 | 2,540 |

The [preparer](../xtask/src/datasets/bank.rs) preserves UCI’s date order
(May 2008–November 2010). Cut after 60% and 80% of rows, rounded down.
Boundaries can split a day. The table has no client ID or exact timestamp,
so these are later **contacts**, not necessarily new people.

Predict a recorded subscription just before a scheduled call. We rename
`y` to `subscribed` (`yes` → 1, `no` → 0), convert the delimiter, subtract
the current call from `campaign` to get `prior_calls`, and keep `unknown`
as a category. We remove duration, known only after the call, and five
economic series without as-of publication times. We replace `pdays=999`
with `(pdays_known, pdays_or_zero) = (0, 0)` and other values with
`(1, days)`. The flag means **days available**: 4,110 rows with `999`
still report earlier contacts in `previous`. All 15 genuine zero-day
intervals retain the flag. Only six training contacts have known recency. The selected
[recipe](bank/classifier.yaml) leaves those two columns, month and weekday
out of the model. They remain available for analysis. The label cannot
tell us whether calling caused a subscription.

```sh
cargo xtask bank examples
```

Set `BANK_ARCHIVE` to the outer ZIP for offline verification. Omit
`examples` to rebuild under `data/review/bank`. Both commands above
check the archive SHA-256 and compare existing splits byte for byte.

To score two contacts with the [Ramp 9 timing recipe](bank/ramp9.yaml),
train three seeds and run the [Rust example](bank_mean.rs):

```sh
cargo tabrivet tune examples/bank/ramp9.yaml --grid examples/ensemble.yaml --run runs/bank-mean
cargo run --locked --release --no-default-features --example bank_mean -- runs/bank-mean
```

We got **0.041809** and **0.051507** for the first two validation rows.
The numeric order here is `prior_calls`, `previous`, `age`.
[Compare latency, allocations and peak RAM](../docs/ensemble-inputs.md).

## Daily rental counts

H. Fanaee-T, [Bike Sharing](https://doi.org/10.24432/C5W894) (2013),
UCI [archive](https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip),
CC BY 4.0. `bikes` uses `day.csv`, a different table from the hourly
benchmark. We removed the row index and both counts that add up to the
target. Keep the original order and use January 2011–June 2012 for training
(547 days), July–September for validation (92) and October–December for
test (92). Use the date for splitting only.

```sh
cargo xtask daily-bikes examples
```

This checks the archive hash and compares the splits byte for byte. Omit
`examples` to rebuild under `data/daily/bikes`. Set `BIKE_ARCHIVE` to use
a local ZIP. See the [count recipe](../docs/recipes.md#predict-a-count).

## Appliance energy forecasts

Luis Candanedo, [Appliances Energy Prediction](https://doi.org/10.24432/C5VC8G)
(2017), UCI Machine Learning Repository, [archive](https://archive.ics.uci.edu/static/public/374/appliances+energy+prediction.zip),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
We selected and renamed columns, trimmed whitespace, derived lagged and
calendar inputs and split `energydata_complete.csv` by time.

**What is one row?** At `origin_time`, forecast one ten-minute reading
of appliance consumption in watt-hours at `target_time`, exactly six
readings later. The target is not a sum over the next hour.
Assume every reading arrives immediately, including during evaluation.

| Input | Last information used |
| --- | --- |
| `now_wh`, `lights_wh`, kitchen and living room °C and relative humidity | At the origin |
| `mean_hour_wh`, `mean_day_wh` | Last 6 or 144 readings, including the origin |
| `day_ago_wh`, `week_ago_wh` | 144 or 1,008 readings before the target |
| `hour`, `weekday` | Target calendar, known in advance (Monday = 0) |

The timestamps are audit columns. We exclude future observations, weather
and both random variables. Keep the source’s calendar as recorded, without
time-zone conversions. All **19,735** rows come from one home in 2016.

| Split | Rows | First and last target | Source indices, end excluded |
| --- | ---: | --- | --- |
| Training | 12,669 | Jan 18 17:00 – Apr 15 16:20 | 1,008..13,677 |
| Validation | 3,024 | Apr 15 17:20 – May 6 17:10 | 13,682..16,706 |
| Test | 3,024 | May 6 18:10 – May 27 18:00 | 16,711..19,735 |

The first week supplies history. Omit five targets at each boundary so
the next split’s first origin equals the previous split’s last target.
Older readings remain available as history. This evaluates a rolling
forecast in the same home; it does not test transfer to other homes.

```sh
cargo xtask energy examples
cargo playbook --only energy
```

The [preparer](../xtask/src/datasets/energy.rs) checks the ZIP hash,
every ten-minute timestamp and the bundled splits byte for byte. Omit
`examples` to rebuild under `data/signals/energy`. Set `ENERGY_ARCHIVE`
to use a local ZIP.

To [compare two training histories](../docs/time-folds.md), preview
five weekly evaluation windows inside `train.csv`, then fit one
network per week in a new directory. Add `--max-train-rows 4032` to
the first two commands to keep four weeks of training. `score-folds`
checks both CSVs against the report and scores data rows 7,630–12,669.
The [Rust example](backtest.rs) fits and rescores the expanding history
in a temporary directory. The two offline checks verify the
[complete backtests](../benchmarks/README.md#one-command-for-five-weeks)
and the earlier network and tree predictions respectively.

```sh
cargo tabrivet time-folds examples/energy/forecast.yaml --time target_time --origin origin_time --test-rows 1008 --selection-rows 1008 --gap 5
cargo tabrivet backtest examples/energy/forecast.yaml --time target_time --origin origin_time --test-rows 1008 --selection-rows 1008 --gap 5 --out-of-fold --run runs/weeks
cargo tabrivet score-folds runs/weeks examples/energy/train.csv --target appliances_wh
cargo run --release --example backtest
cargo xtask backtest --archive
cargo xtask time-folds --archive
```

### Rescore saved predictions without training

Restore the [15 archived runs](../benchmarks/README.md#rescore-saved-folds)
to a new directory. The [Rust example](score_folds.rs) compares the two
forecast histories on the same readings, scores six-class Motion windows
and changes the recommendation list from three restaurants to ten.

```sh
cargo xtask score-folds --prepare runs/saved
cargo run --locked --no-default-features --example score_folds -- runs/saved
```

## Airfoil Self-Noise

T. Brooks, D. Pope and M. Marcolini (1989), [Airfoil Self-Noise](https://doi.org/10.24432/C5VW2C),
UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
One reading is a scaled sound pressure level in dB at one frequency.
Assume displacement thickness is available independently of the sound measurement.

```sh
cargo xtask airfoil
cargo xtask airfoil examples
cargo playbook --only airfoil
cargo notebooks airfoil
```

The first command rebuilds `data/acoustics/airfoil/` from the verified
[UCI archive](https://archive.ics.uci.edu/static/public/291/airfoil+self+noise.zip).
Set `AIRFOIL_ARCHIVE` to a local ZIP to work offline. The second checks
the bundled splits. The [Rust converter](../xtask/src/datasets/airfoil.rs)
preserves all six original numeric tokens and source order within each
split. It adds a header and six derived columns, writing CSV instead of TSV.

| Split | Frequency rows | Settings | Bands per setting |
| --- | ---: | ---: | ---: |
| Training | 887 | 64 | 8–18 |
| Validation | 307 | 21 | 10–18 |
| Test | 309 | 21 | 8–19 |

All 1,503 five-input vectors are distinct. Keep **all frequencies**
of a setting together. Encode `(chord_m, angle_deg, velocity_m_s,
displacement_m)` as four little-endian f64 values, mapping −0 to +0.
Sort the 106 distinct keys by SHA-256 of their 32 bytes, breaking ties
by key bytes. Cut at the nearest integers to 60% and 80%: 64 and 85.
Neither frequency nor target enters the split. No setting crosses a cut.

For frequency `f` (Hz), chord `c` (m), air speed `v` (m/s) and
displacement thickness `d` (m), append `ln(c)`, `ln(v)`, `ln(d/c)`,
`b = ln(f × d / v)`, `b²` and `ln(f)` in that order. Calculate in f64;
verification allows last-bit log library differences only when all
model inputs still agree in f32. Scales are fitted from training alone.

Use the [selected logged inputs](airfoil/regression.yaml) or
[raw inputs](airfoil/raw.yaml). The [scaled](airfoil/scaled.yaml) and
[curve](airfoil/curve.yaml) alternatives are for the
[validation-only comparison](../benchmarks/README.md#airfoil-self-noise).

For [lesson 32](../notebooks/ramps.ipynb), put frequency last in all three
recipes: [Scalar](airfoil/scalar.yaml), [Ramp 5](airfoil/ramp5.yaml) and
[Ramp 9](airfoil/ramp9.yaml). `cargo notebooks ramps` uses the raw columns,
fits the knots on training only and compares 307 validation predictions per
model. The [Rust example](piecewise.rs) prints the fitted channels and
the missing flag for four inputs.

[Lesson 33](../notebooks/ensemble.ipynb) uses the logged features and
the [three-seed grid](ensemble.yaml). To reuse the fits in a Rust
application, run the [inference example](ensemble.rs):

```sh
cargo tabrivet tune examples/airfoil/regression.yaml --grid examples/ensemble.yaml --run runs/sound
cargo run --locked --release --no-default-features --example ensemble -- runs/sound
```

The first validation prediction is the mean of three sound levels
in dB. [Check a single reading and the full validation error](../docs/ensemble.md).

## Rank restaurants for new diners

R. Medelln and J. Serna, [Restaurant & consumer data](https://doi.org/10.24432/C5DP41)
(2011), UCI [archive](https://archive.ics.uci.edu/static/public/232/restaurant+consumer+data.zip),
CC BY 4.0. Join `rating_final.csv` to `userprofile.csv` and `geoplaces2.csv`.
Keep the overall 0–2 rating, three stated preferences and five venue attributes.
Rename the two ambience fields to `company` (diner) and `ambience` (venue).
Map `?` to blank. The IDs identify groups and candidates only.

Sort the 138 diner IDs by SHA-256. Allocate 82 / 28 / 28 to training,
validation and test before looking at ratings. Drop 10 training diners
(62 rows) with constant ratings because they provide no unequal pairs.
Keep all evaluation rows. Sort by diner then venue ID. The resulting
splits have **610 / 238 / 251 rows**. A venue can occur in several splits.

To [rank by the mean of three scores](../docs/rank-ensemble.md), fit the
same recipe with three seeds. The [inference-only example](rank_ensemble.rs)
scores four list lengths and writes up to three venues per diner.

```sh
cargo tabrivet tune examples/restaurants/ranking.yaml --grid examples/ensemble.yaml --run runs/three
cargo run --locked --no-default-features --example rank_ensemble -- runs/three/trial-001 runs/three/top3.csv
```

Now [serve the 28 diners one at a time](ensemble_session.rs). Reuse
one CPU session for all three models. Compare the 84 recommendations
on standard output with `runs/three/top3.csv`. The session prints
its retained buffer size separately on standard error.

```sh
cargo run --locked --no-default-features --example ensemble_session -- runs/three/trial-001
```

Run `cargo run --example rank_weights` to compare the 17 pair weights
for the first shuffled diner under a hypothetical all-tied score order.
Then fit [both weighting rules](../docs/ranking.md#weight-the-first-ten-results)
on the same three seeds:

```sh
cargo tabrivet tune examples/restaurants/ranking.yaml \
  --grid examples/restaurants/weighting.yaml --run runs/diner-weights
```

For an application that needs only three results, [reuse a CPU ranking
session](rank_session.rs) across two validation diners:

```sh
cargo tabrivet train examples/restaurants/ranking.yaml --run runs/dining
cargo run --no-default-features --example rank_session -- runs/dining/best.safetensors
```

Try [the same example with a venue ID](../docs/rank-inputs.md#try-two-restaurant-models):

```sh
cargo tabrivet train examples/restaurants/venue.yaml --run runs/venues
cargo run --no-default-features --example rank_session -- runs/venues/best.safetensors
```

The number of fitted channels grows from 38 to 169. Both sessions
retain 224 bytes for three results on a 64-bit Mac. Look at the first
venue for `U1004`: the model with the extra feature picks `132955`.

To rebuild the splits:

```sh
cargo xtask restaurants examples
```

This checks the ZIP digest and all three CSVs. Omit `examples` to rebuild
under `data/dining/restaurants`. Set `RESTAURANTS_ARCHIVE` to use a local ZIP.

**Try two more inputs.** `cargo xtask dining` joins the coordinates and
the two `Rcuisine` lists (`usercuisine.csv`, `chefmozcuisine.csv`) to
training and validation only. It writes four versions of the tables,
seeded YAML recipes and fitted models to a new `runs/dining.*/` directory.
The [feature comparison](../docs/dining.md) includes a worked example.
Use `cargo xtask dining --archive` for the recorded results offline.

### Preview early stopping

Try the saved restaurant run with the CLI or the [Rust example](preview_stopping.rs).
Both read just `config.toml` and `metrics.jsonl`. No training step is needed.

```sh
cargo tabrivet preview-stopping examples/restaurants/seed-123 --min-delta 0,0.01 --patience 5,0
cargo run --no-default-features --example preview_stopping
```

For seed 123, the default rule chose epoch **11 of 16**. Replaying the
same curve with `min_delta: 0.01` picks epoch **1 of 6**. Compare that
forecast with `trial-002` in the [six-fit comparison](../docs/tuning.md#compare-stopping-rules).
Validation NDCG@10 ↑ falls from 0.882126 to 0.857346. With patience
disabled, both previews need epoch 17. The log ends at 16.

Pass your own run directory after `--` in the second command. Change
`StoppingGrid` to try other rules. A preview cannot recover discarded weights or predict
[scores on new diners](../docs/stopping.md#did-shorter-training-help).

### Budget a restaurant search

The [search grid](restaurants/search.yaml) lists two widths, three
learning rates and two patience values. Inspect the plan, then fit it:

```sh
cargo tabrivet tune examples/restaurants/ranking.yaml --grid examples/restaurants/search.yaml --dry-run
cargo tabrivet tune examples/restaurants/ranking.yaml --grid examples/restaurants/search.yaml --run runs/diner-search
```

Search seed 2026 draws trials **1, 3, 6 and 8**. Each gets model seeds
42, 7 and 123, for twelve fits. Check `sampling.numbers` in `report.json`
against the dry run. The `leaderboard` lists those trials by mean
validation loss ↓. To compare all twelve settings, remove `sample` from
a copy of the grid. [Use the same plan in Rust](../docs/tuning.md#put-a-budget-on-a-search).

To [pause after two settings](../docs/tuning.md#finish-a-search-in-stages),
add `--max-fits 6` to the second command on a fresh directory. When
`next_trial` is 6, run it again with `--resume` in place of `--max-fits 6`.
Look for `recovery: "reused"` on all three seeds of trials 1 and 3.

After `runs/diner-search` finishes, [grow the sample](../docs/tuning.md#grow-a-completed-search):

```sh
cargo tabrivet tune examples/restaurants/ranking.yaml --grid examples/restaurants/search.yaml --trials 6 --dry-run
cargo tabrivet tune examples/restaurants/ranking.yaml --grid examples/restaurants/search.yaml --trials 6 --extend-from runs/diner-search --run runs/diner-six
```

The preview lists all 18 fits. The second command copies the 12 earlier
models and trains only trials 4 and 10, each on the same three seeds.
Keep `--trials 6` when resuming `runs/diner-six` after an interruption.

## Predict the next news section

D. Heckerman, [MSNBC.com Anonymous Web Data](https://doi.org/10.24432/C5390X)
(1999), UCI [archive](https://archive.ics.uci.edu/static/public/133/msnbc+com+anonymous+web+data.zip),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The
[Rust extractor](../xtask/src/datasets/msnbc.rs) verifies the ZIP and reads
the September 28 log in file order: **989,818 visitors, 4,698,794 requests**.
One line is one visitor. Requests served from caches may be absent.

Keep one row for each of the 246,859 visitors with at least six requests.
Convert the 17 IDs to zero-based indices in [the sequence file’s own
header order](msnbc/sections.csv). The prose summary lists the MSN sections
in different positions. `lag5` through `lag1` are the first through fifth
requests as categorical inputs. [Four counts](../src/features/history.rs)
use only those five. `next` is request six. Drop later requests and IDs.

Hash the one-based visitor ordinal among all nonempty sequence lines
as a big-endian `u64` with SHA-256. Read the first eight digest bytes as
a big-endian integer modulo 100: 0–69 train, 70–84 validation, 85–99 test.
Keep source order in each split: **172,530 / 37,053 / 37,276** visitors.
Different visitors can follow identical paths. There is no across-day test.

```sh
cargo playbook --only msnbc
cargo xtask msnbc examples
```

The first command runs offline. The second rebuilds and checks all four
CSV files byte for byte. Omit `examples` to rebuild in `data/clicks/msnbc`,
or set `MSNBC_ARCHIVE` to a local copy of the original ZIP.

To reuse [one class shortlist](class_session.rs) across all 37,053
validation visitors, fit the full recipe with three seeds. The example
also prints each member’s top three for one visitor. Try row 13, then
27243. Count rows from 1 after the header.

```sh
cargo tabrivet tune examples/msnbc/next.yaml --grid examples/ensemble.yaml --run runs/newsstand
cargo run --locked --release --no-default-features --example class_session -- runs/newsstand/trial-001 13
```

[Compare the next sections and the heap requests](../docs/class-session.md)
or run `cargo xtask class-session --archive` without fitting.

To keep the lists for random access, [score each distinct history once](class_groups.rs).
Both runs count the same 32,322 top-three hits on the original fits.
The first scores 8,002 rows. The second scores 32,007 because a history
can recur in later batches. Readers 14 and 25 share a list but have
different labels. [Measure the cost of the indices](../docs/row-groups.md).

```sh
cargo run --locked --release --no-default-features --example class_groups -- runs/newsstand/trial-001 csr 37053
cargo run --locked --release --no-default-features --example class_groups -- runs/newsstand/trial-001 dense 32
```

For a [second comparison](../docs/sections.md), run `cargo xtask sections`.
It copies the data into a fresh run, adds `unit` and `section_weight` to
training only, and writes YAML recipes beside the copies. Counts come from
the fifth section (`lag1`), never the sixth (`next`). See the
[weight formula and frozen split hashes](../benchmarks/sections-protocol.md).

## Recover a hidden site area

J. Breese, D. Heckerman and C. Kadie, [Anonymous Microsoft Web Data](https://doi.org/10.24432/C5VS3Q)
(1998), UCI [archive](https://archive.ics.uci.edu/static/public/4/anonymous+microsoft+web+data.zip),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Each visitor
has an **unordered set** of site areas visited in one week in February
1998. There are no timestamps or judgments of dislike.

```sh
cargo playbook --only msweb
cargo xtask msweb examples
```

The first command is offline. The second checks the ZIP digest and all
five CSVs byte for byte. Set `MSWEB_ARCHIVE` to a local ZIP, or omit
`examples` to rebuild under `data/web/msweb/`.

The [extractor](../xtask/src/datasets/msweb.rs) checks **32,711** development
visitors (98,654 visits) and **5,000** test visitors (15,191 visits).
Both files start at visitor 10001. Prefix the original numbers with
`d` and `t` respectively; never join them. Check that the catalog agrees,
then map the 294 noncontiguous Vroot codes to columns 0–293 in numeric
order. [areas.csv](msweb/areas.csv) keeps titles, paths and original codes.

For each hash, read the first eight SHA-256 bytes as an unsigned big-endian
integer. Hash the UTF-8 string `split:10001` (substitute the original ID)
modulo 100 to partition development visitors. Keep the source test file
separate. Each eligible query hides **one** area: sort the IDs and remove
the zero-based position given by hashing `hide:d10001` or `hide:t10001`
modulo the set size. Save the other IDs in `seen` and the removed one in
`hidden`. A visitor with only one area cannot supply both.

| File | Selection | Visitors |
| --- | --- | ---: |
| `reference.csv` | 0–59, full sets including singletons | 19,522 |
| `train.csv` | 60–84, at least two areas | 5,779 |
| `validation.csv` | 85–99, at least two areas | 3,398 |
| `test.csv` | UCI test visitors with at least two areas | 3,453 |

The [playbook](msweb/mod.rs) builds visitor counts, cosines and
[association rules](../docs/features.md#is-a-pair-more-common-than-chance)
from **reference only**. Fit TF-IDF on the area titles and paths. Exclude
visible areas from every list. Each training query compares the hidden
area with 31 unobserved areas sampled uniformly without replacement.
[`sample_unseen`](../docs/ranking.md#sample-training-alternatives) blocks
the visible IDs and target. It seeds ChaCha8 with all 32 SHA-256 bytes
of `negatives:<prefixed ID>`. Every model gets the same sample. Validation and test score
**every unseen area**. Ties prefer lower area IDs.

The CLI expects the expanded CSVs and [recipe](msweb/ranking.yaml) in
the **printed run folder**. Replace `RUN` with that folder:

```sh
cargo tabrivet tune RUN/msweb/study.yaml --grid examples/msweb/ablation.yaml --run runs/web-grid
```

Four input sets × three seeds. Select by mean validation NDCG@10 ↑,
then use the first seed, 42. `cargo playbook --only msweb --test`
generates the held-out candidates and evaluates that fixed recipe.
`msweb/ranking/ranked.csv` contains ten IDs per visitor; `comparison.json`
includes all six methods at 1, 3, 5 and 10 slots.

### Give each visitor one vote

```sh
cargo playbook --peer-votes
cargo tabrivet tune RUN/msweb/study.yaml --grid examples/msweb/vote-grid.yaml --run runs/vote-grid
```

Use the **new** printed `RUN` folder. A visitor who saw A, B and C
gives half a vote each to B and C when we start at A. A visitor who
saw only A has no vote to give. Average over the eligible visitors to A.
Build this [sparse graph](../docs/features.md#split-one-vote-among-other-items)
from the reference split only.

The expanded table adds `peer_vote`, the mean vote for a candidate
across the visible areas. The grid compares the original eight inputs,
all nine, and [replacing mean confidence](msweb/votes.yaml). The last
option won on mean validation NDCG@10 ↑. `position-control.yaml` puts
mean confidence in the same final input slot for a separate check.

`msweb/votes/comparison.json` includes the vote rule and the selected
RankNet. `shuffles.json` tests peer votes, cosine and both together on
validation. To evaluate the fixed seed-42 recipe on test visitors, run
`cargo playbook --peer-votes --test`. [Compare both networks](../docs/peer-votes.md)
or [repeat the paired timings](../benchmarks/README.md#peer-votes).

## Recommend products from earlier purchases

D. Chen, [Online Retail](https://doi.org/10.24432/C5BW33) (2015), UCI
[archive](https://archive.ics.uci.edu/static/public/352/online+retail.zip),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The Rust
[extractor](../xtask/src/datasets/retail.rs) verifies the archive digest
and streams the 541,909 invoice lines. Rebuild under `data/shopping/retail`
with `cargo xtask retail`, or verify both bundled CSVs byte for byte:

```sh
cargo xtask retail examples
```

Set `RETAIL_ARCHIVE` to a local ZIP for offline verification. The ordinary
`cargo playbook --only retail` recipe uses the two bundled CSVs directly.

- Keep December 2010 through November 2011, a known customer, numeric
  invoice, stock code starting with a digit, positive quantity and price.
  Ignore canceled lines; this measures purchases, not net sales after returns.
- Choose the 128 products with the most distinct buyers **before 1 April
  2011** and a nonempty description by then. Break ties by stock code.
  Keep the earliest nonempty description (source order within a day).
  Assign zero-based item IDs in stock-code order in `catalog.csv`.
- Collapse identical day/customer/item triples. Sort by day, original
  customer ID, then item. Renumber customers in order of first appearance.
  `events.csv` keeps **79,150** events for **3,977** shoppers. Day 0 is
  1 December 2010. Omit times, invoice numbers, original IDs, location,
  prices and quantities.
- Predict purchases in four 61-day windows. Train on April–May and
  June–July, select on August–September and test on October–November.
  At each cutoff use only earlier events for features and membership.
  A returning shopper can appear in several windows. Each query ranks all
  128 products, including repeats. Only training discards constant labels.

To include votes from [similar shoppers](../docs/shoppers.md), use
`cargo playbook --shopper-votes`. For just the inputs, append
`--prepare runs/vote-inputs` with a new directory. This writes `vote10`,
`vote50` and `vote200` after the label. The [seven-input recipe](retail/shoppers.yaml)
uses only `vote200`; the [original](retail/ranking.yaml) ignores all three.
`cargo xtask shoppers --archive` checks the paired study offline.

For a paired feature study, run `cargo playbook --only retail` and replace
`EXAMPLE` with the suffix it prints:

```sh
cargo tabrivet tune runs/playbook.EXAMPLE/retail/study.yaml --grid examples/retail/ablation.yaml --run runs/retail-inputs
```

`study.yaml` starts with seven inputs, including days since the last
purchase. The [grid](retail/ablation.yaml) removes groups of features and
reuses the same seeds. `ranking.yaml` is the separate six-input recipe
used by the playbook. To vary only the seed, tune that recipe with
`examples/retail/grid.yaml` instead.

### Inspect one shopper over time

```sh
cargo run --locked --release --no-default-features --example history -- --shopper 0
cargo run --locked --release --no-default-features --example history -- --shopper 0 --within-days 8
```

The [Rust example](history.rs) reuses one log for the two training
windows and validation. It joins each purchased product to the age of its
last purchase with `Snapshot::item_ages`, then checks the next 61 days
for repeat purchases. On 1 August the shopper has 21 products in their
history. Ten qualify at 30 days, six at eight days. Try `--shopper 2000`
to see what happens before a shopper first appears.

For counts only, [look up one or more shopper IDs directly](../docs/retail.md#look-up-one-shopper):

```sh
cargo run --quiet --locked --no-default-features --example history -- \
  --counts-before 304 --shopper 0,3976,0 --max-bytes 416
```

Read `row,shopper,item,days` from standard output. Each day strictly
before the cutoff counts once per product. The CSV preserves both
copies of shopper 0 and prints `1,3976,,` for the empty row. The
summary on standard error gives the logical size of the count matrix.

If you already know the catalog size, add `--products 128` to read
only `events.csv`. Use `--data` for a folder containing your own
`day,shopper,item` CSV and set `--products` to the full width, including
unsold items. The [event index](../docs/retail.md#work-from-events-alone)
accepts unsorted purchases and counts same-day duplicates once.

The example streams named columns in any order. Set a limit on **input records**.
Try this small [receipt file](tickets/events.csv) with an extra notes column:

```sh
cargo run --quiet --locked --no-default-features --example history -- \
  --data examples/tickets --products 3 --max-events 8 --counts-before 5 --shopper 7
```

The bag (item 1) appears on two distinct days before day 5. Change
`--max-events 8` to `--max-events 7`: record 8 fails even though it
belongs to another shopper. [Trace the receipts](../docs/purchase-csv.md).
For the bundled Retail files, `--max-events 79150` fits exactly in
both `history` and `live_shoppers`.

Replace `--shopper 7` with `--all-shoppers` for all earlier buyers
in ascending ID order. Add `--max-bytes 64` on a 64-bit host. The
two IDs, three offsets and three counts fit exactly. [Try an earlier
date](../docs/purchase-csv.md#export-every-earlier-buyer). To keep empty
or repeated rows instead, supply explicit IDs with `--shopper`.

If you can consume each row immediately, replace `--max-bytes 416`
with `--session-bytes 1536`. A [history session](../docs/retail.md#borrow-one-history-row-at-a-time)
reuses one row and its counters for the same CSV output. Budget 12
bytes per product, independent of the number of shopper IDs.
Run `cargo run --locked --release --no-default-features --example history_session`
to check the [single-shopper allocation probes](../benchmarks/history-session-protocol.md)
on the bundled catalog.

### Predict a repeat purchase

```sh
cargo run --locked --release --no-default-features --example repurchases -- runs/again
cargo tabrivet check runs/again/repurchase.yaml
cargo tabrivet train runs/again/repurchase.yaml --run runs/again/fit --quiet
cargo tabrivet predict runs/again/fit/best.safetensors runs/again/validation.csv -o runs/again/scores.csv
```

Choose a new directory. The [Rust example](repurchases.rs) writes 44,884
training and 30,946 validation rows plus a [binary recipe](retail/repurchase.yaml).
Each row asks whether a shopper bought the same product again in the
next 61 days. `frequency` counts earlier purchase days, `recency` is the
number of days since the last one, and `key` joins the IDs with `:`.
The first validation row is `2,13,0:0,0`. Read `probability_1` in the
first output row for the chance of a repeat purchase (**24.80%** here).

The 25,844 distinct training keys exceed the exact dictionary limit.
The recipe uses [256 buckets](../docs/config.md#bound-a-large-category).
To compare without the key, remove `categorical`, `hash_buckets` and
`min_frequency` together and train in another directory. Only add
`--include-test` to the generator when ready for October and November.
See the [paired benchmark](../benchmarks/README.md#hashing-shopper-and-product-keys)
for the three-seed comparison, including the cost of a wider input.

To see which column is active for `0:0`, generate three shared recipes
and train one. The [Rust example](shared_key.rs) checks the winning class
and probability, then finds column 38 in the fitted sparse row.

```sh
cargo run --locked --no-default-features --example repurchases -- runs/keys --shared
cargo tabrivet train runs/keys/256.yaml --run runs/keys/256 --quiet
cargo run --locked --no-default-features --example shared_key -- runs/keys/256/best.safetensors
```

Compare [one prediction with a batch](../docs/shared-categories.md#when-does-a-batch-help)
or [replay all 39 allocation comparisons](../benchmarks/README.md#shared-categorical-inputs).

### Rerank a product shortlist in memory

`cargo notebooks candidates` trains one retail model and compares
10, 50 and all 128 products for ten slots. Use the printed `lab` directory
in place of `lab.EXAMPLE` to run [the scoring worker](rerank.rs) once
or [compare three methods](../benchmarks/README.md#in-memory-ranking-vs-csv):

```sh
cargo run --locked --release --no-default-features --example rerank -- runs/lab.EXAMPLE/ranker/best.safetensors --pool 50
cargo xtask rerank runs/lab.EXAMPLE/ranker/best.safetensors
```

The worker keeps product text sparse by default. Try `--method direct`
for dense text, or `--method csv` for the dense file-based workflow.
Omit `--pool` to score all items. Pair the model with its own catalog
and event definitions.

### Retrieve candidates from a larger catalog

```sh
cargo run --locked --release --no-default-features --example candidates
cargo xtask retail --all-items
cargo xtask candidates data/shopping/retail-full
```

The first command works offline on the bundled 128 products. The second
uses the same verified UCI workbook, filters and dates, but keeps **all
2,877 products** with a known description before 1 April. This creates
`catalog.csv` and `events.csv` in `data/shopping/retail-full/`, with
**302,614 shopper–product–day events** from **4,277 shoppers**. IDs
are local to each extraction. Repeating the command verifies both CSVs.

The last command compares three ways to retrieve up to 10 or 50 products
per returning shopper. [The Rust example](candidates.rs) uses purchase
days through July and a TF-IDF vocabulary fitted on the frozen catalog.
Only August and September supply validation labels. A zero similarity
does not fill an empty slot. For a score-ordered CSV use a new path:

```sh
cargo run --locked --release --no-default-features --example candidates -- --data data/shopping/retail-full --top-k 50 --output candidates.csv
```

### Try a smaller set of available products

```sh
cargo run --locked --no-default-features --example active_products
cargo run --locked --no-default-features --example active_products -- --precision int8 --top-k 5
cargo run --locked --no-default-features --example active_products -- --precision int8 --top-k 5 --sparse
```

[Search dense vectors](active_products.rs) for products sold in the
week before 1 October but never bought by shopper 0. On the bundled
catalog, filtering the five global winners leaves no suggestions.
[Searching the 102 eligible rows](../docs/embeddings.md#search-only-eligible-products)
returns five. Try `--shopper 1` or `--data data/shopping/retail-full`.
The example uses [`history_for`](../docs/retail.md#look-up-one-shopper)
to retrieve just the requested shopper’s counts. An empty row means
there are no earlier purchases from which to build a cosine query.
Product and shopper IDs belong to the chosen extract. With the full
catalog, use `--top-k 50` to [follow a bag to rank 38](../docs/dense-filter.md#find-the-bag).
Run `cargo xtask dense-filter --archive` offline to check both precisions.
Add `--sparse` to the example to [keep both matrices in CSR](../docs/embeddings.md#keep-sparse-product-vectors-sparse).
The final line reports the caller’s reserved bytes. Compare IDs and
scores against the same `--precision` and `--top-k` without `--sparse`.
On the bundled catalog, use `--sparse --explain 74` to see the
[three words behind the lunch bag’s score](../docs/csr-cosine.md#which-words-put-the-bag-ahead).
Try `--explain 27` instead. Why does rounding hurt the cake stand more?

For the same scores, [follow the words](../docs/csr-cosine.md#follow-the-words)
with `--inverted` instead of `--sparse`. Compare the output of these
two commands. Why does product 0 appear without a shared word?

```sh
cargo run --locked --no-default-features --example active_products -- --sparse --shopper 9 --top-k 50 --explain 0
cargo run --locked --no-default-features --example active_products -- --inverted --shopper 9 --top-k 50 --explain 0
```

Replace `--explain 0` with `--trace-json` to export the 26 word lists,
120 eligible product IDs and final results for shopper 9. `lists` keeps
the original catalog IDs including excluded products. [Trace the first
nine words](../docs/inverted-cosine.md#follow-one-word) and see why 41
visits reach only 23 eligible products. Replay the four matched searches
with `cargo xtask inverted-cosine --archive`.

For a two-source vote, specify the eligible IDs directly:

```sh
cargo run --locked --no-default-features --example hybrid_query -- --shopper 0 --within 0,4,8,12,16,20,24,28 --exclude-seen
```

[This example](hybrid_query.rs) uses the bundled 128 products. Change
the sorted IDs after `--within` to try another set. Both the description
and shared-buyer searches vote on available products only. Remove
`--exclude-seen` to allow repeat purchases or omit `--within` to use
the whole catalog. Compare the first three suggestions and the scores
over all returning buyers. Recall counts every August–September purchase,
including products that were unavailable. The [Rust API](../docs/features.md#recommend-only-available-products)
also accepts an empty list and lets you change stock for each request.

### Suggest products from a shopper ID

```sh
cargo run --quiet --locked --no-default-features --example live_shoppers -- \
  --before 304 --shopper 0,3976,0 --top-k 5 --max-bytes 5540
```

The [streaming example](live_shoppers.rs) looks up counts, builds a
word profile and ranks active, unseen products for each ID. The two
requests for shopper 0 give the same five suggestions. The CSV keeps
the middle request as `1,3976,no_profile,,,,`. Try `--before 365`
without the byte limit to include that shopper’s first two purchases.

On a 64-bit machine, the command above reserves 1,536 bytes for history,
1,864 for the profile, 1,008 for eligible IDs and 1,132 for search.
The limit covers those four reusable buffers together. It excludes
the shared log, catalog and index, request IDs and CSV output. Try
`--max-bytes 5539` to see the check before any CSV is written, or
add `--precision int8` to reduce the total to **4,841 bytes**.
Int8 packs the search. The [profile still uses the original word weights](retail/online.rs).

Alternatively, use the word lists from `active_products` for a whole
stream of requests:

```sh
cargo run --quiet --locked --no-default-features --example live_shoppers -- \
  --before 304 --shopper 0,3976,0 --top-k 5 --inverted --max-bytes 5632
```

The CSV matches the first command. The caller uses a sum per product
instead of one coordinate per word. Try `--precision int8` with
`--max-bytes 5120`. [Explore both budgets](../docs/live-profiles.md#reserve-space-once).

[Move the cutoff](../docs/live-profiles.md#move-the-date) to day 372
to see `no_candidates`. The earlier purchases still count, but no
products sold in the preceding seven days. Run `cargo xtask live-profiles --archive`
to [compare the two paths](../benchmarks/README.md#build-a-profile-on-request)
from one shopper ID to a top-50 list.

To stop at the last positive cosine, try:

```sh
cargo run --quiet --locked --no-default-features --example live_shoppers -- \
  --shopper 9,598,3976 --top-k 50 --positive-only
```

Shopper 9 gets 36 products. Shopper 598 has candidates but no positive
score (`no_positive`), while 3976 has `no_profile`. Remove the flag
to fill the remaining places with zeros. [Compare list sizes and CSV bytes](../docs/live-profiles.md#how-often-does-a-list-get-shorter).

To keep all 50 places with only 32 reusable product sums:

```sh
cargo run --quiet --locked --no-default-features --example live_shoppers -- \
  --inverted --tile-products 32 --shopper 9 --top-k 50 --max-bytes 6664
```

On a 64-bit host, the [tiled search](../docs/inverted-cosine.md#reuse-32-product-sums)
uses 768 fewer caller bytes. It looks up each word four times instead
of once. Rank 37 is still product 0.

### Find products with shared buyers

```sh
cargo run --locked --release --no-default-features --example related -- --item 82
cargo xtask related
```

The [first command](related.rs) finds the green alarm clock’s nearest
neighbors by shared buyers. It also recommends up to 50 products per
shopper. Try `--neighbors 50` to keep more links per product, or
`--min-shared 20` to require 20 distinct buyers per link. Add
`--model runs/lab.EXAMPLE/ranker/best.safetensors` from the **same
catalog** to score the pool with RankNet and evaluate the final ten.
The example fits text features only for `--model`. Plain retrieval
uses an [event-only window](../docs/retail.md#export-a-purchase-window).

The second command checks that dense and sparse graphs agree across
20 fresh processes. After `cargo xtask retail --all-items`, try:

```sh
cargo xtask related data/shopping/retail-full
cargo run --locked --release --no-default-features --example window -- data/shopping/retail-full
```

The [window example](window.rs) times history and label construction.
Add `--with-pairs` to also build the dense co-purchase table. Check the
same output `sha256` both ways. `peak_rss_mib` measures the entire process.

### Give more weight to specific baskets

```sh
cargo run --locked --release --no-default-features --example related -- --item 82 --method bm25
```

Look for the bird ornament in third place. [Buyer BM25](../docs/features.md#weight-repeat-orders-with-bm25)
uses purchase days, the number of products a shopper bought and total
demand for each product. Change `--k1 1.2` and `--b 0.75` to experiment.
The returned `bm25` object records the settings. Scores are dot products.
`--min-shared` is for sparse cosine.

Run `cargo xtask buyer-bm25 --archive` for the October–November comparison.
[Change the list length](../docs/buyer-bm25.md#who-gets-a-match) to see which
buyers gain or lose their first match.

### Try several link limits

```sh
cargo run --locked --release --no-default-features --example graph_sweep -- --links 50,20,10,5,1
cargo xtask graph-sweep --archive
cargo notebooks links
```

The [worker](graph_sweep.rs) builds one peer-vote graph on the bundled
catalog, trims it to smaller limits and retrieves up to 50 products
again each time. Try `--method cosine`, `--method bm25`, `--strategy rebuild`
or `--json`.
The second command checks the [two-catalog study](../docs/graph-sweep.md)
offline. The notebook fits one RankNet and reranks both 50-link pools.

With only an `events.csv` file, specify the full catalog width. This
command reads 79,150 records, builds the August–September window and
reports **65.28% recall@50 ↑** on the bundled extract.

```sh
cargo run --locked --release --no-default-features --example graph_sweep -- \
  --products 128 --max-events 79150 --window-bytes 391384 --method bm25 --links 10
```

On a 64-bit host the 391,384 bytes cover 2,920 IDs and both sparse
matrices exactly. The graph and each recommendation pool have separate
64 MiB limits. The event reader used by `history`, `graph_sweep`,
`related` and `live_shoppers` checks `day`, `shopper` and `item`
by name, with or without an explicit input limit.

### Evaluate sparse recommendations

```sh
cargo run --quiet --locked --no-default-features --example sparse_reports
```

The [three-shopper example](sparse_reports.rs) needs no files. It
computes the same report from sparse scores and best-first lists.
Look at the third suggestion. A score of **−1** earns a first-time hit
and raises recall ↑ from **16.7% to 33.3%**. A plate missing from
the scores still counts in recall’s denominator.

To display scores as well as IDs, try changing `scores.rank_each(3, …)`
to `scores.rank_each(2, …)`. The callback sees a borrowed slice in
display order, including an empty slice for the third shopper.

For a matrix like the one in [graph_sweep](graph_sweep.rs), call
`pool.report_shortlists(&labels, &[10, 50])?` for ranking or
`pool.report_recommendations(&labels, &[10, 50])?` to add coverage.
`pool.report_discovery(&history, &labels, &[10, 50])?` also splits
repeat and first-time hits. [Explore the results and allocation costs](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/sparse-reports.html).

### Balance repeat purchases and new items

```sh
cargo run --locked --release --no-default-features --example repeats -- --reserve-every 3
cargo xtask repeats --archive
```

The [example](repeats.rs) picks a bonus per previous purchase day using
two early windows. It compares each buyer’s August–September results
against plain votes. The last row reserves every third slot for an
unseen item when available. Try `--weights 0.05,0.1,0.25` or use
`--strategy cached` to reuse the full product. `--json` includes every
score report, ranked ID checksums, timings and process peak RAM.
The second command checks [both catalogs](../docs/repeats.md) offline.

### Discount older purchase days

```sh
cargo run --locked --release --no-default-features --example decay -- --half-life-days 60 --shopper 0
```

The [Rust example](decay.rs) compares a constant bonus with one that
halves every 60 days. Try `--weight 0` to switch both bonuses off, or
`--data data/shopping/retail-full` for the larger catalog. The list uses
local shopper IDs. Both rules see the same purchases through July and
score the same August–September labels. [Write a custom age rule](../docs/features.md#give-recent-purchases-more-weight).
For the later comparison with independently selected weights, run
`cargo xtask decay --archive` and [compare the same buyers](../docs/decay.md#compare-the-same-buyers).

### Share scores across candidate pools

```sh
cargo xtask pool-reuse --archive
cargo notebooks repeats --output runs/my-shelves
cargo xtask pool-reuse runs/my-shelves/ranker/best.safetensors
```

Read the recorded timings, then run lesson 16 in a **new** directory
and benchmark its model. The [worker](pool_reuse.rs) scores each unique
shopper–product pair once, then keeps the best ten in each pool.
Compare the actual pools with identical and disjoint controls.
[See results and peak RAM](../docs/candidates.md#rerank-several-pools-together).

### Combine text and purchase history

```sh
cargo xtask hybrid
cargo run --locked --release --no-default-features --example hybrid -- --start 182
```

The first command compares three methods over April–May, June–July
and August–September 2011. It runs each method three times per window
and saves all 27 timed trials under `runs/hybrid.*/study.json`. Use
`cargo xtask hybrid data/shopping/retail-full` for the larger catalog.

The [second command](hybrid.rs) uses only events before June to predict
June–July. Compare `--method text`, `--method buyers` and `--method hybrid`.
Both inputs supply up to 50 items. [Rank fusion](../docs/features.md#6-combine-two-rankings)
combines them into at most 50. Try `--constant 0` to favor high ranks
over agreement. The default is 60.

What if the two sources return different numbers of candidates?
`--match-lengths` also scores the hybrid after shortening each shopper’s
list to the text length, then separately to the shared-buyer length.
For example, if text found 12 products, compare those with the first
12 hybrid products. `cargo xtask hybrid` saves both controls for each
window from a separate process outside the timed trials.

Check recall and NDCG on buyers, [catalog coverage](../docs/ranking.md#how-much-of-the-catalog-appeared)
on all lists, and peak RAM for each process. For August validation
(`--start 243`), add `--model runs/lab.EXAMPLE/ranker/best.safetensors`
from the matching retail catalog to see the final ten after RankNet.

### Reuse a hybrid index

```sh
cargo xtask index
cargo run --locked --release --no-default-features --example index -- --threads 2
```

The first command runs nine rounds of three methods on August validation:
**matrices** keeps separate CSR shortlists, **serial** combines them
one shopper at a time, and **parallel** does that on four threads.
All three build the same graph and inverted text index once per process.
Compare the first full search with the next three, including **peak
process RAM**. The supervisor checks every item ID and float32 score
and saves all 27 trials under `runs/index.*/study.json`.

The [second command](index.rs) runs one worker with a two-thread pool.
Use `--start 121` or `--start 182` for earlier windows. To measure the
optional larger catalog use `cargo xtask index data/shopping/retail-full`
after preparing it. [Inspect the nine rounds](../docs/indexing.md#compare-nine-rounds)
or [stream the results](../docs/features.md#7-reuse-the-catalog-across-batches).

### Search one history at a time

```sh
cargo xtask requests
```

Compare requests for **1, 4 or 16 shoppers** on an already built
index. Even-numbered shoppers supply the reference graph. Odd-numbered
shoppers supply the requests. All histories stop before August 2011.
Use `cargo xtask requests data/shopping/retail-full` to run the same
experiment on the larger catalog.

`serial` calls `search_each` once per batch. `session` reuses one
caller’s scratch buffers, scoring each row in turn. `parallel` runs
`search_each` with four threads for batches of four or sixteen. Open
`runs/requests.*/study.json` for per-process results or
`samples.jsonl.gz` for individual request times in nanoseconds.
To [count late calls](../docs/requests.md#try-a-deadline) in the
bundled measurements, run `cargo xtask requests --archive 128 --deadline-us 20`.
See [the Rust API](../docs/indexing.md#one-shopper-at-a-time) and
[how to read p99](../docs/metrics.md#is-p99-the-slowest-call).

## Detect rare events

[AI4I 2020 Predictive Maintenance Dataset](https://doi.org/10.24432/C5HS5C)
(2020), UCI [archive](https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip),
CC BY 4.0. These are synthetic observations. We renamed the six input
columns and the machine failure label. We dropped both IDs and all five
failure-mode flags, which describe the outcome. The temperatures follow
random walks, so we preserved source order instead of mixing nearby rows.

| File | Original row IDs | Failures |
| --- | ---: | ---: |
| `train.csv` | 1–6,000 | 255 |
| `validation.csv` | 6,001–7,500 | 29 |
| `decision.csv` | 7,501–8,750 | 31 |
| `test.csv` | 8,751–10,000 | 24 |

```sh
cargo xtask maintenance examples
```

This verifies the archive digest and all four CSVs. Set `AI4I_ARCHIVE`
to use a local ZIP. Omit `examples` to rebuild under `data/industry/maintenance`.
The task classifies a failure at the current observation. There is no
lead time or estimate of remaining useful life.

## Other sources

`shelf` is an original synthetic recommendation exercise. Three fictional
readers rate topics and formats on separate visits. Titles and visits are
identifiers, never features. Candidates contain new titles for each reader.
`query.csv` and `catalog.csv` demonstrate exact cosine search for one
reader. Two items share the query’s features to demonstrate stable ties.
The small split tests mechanics, not recommendation quality in production.
`bookmarks.csv` contains separate hand-written scores for five books.
Run `cargo tabrivet score-ranking examples/shelf/bookmarks.csv --group visit --target relevance`
and repeat with `--score together`. In [lesson 34](../notebooks/bookmarks.ipynb),
compare [finding the first match with finding both](../docs/rank-map.md).

See separate notes for [Iris](iris/README.md), [Bike Sharing](../docs/evaluation.md)
and the [generated scaling fixture](../docs/scale.md).
