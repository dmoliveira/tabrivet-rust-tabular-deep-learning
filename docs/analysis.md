# Compare two CSV files

Will a model trained on older cars see familiar inputs? Run this from
the repository root. It reads the two CSVs in the Auto MPG recipe,
prints a JSON summary and saves a heatmap. Use a new output filename.

```sh
cargo tabrivet describe examples/mpg/regression.yaml --correlate horsepower,weight,year,mpg --heatmap cars.svg
```

The training file covers 280 cars from 1970–78. **All 58 validation cars
are newer** than the newest training car. That is deliberate. It tests
whether the model can predict a later year.

Working with categories instead? [Check a new batch of books](#check-classes-and-categories)
or [plot a change of season](#plot-category-shift).
For repeated observations, [check who appears in both files](folds.md#check-the-overlap).
For large files, [compare time and peak RAM on the same rows](#compare-the-same-csv-twice).

## Set a baseline before fitting

How well could you do **without looking at any inputs**? Start by
giving every car the same prediction: the mean fuel economy of the
280 training cars. On the next 58 cars the **RMSE ↓ is 11.86 mpg**.
Lower is better. A trained model should beat that on the same rows.

```sh
cargo tabrivet baseline examples/mpg/regression.yaml
cargo tabrivet baseline examples/restaurants/ranking.yaml
```

Read `train` and `comparison` side by side. They include row counts,
missing **input cells**, a CSV fingerprint and either the label counts
or the target’s range, mean and population standard deviation.
`reference` gives the rule and its score on the second file.

| Question | What the reference does | Metric |
| --- | --- | --- |
| How much? | Predict the training mean | RMSE ↓ and MAE ↓ |
| How many? | Use the training mean as a Poisson rate | Mean deviance ↓ |
| Which percentile? | Sort training labels and take rank ⌈q × rows⌉, counting from 1 | Pinball loss ↓ |
| Which class? | Use the training class proportions as probabilities; predict the most common class | Log loss ↓ and accuracy ↑ |
| Which item first? | Average over all possible orders within each query | Expected NDCG@10 ↑ |

For the restaurants the reference gets **0.8378** without using the
restaurant attributes. Why so high? Many diners rated several of their
few options positively. The 238 validation ratings belong to 28 diners,
but **5 had no positive rating**. Both the model and the reference
average over the other **23**. Each diner counts once. The calculation
uses the mean gain at each position, so you need no random seed.

In Rust, `tabrivet::data::baseline(&config)?` uses the validation file.
To evaluate a final choice on another **labeled** CSV, pass `--compare`
or use `data::baseline_csv(&schema, train, comparison)`. For **unlabeled**
inputs use `describe`. The reference gives no extra weight to rare classes.
If an observed class had zero training probability, or a positive count
had a zero training rate, the corresponding loss is infinite and appears
as `null`. A tie for most common class goes to the smaller class ID.

## Read the heatmap

<figure class="tr-heatmap">
<a href="assets/mpg-correlations.svg"><img src="assets/mpg-correlations.svg" width="626" height="402" alt="Training Pearson r. Horsepower with weight +0.86, year −0.29 and mpg −0.80, each on 278 cars. Weight with year −0.13 and mpg −0.89; year with mpg +0.29, each on 280 cars."></a>
<figcaption>Open the full-size SVG. Each cell shows Pearson r and the number of cars with both measurements.</figcaption>
</figure>

**Pearson r** describes a linear relationship. There’s no winning direction.

- **Positive:** Heavier cars tended to have more horsepower (**+0.86**).
- **Negative:** Heavier cars tended to get fewer miles per gallon (**−0.89**).
- **Near zero:** Weight had a weak linear relationship with year (**−0.13**).
  A curved relationship can also give a value near zero.

<div class="tr-scatter" data-scatter hidden>
<template><!--
{{#include ../examples/mpg/train.csv}}
--></template>
<template><!--
{{#include ../design/mpg-pairs.csv}}
--></template>
<header>
<label>Explore a pair<select></select></label>
<div aria-live="polite" aria-atomic="true"><strong></strong><span></span></div>
</header>
<svg role="img"></svg>
<p>Each dot represents one training car. Switch from weight to horsepower and watch the sample size.</p>
</div>

Why **278** instead of **280**? Two training cars have no horsepower
reading. Each pair uses just the rows where **both** values are present.
`n/a` in the SVG (`null` in JSON) means too few pairs or a constant
value among those pairs. The diagonal is omitted.

Choose 2–32 different numeric columns. You can include a regression,
quantile, count or binary target. Class IDs for multiclass tasks,
relevance grades and category codes are excluded. Correlations use
**training rows only**. To learn which inputs a fitted model relies on,
[shuffle them separately and together](embeddings.md#shuffle-related-inputs-together).

Data: [Auto MPG](https://doi.org/10.24432/C5859H) by R. Quinlan (1993),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We removed
car names and split by model year.

## Find shifts and blanks

Start with `numeric`. The signed change in mean, `mean_shift_std`, uses
the training standard deviation as its unit. A value of −0.55 means the
new mean is 0.55 training standard deviations lower.

| Input | Train mean | Later mean | Shift |
| --- | ---: | ---: | ---: |
| Year code | 74.11 | 79.50 | +2.09 |
| Weight (lb) | 3,120 | 2,746 | −0.42 |
| Horsepower | 112.27 | 89.77 | −0.55 |

The later cars were lighter on average, even though **none** fell outside
the training weight range. Check both the mean shift and `below_train_min`
or `above_train_max`. A shift is a reason to investigate the split, units
and data source. It does not measure prediction error.

`missing` counts blank, `NA` and `null` cells. `zeros` counts observed
zeros. Only observed values contribute to the mean and population
standard deviation. A constant has zero deviation. An empty column has
no bounds or mean. The shift is `null` when either mean is absent or
the training deviation is zero.

## Count affected rows once

A home gets warmer. Are the kitchen and living room unusually warm at
the **same times**? Compare the new meter inputs with training. You can
do this before you have any new labels.

```sh
cargo tabrivet describe examples/energy/forecast.yaml
cargo tabrivet describe examples/energy/forecast.yaml --compare examples/energy/test.csv
```

On validation, **229 of 3,024** rows had a number outside its training
range. On test, the kitchen exceeded its maximum on **1,673** rows and
the living room on **789**. Those counts overlap. Across all ten numeric
inputs, `row_shift.outside_numeric_range` counts **1,861 distinct rows**.
The two scans took 7.9 and 7.3 ms and peaked at 8.59 and 8.23 MiB in one
release run on an Apple M5 Pro. [Compare the errors on those rows](energy.md#what-changed-between-weeks).

| `row_shift` field | A row counts if it contains… |
| --- | --- |
| `outside_numeric_range` | A number strictly below the training minimum or above the maximum |
| `no_numeric_reference` | A number where the training column was entirely missing |
| `unseen_category` | A level absent from training, excluding blanks and known rare levels |
| `novel_input` | Any of the three conditions above, counted once |
| `missing_input` | Any missing value, even if the row also has a novel input |

In Rust, read `data::describe(&config, &[])?.row_shift` or supply an
incoming CSV with `data::describe_csv`. The scan uses one set of flags
per row and keeps no row IDs. It checks one feature at a time. A new
**combination** of familiar values can pass every check.

To check routes, for example, call
`data::describe_csv_with_pairs(&schema, train, later, &[], &[("line", "dock")])?`.
`pair_shift` counts new pairings of known levels separately from unknown
constituents. Missing cells take precedence and do not count as novelty.
`novel_rows` counts a comparison row once across all requested pairs.
The reference uses complete training pairs before rare-level pooling.
Hashed inputs compare buckets, so collisions can hide new spellings.
The report contains counts and column names only. You can request 64
distinct pairs with up to 262,144 distinct training tuples in total.

## Check classes and categories

```sh
cargo tabrivet describe examples/maintenance/classifier.yaml
```

Read `target.counts` in label order. The synthetic manufacturing data
has **5,745** normal training rows and **255** failures. A model that
always predicts normal would get 95.75% training accuracy and miss
every failure. [Choose an alert threshold](decisions.md) using the cost
of those misses. For ranking, the counts use grades 0–31 and count
**candidate rows**, not queries.

Now compare the bookshelf training data with **unlabeled** candidates:

```sh
cargo tabrivet describe examples/shelf/recommend.yaml --compare examples/shelf/candidates.csv
```

In `categorical`, `top` lists up to five values by training frequency
with counts from both files. The single training example of `braille`
is **rare** because `min_frequency` is 2. A new format such as `ebook`
would count as **unseen**. A blank counts as **missing**. These counts
are disjoint. [See how the model encodes each case](config.md#categories-and-task-settings).

When a column has [`hash_buckets`](config.md#bound-a-large-category),
`train_levels` counts occupied buckets. `top` and `shift.largest` use
labels such as `b0042` for bucket 42. `comparison_unseen` and
`row_shift.unseen_category` detect **new buckets** in that column.
A brand-new string in a familiar bucket is invisible to these checks.
The chart marks hashed columns with `#`. Both shifts use bucket shares,
before and after rare-level pooling. For example, [5,102 new Retail keys](hash-buckets.md#count-keys-before-hashing)
all landed in buckets seen during training.

**Every candidate format is familiar. Did the mix change?** Look at
`format` in the report. Audio gained **19.17 percentage points**.

| Format | Training | Candidates | Change in share |
| --- | ---: | ---: | ---: |
| Audio | 19/40 | 6/9 | +19.17 pp |
| Print | 20/40 | 3/9 | −16.67 pp |
| Braille | 1/40 | 0/9 | −2.50 pp |

**Total variation (TV)** adds up the increases in share. Equivalently,
add the absolute changes and divide by two, so a move from print to
audio counts once. Here TV is **0.1917**. Zero means identical shares;
one means no overlap. Each row counts once, including blanks.

- `shift.total_variation` uses **all levels**, even those outside `top`.
- `shift.encoded_total_variation` groups rare levels using their training
  counts, just as the encoder does. Changes within that group can cancel.
  Missing and unseen stay separate.
- `shift.largest` gives the biggest absolute change before pooling.
  `share_change` is signed: comparison share minus training share.
  All unseen values form one bucket. Ties prefer known values in UTF-8
  order, then missing, then unseen. Identical shares give `null`.

### What does pooling hide?

Change the minimum training count from **2** to **20** and then **21**.
The cards show how the encoder groups the same 40 training rows. Both
bars use the full 0–100% scale.

<div class="tr-response" data-formats hidden>
<template><!--
{{#include ../design/shelf-formats.csv}}
--></template>
</div>

At **20**, audio and braille share one input. The change visible after
encoding drops from **19.17% to 16.67%**. At **21** even print joins the
group, and encoded TV falls to zero. The candidates still contain more
audio. The model has lost the ability to tell those formats apart.

Now add an ebook and a blank. Each gets a different encoding from the
rare group, so **2/11 = 18.18%** remains visible even at 21.
`cargo notebooks retrieval` reproduces all 12 cases in `formats.csv`.
These are diagnostic examples. Choose the actual minimum using validation
ranking quality.

## Check the training vocabulary budget

```sh
cargo tabrivet describe examples/shelf/recommend.yaml --vocabulary
```

The 40 training rows use **9 of 4,096 exact levels** and **43 of
262,144 key bytes**. The report lists inputs in schema order.

| Input | Exact levels | UTF-8 key bytes | Levels below count 2 | Missing rows |
| --- | ---: | ---: | ---: | ---: |
| reader | 3 | 9 | 0 | 0 |
| topic | 3 | 17 | 0 | 0 |
| format | 3 | 17 | 1 | 0 |

The allowance is shared by exact columns. It counts each distinct,
trimmed key once, **before** `min_frequency` combines rare levels.
With hashing, the report shows configured and occupied buckets, how
many occupied buckets are below the cutoff, and missing rows. Different
strings in one bucket count together and consume no exact key budget.
Total configured buckets across columns share a separate limit of 4,096.

Only `data.train` is read. Use the recipe for the actual training slice
when checking a fold. If a key would exceed either allowance, the command
exits with an error and prints a JSON `partial` report. `row` and `feature`
locate the first rejected cell. `attempted` includes the rejected key;
`partial.exact` includes only accepted cells, including earlier features
in schema order on that row. `partial.rows` counts complete data records,
excluding the header. The largest contributors are listed separately
by levels and by bytes. The report contains no category values.

If `dock` is an appropriate input to hash, set a bucket count explicitly
in the recipe and rerun the check:

```yaml
schema:
  hash_buckets: {dock: 256}
```

Check [the effect on validation scores](hash-buckets.md#compare-the-same-pairs)
before adopting the change. In Rust, use
`data::vocabulary_csv(&schema, train_path)` and downcast an overflow error
to `data::VocabularyBudgetExceeded` for the same partial report.

## Plot category shift

```sh
cargo tabrivet describe examples/bikes/poisson.yaml --category-shift calendar.svg
```

<figure class="tr-heatmap">
<a href="assets/bikes-category-shift.svg"><img src="assets/bikes-category-shift.svg" width="664" height="434" alt="Bike validation versus training. Raw and encoded TV agree: month 83.18%, season 72.29%, year 66.73%, weather 7.94%, weekday 0.96%, holiday 0.57%, working day 0.08%. No unseen values."></a>
<figcaption>547 training days and 92 validation days. Each bar runs from 0% to 100%. Open the SVG for the full-size chart.</figcaption>
</figure>

July–September accounted for **92 of 547** training days and **all 92**
validation days. That explains the **83.18%** shift in `mnth`, even with
zero unseen months. The working-day mix barely changed. This is an
expected effect of the chronological split. Check prediction error
separately with [mean Poisson deviance ↓ and MAE ↓](recipes.md#predict-a-count).

The chart shows up to 12 inputs ordered by TV before pooling. The JSON covers every
input in schema order. To save both plots in one scan, add
`--correlate temp,hum,cnt --heatmap weather.svg` to the command above.
Use distinct new filenames.

Data: H. Fanaee-T (2013), [Bike Sharing](https://doi.org/10.24432/C5W894),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
We removed the ID and the two counts that sum to the target, then
split the daily table by date.

## Use the Rust API

```rust,ignore
use tabrivet::{Config, data};

let config = Config::load("examples/mpg/regression.yaml".as_ref())?;
let report = data::describe(&config, &["weight", "horsepower", "mpg"])?;
for col in &report.numeric {
    if let Some(shift) = col.mean_shift_std {
        println!("{}: {shift:+.2} training standard deviations", col.name);
    }
}
report.save_heatmap("inputs.svg".as_ref())?;
for col in &report.categorical {
    println!("{}: {:.2}% TV", col.name, 100. * col.shift.total_variation);
}
report.save_category_shift("origins.svg".as_ref())?;
```

Use `data::describe_csv(&schema, &train, &incoming, &[])` to pass
paths directly and skip correlations. `report.correlation_svg()?` and
`report.category_shift_svg()?` return strings for embedding the plots.
Try the heatmap in `cargo notebooks regression` and the calendar chart
in `cargo notebooks counts`.

Only have a saved model? For numeric ramps, [check for clipping](piecewise.md#check-for-clipping)
without the training CSV. `audit-ramps` uses the exact ranges the model
learned, even after fine-tuning on another file.

## What the scan checks

The command streams each file once. The comparison file defaults to
validation and needs only the named inputs. The reader hashes every byte,
including extra columns, but never uses comparison labels in the summary.
Only training rows define the reference vocabulary and numeric ranges.
Use `cargo tabrivet check examples/mpg/regression.yaml` for the separate
label, group and training checks.

**An unused column can still cause a CSV error.** Every field must be
valid UTF-8 and every row must match the header width. For instance, if
an old spreadsheet added a notes column in another encoding, export the
whole file as UTF-8 before retrying. The [decoder](architecture.md#read-a-csv-row)
reuses the same buffers as it moves through the file.

The scan keeps one accumulator per numeric column, the bounded training
vocabulary and one accumulator per requested pair. Asking for 4 columns
adds 6 pairs; 32 adds 496. Unseen values all start at zero training
share, so counting them together preserves TV without storing their names.
These are comparisons of individual columns. They can miss changes
in combinations of values, such as which readers prefer audio.

## Speed and peak RAM

### Compare the same CSV twice

How much time can we save by checking UTF-8 once per record? On **209,583
MSNBC visitors**, the same summary took **43.812 → 37.607 ms** from
launch to exit. Peak RAM was **4.312 → 4.344 MiB**. Every statistic and
both file fingerprints matched.

```sh
cargo tabrivet describe examples/msnbc/next.yaml
cargo xtask csv-speed --archive
```

The first command scans your copy. The second replays the recorded
comparisons offline. **Before** checked the whole record and checked
each field again when reading it. **Reuse** borrows the checked text.

<div class="tr-figures">
<img src="assets/benchmark-csv-time.svg" loading="lazy" alt="Median wall time in ms ↓. Motion 10.797 to 9.072, Bank 11.654 to 9.678, MSNBC 43.812 to 37.607.">
<img src="assets/benchmark-csv-peak.svg" loading="lazy" alt="Median peak RAM in MiB ↓. Motion 4.344 in both builds, Bank 4.320 to 4.344, MSNBC 4.312 to 4.344.">
</div>

**Scan** times `describe` after reading the recipe and before printing
JSON. **Wall** includes both steps, startup and exit. Each scan reads
training and validation, with no correlations or charts. Lower is better
for both times and for peak RAM.

{{#include ../design/csv-scans.md}}

What happens when we also run a classifier and sort its scores? Start
with **Bank × 127 · Overall** below. The 8,238 validation rows repeat
127 times so the sort just fits in memory. Switch to **Bank × 128** to
[add a temporary file](groups.md#when-does-a-report-need-disk). **Grouped**
adds separate reports, for example one per weekday on Bank.

<div class="tr-response" data-csv-costs hidden role="region" aria-label="Compare CSV wall time and peak RAM over six rounds">
<template><!--
{{#include ../design/csv-costs.json}}
--></template>
</div>

The 1,046,226-row overall report was faster in **six of six** rounds.
The median saving was **36.349 ms**. To get that number, subtract the two
times **in each round**, then take the median of those six changes.
Subtracting the displayed medians gives a different answer.

Try **Bank · Grouped** on the original file. In round 1, Reuse took
**0.490 ms longer**. In round 4 it saved **0.516 ms**. Alternating which
version ran first helps us see how much the results vary.

<details>
<summary>All 15 comparisons, including rows per second</summary>

{{#include ../design/csv-costs.md}}

Rows/s ↑ is the row count divided by median wall time. Δ is Reuse
minus Before, paired by round. The tiny Reviews input has six sentences,
so process startup matters. Repeated rows test speed, not accuracy.

</details>

We used one Apple M5 Pro CPU thread and fresh processes, excluding one
warm-up per version. [See the plan, inputs and raw measurements](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/tree/main/benchmarks#csv-reader-speed).
The studies below used different builds and sessions. Compare times
within each study.

### Category shifts on real visits

How much does TV add to a summary? We compared the two builds on the
same **209,583** [MSNBC visitors](clicks.md), using five categorical
and four numeric inputs. Each column below is a median of ten values
on one Apple M5 Pro CPU thread.

{{#include ../design/category-times.md}}

We alternated which build ran first. **Paired change** compares each
new run with its partner before taking the median. The scan times
overlapped: 34.54–37.18 ms before and 34.97–37.23 ms with TV. The whole
process includes startup and JSON output. Neither build drew a chart.
[Inspect the measurements](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/results/native-category-shift.json)
or run `cargo xtask verify` to recompute the shifts on eight datasets.

### Numeric summaries at scale

On **100 million generated training rows**, the summary took **18.05 s**
with **7.80 MiB** peak RAM. Adding six correlations took **19.47 s**
with **7.78 MiB**. These are medians from separate processes. The time
ranges overlap, and the small RAM difference is within run-to-run variation.

<div class="tr-figures">
<img src="assets/benchmark-scan-rate.svg" alt="Million rows per second, summary versus summary plus six correlations. First session: 5.42 vs 5.33 at 1M, 5.54 vs 5.14 at 100M. Later 1M repeat: 2.50 vs 2.34. Higher is better.">
<img src="assets/benchmark-scan-ram.svg" alt="Peak process RAM in MiB, summary versus summary plus six correlations. First session: 7.78 vs 7.77 at 1M, 7.80 vs 7.78 at 100M. Later 1M repeat: 7.62 vs 7.61. Lower is better.">
</div>

**Rows/s ↑** counts both files, including 8,192 comparison rows.
**Peak RSS ↓** measures the entire process through exit. Each setting
ran three times on one Apple M5 Pro CPU thread. The eight numeric inputs
come from the [training replay](scale.md#native-rust-replay). These runs
only read and summarize CSVs. Each correlation involving `h` used
**89,548,208** of the 100 million rows because the other values were missing.

The later 1M repeat took **0.403 s** for a summary versus **0.186 s**
initially, with the same executable, input hashes and results. We did
not control machine load or file caching. Measure your own labeled splits:

```sh
cargo xtask scan examples/mpg/regression.yaml --correlate horsepower,weight,year,mpg
```

See `description.json` for the statistics and `scan.json` for timings,
peak bytes and input fingerprints. [Reproduce the large scans](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#csv-analysis)
or [inspect all 18 trials](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/results/native-describe.json).
