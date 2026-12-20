# Dataset recipes

Twenty datasets ship with the source. Run these commands from the repository
root. [Install the CLI](install.md) to use `tabrivet` below, or replace
`tabrivet` with `cargo tabrivet`.

## Choose where to store downloads

To keep extra datasets on a second drive, [set `TABRIVET_DATA_ROOT`](config.md#use-an-external-drive)
to an existing folder there. Check the destination before downloading:

```sh
cargo xtask data-root
cargo xtask retail --all-items
cargo xtask candidates '@data/shopping/retail-full'
```

The 17 preparation commands use the same subfolders as `data/` in a
checkout. For example, `retail --all-items` writes `shopping/retail-full/`,
`news` writes `text/news/`, and `bike` writes `bike/`. Downloads and
temporary workbooks use the destination drive. An explicit destination,
such as `cargo xtask retail "scratch/my catalog" --all-items`, takes
precedence and puts `retail-full/` inside that folder.

Already have the original ZIP on that drive? Point the preparation
command at the copy. It checks the archive digest before extraction.

```sh
RETAIL_ARCHIVE='@data/archives/online+retail.zip' cargo xtask retail --all-items
```

With the setting unset, preparation defaults to `data/`. A configured
but unavailable folder stops preparation instead of filling the local
disk. To reuse existing splits, copy their subfolders to the new root
and verify them there. Bundled `examples/`, build files and `runs/`
have their own locations.

## Try every task

```sh
cargo playbook
```

Each run creates a new `runs/playbook.*/` folder. Open a task folder for
`scores.json`, `predictions.csv`, `metrics.jsonl`, and the best and latest model files.
`runtime.json` records recipe time and the whole process’s RAM peak so far.
To run one dataset, use its folder name: `cargo playbook --only retail`.
The default run covers 24 recipes, including one interval with two fits.
Two more rankers are optional. Try `cargo playbook --shopper-votes` for
[similar shoppers](shoppers.md) or `cargo playbook --peer-votes` for
[Microsoft Web](peer-votes.md).
For classifiers, open `classification.json` for the [confusion matrix](classification.md)
and `reliability.svg` to [compare confidence with accuracy](classification.md#plot-reliability).
Binary classifiers also write `review.svg` for six [review budgets](classification.md#how-many-rows-can-you-review).
For rankers, `ranking.json` compares [four shortlist lengths](ranking.md#compare-shortlist-lengths).
On validation, the MPG regression and the Cars, Retail and Microsoft Web rankers also
save `shuffles.json` with [paired changes by input group](embeddings.md#shuffle-related-inputs-together).
The command reports **validation** scores. Add `--test` only after you
have chosen the settings. See the [sources, licenses and split code](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/README.md).

For one dataset’s [split sizes, baseline, model scores, time and peak
RAM](atlas.md), try `cargo xtask atlas --archive --only motion`. Replace `motion`
with any folder below. Omit `--archive` for a fresh validation run. See
[how the 27 fits were measured](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#dataset-atlas).

| Config under `examples/` | Practice | Train / validation / test |
| --- | --- | --- |
| `iris/binary.toml` | [Check binary score order](classification.md#check-the-order-of-binary-scores) | 90 / 30 / 30 |
| `iris/multiclass.toml` | [Predict one of three species](quickstart.md) | 90 / 30 / 30 |
| `wine/classifier.yaml` | [Extract vectors from 13 measurements](embeddings.md) | 109 / 35 / 34 |
| `digits/classifier.yaml` | [Read handwritten digits with three neighbors](#read-handwritten-digits) | 3,054 / 769 / 1,797 |
| `motion/classifier.yaml` | [Recognize six activities on new people](#read-a-phone-sensor) | 5,962 / 1,390 / 2,947 windows |
| `spam/classifier.yaml` | [Review the highest-scoring mail](#review-one-message-in-ten) | 2,871 / 875 / 855 messages |
| `bank/classifier.yaml` | [Score later calls](#score-later-calls) | 24,712 / 8,238 / 8,238 contacts |
| `energy/forecast.yaml` | [Forecast electricity one hour ahead](#forecast-a-meter-reading) | 12,669 / 3,024 / 3,024 readings |
| `airfoil/regression.yaml` | [Predict sound levels at a new wind tunnel setting](airfoil.md) | 887 / 307 / 309 frequencies across 64 / 21 / 21 settings |
| `mpg/regression.yaml` | Predict city fuel economy | 280 / 58 / 60 |
| `mpg/quantile.yaml` | Estimate an upper percentile | 280 / 58 / 60 |
| `bikes/poisson.yaml` | [Estimate daily rental counts](#predict-a-count) | 547 / 92 / 92 days |
| `cars/classifier.yaml` | Classify categorical inputs | 1,152 / 288 / 288 |
| `cars/ranking.yaml` | [Order options within a search](ranking.md) | 32 / 8 / 8 queries |
| `restaurants/ranking.yaml` | [Rank rated venues for new diners](ranking.md#rank-restaurants-for-new-diners) | 72 / 28 / 28 diners |
| `restaurants/venue.yaml` | [Add the venue ID and compare session buffers](rank-inputs.md#try-two-restaurant-models) | 72 / 28 / 28 diners |
| `shelf/recommend.yaml` | [Personalize a reading list](ranking.md#recommend-books) | 12 / 3 / 3 visits |
| `retail/ranking.yaml` | [Rank products from earlier purchases](retail.md) | 1,884 / 2,920 / 3,351 shopper windows |
| `retail/shoppers.yaml` | [Ask 200 similar shoppers](shoppers.md) · `--shopper-votes` | Same shopper windows |
| `msnbc/next.yaml` | [Suggest three news sections from five clicks](clicks.md) | 172,530 / 37,053 / 37,276 visitors |
| `msweb/ranking.yaml` | [Recover a hidden site area](#recover-a-hidden-site-area) | 5,779 / 3,398 / 3,453 visitors |
| `msweb/votes.yaml` | [Split one vote per visitor](peer-votes.md) · `--peer-votes` | Same visitors |

For MSNBC, run `cargo playbook --only msnbc`. Compare `msnbc/next/shortlist.csv`
with `examples/msnbc/sections.csv` to decode the suggestions. In `baselines.json`,
compare `last_two.hits.switch` with `network_hits.switch` to see how often
the rule and network caught a change of section.
Run `cargo notebooks suffix` to [try histories up to five clicks long](suffix.md)
and combine their probabilities with those of the same network.
Run `cargo xtask sections --archive` to [give quieter sections more weight](sections.md)
and compare the results with XGBoost.
To inspect the [first, middle and last update](packing.md#watch-one-block),
run `cargo tabrivet check examples/msnbc/next.yaml --preview-batch 169`
and try batches 1 and 337.

For Online Retail the playbook expands a compact event log into grouped
CSVs and copies the recipe next to them. Use that copy with the CLI.
To prepare the rows without fitting, run `cargo playbook --only retail
--prepare retail-rows` with a new folder name. The same option works
with `--shopper-votes`, `--only msweb` or `--peer-votes`.
Compare `retail/ranking/ranking.json` to `retail/validation-top-k.json`
to see [when repeats reach more shoppers](retail.md#three-slots-or-ten).
The test table and `test-top-k.json` are generated only with `--test`.
Use `cargo notebooks candidates` to [rerank a subset](candidates.md)
on validation, or `cargo notebooks hybrid` to [combine two searches](hybrid.md)
and compare their recall over time. In `cargo notebooks repeats`, [reserve
slots for new products](repeats.md#let-ranknet-fill-the-shelf) after
reranking. `cargo xtask retail --all-items` prepares the optional
2,877-product catalog for retrieval benchmarks.

Four more recipes reserve a separate labeled split for calibration.
They also write `calibration.json` and `regions.csv`. With `--test` you
get a coverage report for each.

| Config under `examples/` | Practice | Train / validation / calibration / test |
| --- | --- | --- |
| `abalone/regression.yaml` | [Predict a range of ring counts](calibration.md) | 2,440 / 453 / 620 / 664 |
| `abalone/lower.yaml` + `abalone/upper.yaml` | [Vary interval width by row](calibration.md#vary-the-width-by-row) | 2,440 / 453 / 620 / 664 |
| `banknote/classifier.yaml` | [Find plausible classes](calibration.md#predict-a-set-of-classes) | 829 / 151 / 189 / 203 |
| `letters/classifier.yaml` | [Shortlist three letters out of 26](classification.md#shortlist-three-letters) | 12,136 / 1,891 / 2,963 / 3,010 |

The paired recipe saves the shared calibration and interval files under
`abalone/upper/`. Keep both model files to score new rows.
The letter classifier also writes `shortlist.csv`. Compare the fixed three
guesses with the variable number of labels in `regions.csv`.
To find the closest training examples instead, [compare two searches](letter-neighbors.md)
with `cargo notebooks similar`.

### Compare probabilities before and after scaling

```sh
cargo playbook --only letters --test
```

Open `letters/classifier/` in the new run. Compare `reliability.svg`
with `scaled-reliability.svg` and look for the 80–90% band.
`temperature.json` stores the [fitted adjustment](confidence.md).
`scaled-classification.json` and `scaled-predictions.csv` give its scores
and probabilities on the same test rows. The original files have no
`scaled-` prefix. The class sets in `regions.csv` use the original model.

Try `--only banknote --test` for a binary example or `cargo notebooks
confidence` for a guided comparison.

One final recipe, `maintenance/classifier.yaml`, uses 6,000 training,
1,500 validation, 1,250 decision and 1,250 test rows. It saves a
[cost-sensitive alert rule](decisions.md) in `threshold.json`. With
`--test`, compare `alerts.csv` to `predictions.csv` and check the cost
of mistakes in `decisions.json`.

## Predict airfoil noise

```sh
cargo playbook --only airfoil
cargo notebooks airfoil
```

The first command fits the logged inputs. Open `airfoil/regression/scores.json`
for error in dB on 307 validation readings. The second also fits the raw
inputs and draws both predictions against the measurements in `sweep.svg`.
[Move along the curve](airfoil.md#follow-a-sweep) and compare the peaks.
Run `cargo notebooks ramps` to [encode frequency](piecewise.md) with
one, five or nine inputs. Compare the errors in `rmse.svg`.
Run `cargo notebooks ensemble` to [average three fits](ensemble.md)
of the logged recipe and compare two measures of error.

## Forecast a meter reading

```sh
cargo tabrivet baseline examples/energy/forecast.yaml
cargo playbook --only energy
```

Every ten minutes, predict the single reading **one hour later**.
Only calendar information comes from the target time. Train on earlier
dates and leave five targets out between splits. Compare **RMSE ↓**
with the **94.08 Wh** training-mean baseline on the same 3,024 validation
readings. [Follow a reading](energy.md#follow-a-reading) to see why
the best rule for this home depends on the cost of a large miss.
To test earlier weeks without using these validation targets, [write a
time split](time-folds.md#write-one-week-and-fit-a-model) from the same YAML.

## Read a phone sensor

```sh
cargo tabrivet baseline examples/motion/classifier.yaml
cargo playbook --only motion
```

One 2.56-second window gives [four statistics per channel](features.md#summarize-a-signal-window)
on nine channels. The 17 training, four validation and nine test people
are all different. Compare **log loss ↓** with the training class
proportions (**1.7854** on validation). Open `motion/classifier/classification.json`
to see which activities the model confuses. [Choose a cell](motion.md#follow-a-window)
to see the six probabilities for each of its windows.

## Review one message in ten

```sh
cargo playbook --only spam
```

[Spambase](atlas-classes.md#spambase) gives word, punctuation and capital
letter statistics for each message. Open `spam/classifier/review.svg`.
At a 10% budget you can read **87 of 875** validation messages. Of
those, **86** are spam. That’s **98.85% precision ↑** but only **25.83%
recall ↑**: the file contains 333 spam messages. [Try 20%](spam.md#choose-a-review-budget). How much
more spam do you find for one extra false alarm?

## Score later calls

```sh
cargo tabrivet baseline examples/bank/classifier.yaml
cargo playbook --only bank
```

The [Bank Marketing](atlas-classes.md#bank-marketing) network and a rule
that always predicts “no” both get **88.93%** of later validation calls
right. Open `bank/classifier/classification.json`: both miss all
**912** subscriptions. Now check `review.svg`. The **823** highest
scores include **107** subscriptions, versus about **91** expected at
random. The queue measures who subscribed among these recorded calls;
it cannot tell us what would happen without a call. [Follow the calls](bank.md#follow-the-calls)
to see when the predicted and recorded counts diverge.

Run `cargo xtask review-grid --archive` for both validation searches,
or `cargo xtask review --archive` for the [paired tree comparison](evaluation.md#messages-and-later-calls).

## Read handwritten digits

```sh
cargo playbook --only digits
```

For an illustrated version, run `cargo notebooks digits` and
[change the weight of the three votes](digit-votes.md#follow-a-digit).

Each CSV row is an 8 × 8 grid. Read `p00` through `p07` for the top
edge and `p70` through `p77` for the bottom. A 0 means blank paper,
16 means solid ink. The last column is the digit, 0–9.

Open `digits/classifier/neighbors.json` in the printed folder. With
seed 42 the network read **758 of 769** validation digits correctly.
[Asking three neighbors](classification.md#search-only-when-confidence-is-low)
on just **48** uncertain rows fixed three errors, lost one correct
answer and switched one wrong guess for another. Searching every row
also gave **760 correct ↑** but a lower **log loss ↓** (0.04123 vs
0.04265). Compare probabilities even when accuracy matches.

This single-recipe run took **0.50 s** and peaked at **11.59 MiB** on
an Apple M5 Pro, including training and the reports. Check `runtime.json`
for your machine. The test rows come from **13 different writers** than
the 30 who supplied training and validation examples. Use `--test` after
fixing the model and voting rule.

## Recover a hidden site area

```sh
cargo playbook --only msweb
```

The first validation visitor went to **Support Desktop** and **Microsoft.com
Search**. Can you guess the missing area? Look up the first item in
`msweb/ranking/ranked.csv` in the printed folder. Area 3 is **Knowledge
Base**, the hidden visit. The source records sets, so the order is unknown.

The playbook learns [co-visit rates](features.md#is-a-pair-more-common-than-chance)
from 19,522 separate reference visitors. It uses 31 sampled alternatives
per training query and ranks **all** unseen areas on validation. The
eight inputs combine behavior with TF-IDF on titles and paths. Use the
**generated** `msweb/ranking.yaml` with the CLI; the bundled CSVs contain
compact visit sets.

Open `msweb/ranking/comparison.json` or run `cargo notebooks msweb` to
[compare all six methods](msweb.md#compare-six-methods). On 3,398 validation
visitors the network found the hidden area in ten slots **77.05%** of the time, versus
**74.81%** for the sum of conditional visit rates. **Hit rate ↑** counts
matches anywhere in the list. **NDCG@10 ↑** rewards earlier hits.
The [source and split notes](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/README.md#recover-a-hidden-site-area)
show how to reproduce the four-way input comparison.

Run `cargo playbook --peer-votes` to use [a vote shared among the other
areas](peer-votes.md#split-a-vote) instead of mean confidence. Compare
the new `msweb/votes/comparison.json` with the original. Validation
NDCG@10 ↑ rose from **0.54914 to 0.56576** for seed 42.

## Predict a number

The Auto MPG split uses model years 1970–78 for training, 1979–80 for
validation and 1981–82 for testing. Some cars lack a horsepower value.
`origin` is a code, so we treat it as a category. [Compare the inputs
and plot training correlations](analysis.md) before fitting.

```sh
tabrivet check examples/mpg/regression.yaml
tabrivet train examples/mpg/regression.yaml --run runs/economy
tabrivet evaluate runs/economy/best.safetensors examples/mpg/validation.csv
tabrivet importance runs/economy/best.safetensors examples/mpg/validation.csv
```

**MAE ↓** is the average size of a miss in miles per gallon. **RMSE ↓**
gives large misses more weight. Lower is better for both. On the 58
validation cars, the training-mean baseline had 11.86 mpg RMSE and
the model had 4.17. Run `cargo notebooks regression` to compare them.
Try [shuffling weight and horsepower](embeddings.md#shuffle-related-inputs-together)
separately and together. Which change hurts the most?
If some labels look unusually large, [compare Huber loss with squared
error](tuning.md#compare-regression-losses) on the same cars.
Run `cargo notebooks robust` to [try a misplaced decimal point](robust.md)
on Abalone. In the Rust notebook, set `dataset = "mpg"` for the cars.

## Predict a count

How many bikes will people rent in one day given its calendar and weather?
Use `task: poisson` for a nonnegative integer label. A prediction is the
**expected count**, so keep its decimal places when evaluating or adding
several days together.

```yaml
{{#include ../examples/bikes/poisson.yaml}}
```

```sh
tabrivet check examples/bikes/poisson.yaml
tabrivet train examples/bikes/poisson.yaml --run runs/days
tabrivet evaluate runs/days/best.safetensors examples/bikes/validation.csv
tabrivet predict runs/days/best.safetensors examples/bikes/test.csv -o runs/days/counts.csv
```

`cnt` is the total daily rentals. Two columns in the original data,
`casual` and `registered`, add up to that total. We removed them and
kept dates out of the features. This example uses observed weather.
A future forecast would need weather available at forecast time.

Run `cargo notebooks counts` to [plot the change in calendar
inputs](analysis.md#plot-category-shift) before fitting. The mix of
months changes much more than the mix of weekdays.

Choose the lowest validation `mean_deviance`. A perfect prediction
has zero deviance. RMSE ↓ and MAE ↓ are in rentals per day. With seed 42
on the Rust CPU build, epoch 4 had the lowest validation deviance
(105.49). The next 92 days, October–December 2012, had test deviance
306.69 and MAE 707.29. These are daily totals; the
[hourly benchmark](evaluation.md) uses a separate table.

## Estimate a percentile

```sh
tabrivet train examples/mpg/quantile.yaml --run runs/upper
tabrivet evaluate runs/upper/best.safetensors examples/mpg/validation.csv
```

`quantile: 0.9` fits a conditional 90th percentile. A prediction of 30 mpg
should put about 90% of comparable observations at or below 30. Check
`coverage`, the fraction actually at or below the prediction. At 0.9, the
pinball loss charges 0.9 per unit of underprediction and 0.1 per unit of
overprediction. Lower loss selects the model.

On one native CPU run the test coverage was **51/60 (85%)**. Later cars
can differ from the training years. A target percentile is not a coverage
guarantee. For an interval, [fit and calibrate a pair of quantiles](calibration.md#vary-the-width-by-row).

## Classify text categories

```sh
tabrivet train examples/cars/classifier.yaml --run runs/grades
tabrivet predict runs/grades/best.safetensors examples/cars/validation.csv \
  --output runs/grades/probabilities.csv
```

All six inputs are categorical. Class IDs 0, 1, 2 and 3 stand for
unacceptable, acceptable, good and very good. Car Evaluation labels come
from a decision rule. [Compare one network with three shared members](tuning.md#compare-one-network-with-three-shared-members)
on the same 288 validation cars. Use `ranking.yaml` when order is what matters.

## Classify short messages by their words

Try `cargo notebooks headlines` on 16 invented titles. [Edit one word](headlines.md#rewrite-the-headline)
and follow the probabilities. Each known word gets its own on/off column,
unlike the six fixed categories in Car Evaluation. Both logistic regression
and a small neural net [train directly on the sparse rows](features.md#train-directly-on-sparse-rows).

## Go larger

Use `cargo xtask topics --archive` for the [News Aggregator study](news.md).
Compare four topics on 67,257 June headlines and 80,508 later headlines.
The optional `cargo xtask topics` command downloads the source ZIP and
fits both Rust models through validation.

Use `cargo xtask bike` to download and verify the [hourly Bike Sharing data](evaluation.md#reproduction-record).
For a controlled load test, [generate a million rows and verify a restart](scale.md).
