# Train your first classifier

[Read this guide in another language](languages.md)

This example uses [UCI Iris](https://archive.ics.uci.edu/dataset/53/iris).
The CSV files ship with the source. Work in the repository root.
Use the [installed CLI](install.md) or replace `tabrivet` with `cargo tabrivet`.

## 1. Check the split

```sh
tabrivet check examples/iris/multiclass.toml
tabrivet baseline examples/iris/multiclass.toml
```

Expect 90 training rows, 30 validation rows and four numeric features.
The command scans the files and prints the training statistics, column
order and SHA-256 fingerprints. `baseline` gives each species a one-third
chance because each has 30 training flowers. That gives a **validation
log loss of 1.099 ↓**. Try to beat it on the same 30 validation flowers.

## 2. Pause after seven updates

```sh
tabrivet train examples/iris/multiclass.toml --run runs/flowers --max-steps 7
```

You should see `"status": "paused"`, seven updates, one completed epoch
and 16 rows consumed in epoch two. A new run always needs a fresh directory.
This protects previous experiments.

## 3. Resume and score

```sh
tabrivet resume runs/flowers
tabrivet evaluate runs/flowers/best.safetensors examples/iris/test.csv --detailed
```

The trainer checks column definitions, settings and input hashes before
continuing. Validation selects the best epoch. The test CSV is first used
in the evaluation command. We observed 28 correct classifications out of 30
on one CPU setup. That is **93.3% accuracy ↑**. Higher accuracy means
more correct labels. Lower **log loss ↓** means better probabilities.
See [how to read the scores](metrics.md#class-labels-and-probabilities).
In `confusion_matrix` each row is a true species, each column a prediction.
[Find the two mistakes](classification.md) and read precision and recall.

## 4. Save predictions

```sh
tabrivet predict runs/flowers/best.safetensors examples/iris/test.csv \
  --output runs/flowers/predictions.csv
tabrivet predict runs/flowers/best.safetensors examples/iris/test.csv \
  --top-k 2 -o runs/flowers/top2.csv
```

Output rows stay in input order. Columns are `prediction`, `probability_0`,
`probability_1` and `probability_2`. The classes are setosa, versicolor and
virginica respectively. Input labels are optional when predicting.

Open `top2.csv` for the two most likely species per flower. Their probabilities
still refer to all three species. In `top_k_accuracy`, look at `k = 2` to
see how often either guess was right. [Try three guesses for 26 letters](classification.md#shortlist-three-letters).

[Try three guesses for a handwritten digit](ensemble-review.md#shortlist-three-digits).
For validation image 414, increase the list from two to three. Which
digit appears? Did the first two probabilities change?

[Suggest three news sections](class-session.md#follow-one-reader).
For validation visitor 13, compare **Seed 42**, **Seed 7** and **Seed 123**
with **Mean**. Which section appears only after averaging the three
scores for each section? Did the reader choose it?

[Time the same three suggestions](class-speed.md#time-the-same-list).
With **MSNBC · Mean**, choose **Dense · 512** and divide **Rows/s** by **Calls/s**.
Why does the result fall short of 512?

[Share a list across readers](row-groups.md#compare-the-batches).
With **MSNBC** and **CSR**, compare **Retained bytes** for **Whole file** and **32**.
Why can **Grouped** use more memory than **All rows** at 32?

## Compare three predictions from one fit

```sh
{{#include ../design/start.txt:shared}}
```

In `runs/petals`, compare `probability_2` for the first validation flower.
`first.csv` shows member 0’s estimate for virginica. `mean.csv` averages
all three. [Check the calculation](ensemble.md#train-three-members-together).

Open `widths.svg`. [Find the two mistakes](groups.md#two-missed-flowers)
at petal widths of 1.5 and 1.6 cm. How many flowers were in each group?

Run `cargo notebooks petals`. In [lesson 38](shared-ensemble.md#try-two-flowers),
change `row` from `1` to `13`. All three members guessed the wrong species.
Can averaging their probabilities fix the mistake?
[Compare model sizes](shared-ensemble.md#compare-file-size-and-ram) for Digits:
398,880 → 142,680 bytes. Did test log loss ↓ rise or fall?

[Compare one network with three shared members](tuning.md#compare-one-network-with-three-shared-members)
on Car Evaluation. Select **42 + 7**, then **All three**. Which model
has the lower mean validation log loss ↓ each time? Check how much
seed **123** changed the result.

## Adjust classifier probabilities

Use a new folder, `runs/probabilities`, for a 26-letter classifier. Fit
one [temperature](classification.md#adjust-the-probabilities) on
`calibration.csv` to adjust confidence while keeping the class order.
Compare **log loss ↓** on `test.csv` before and after. Lower is better.

```sh
{{#include ../design/start.txt:probabilities}}
```

Open **`before.svg`** and **`after.svg`** in `runs/probabilities/`.
In each [confidence band](classification.md#plot-reliability), compare
the circle (mean confidence) with the diamond (accuracy). With seed 42,
test log loss fell from **0.1328 to 0.1288** and accuracy stayed at
**95.85%**. [Try the dial on one mistake](confidence.md#try-a-temperature).

[Compare two handwritten digits](shared-temperature.md#try-the-same-guess-twice).
With seed **42**, choose **Fitted**. The model guesses **9** for both
rows 6 and 10. Which row actually shows a **5**? Why does its log loss
rise when the model becomes more confident?
Run `cargo notebooks prism` and open `digit.svg`. On [row 679](shared-temperature.md#can-the-first-two-guesses-both-gain-probability)
both 4 and 5 gain probability. Which digit gives up the most?

[Compare two batch sizes](shared-scratch.md#try-two-batch-sizes). Keep
**Spambase** and choose **Heap requests**. Switch from **Dense · 1** to
**Dense · 32**. Why does **Reuse** need only 439 requests for 425 messages?

[Time the same messages](shared-speed.md#compare-one-call-with-a-batch).
Keep **Scaled · full** and **Dense · 32**. Compare **Rows/s** and **Calls/s**.
Why are there fewer than 32 rows per call on average? How many messages
are in the last call?

[Try a fixed width](residual-speed.md#compare-the-two-builds).
For **Spambase**, choose **Scaled · top 1** and **Rows · 32**.
Compare **Warm call** and **p99**.
Did **Fixed** win all six rounds on both clocks?

[Follow one shopper key](shared-categories.md#compare-the-input-buffers).
Keep **Mean** and **Direct · 1**. Switch from **256** to **128** buckets.
Why does **Dense scratch** now need just one heap request per call?

## Recommend two books per reader

The YAML recipe learns readers’ preferences from earlier visits and scores
new candidates. Open `runs/books/books.csv` for six recommendations and
`vectors.csv` for a learned representation of each candidate.

```sh
{{#include ../design/start.txt:books}}
```

See [ranking and recommendations](ranking.md) for the query format and metrics.

```sh
{{#include ../design/start.txt:bookmarks}}
```

In [lesson 34](rank-map.md#move-the-second-bookmark), both lists start
with a book the reader likes. Move the second match from fifth to second:
**MAP@5 ↑** rises from **0.70 to 1.00**, while MRR@5 stays at 1.
In step 2, set `second = 3`. What happens to MAP@3?

## Inspect a ranking update

```sh
{{#include ../design/start.txt:preferences}}
```

The first command previews the first diner without fitting. Of 28 possible
pairs, **11 tie**. Row 71 beats row 74 in the first of the other 17.
[Step through those pairs](rank-pairs.md#follow-one-update), then change
`update` to 72 in lesson 05 to see the last block.

Run `cargo xtask rank-weighting --archive` and [try both methods on the same pairs](rank-weighting.md#try-the-same-pairs).
Giving swaps near the top more weight doesn’t always improve the ranking.
On Online Retail, validation favored Swap, but mean test NDCG@10 ↑ across
three seeds slipped from 0.45724 (Uniform) to 0.45666 (Swap). Higher is better.

## When should the ranker stop?

```sh
{{#include ../design/start.txt:stopping}}
```

In `runs/diner-stopping/report.json`, find seed 123 in both trials.
`best_epoch` is the epoch we kept. `completed_epochs` includes the wait
for a better model. With `min_delta: 0.01`, training stopped after 6
epochs instead of 16. Validation **NDCG@10 ↑** fell from 0.8821 to
0.8573. Higher is better. [What happened with new diners?](stopping.md#did-shorter-training-help)

The second command [replays the bundled log](stopping.md#replay-a-saved-run)
without training. With `patience: 0`, the run would need epoch 17.
The log ends at 16, so look for `insufficient_history`.

## How many fits will a search take?

```sh
{{#include ../design/start.txt:search}}
```

The preview trains nothing. Search seed `2026` picks trials **1, 3, 6 and 8**
out of twelve. Each gets the same three model seeds, so `fits` is **12**
instead of 36. [Which settings did the smaller search miss?](tuning.md#what-did-four-trials-miss)

Try [finishing in two sessions](tuning.md#finish-a-search-in-stages):

```sh
{{#include ../design/start.txt:recovery}}
```

The first command pauses after six fits. Check `next_trial: 6` and
`next_seed: 42`. The second verifies those six models, trains the other
six and picks trial **6**. Look for `recovery: "reused"` under trials 1 and 3.

[Compare the time and RAM](tuning.md#how-much-work-does-recovery-save).
Resuming saved a median **2.93 s** over starting again. Why did those six
saved fits account for only 30 of 88 epochs?

Now [grow the search to six settings](tuning.md#grow-a-completed-search).
The new folder gets copies of the 12 models. Only settings 4 and 10
need training. Which one beats the earlier winner?

```sh
{{#include ../design/start.txt:extend}}
```

[Compare the two winners](tuning.md#is-it-faster-to-extend-the-search).
Extension took **1.72 s** versus **4.19 s** to retrain. Trial 10 wins on
average. Which winner ranks restaurants better at seed 42?

Now [average each restaurant’s scores](ensemble.md#rank-the-mean-score)
from the three models in trial 10, then put the restaurants in order.

```sh
{{#include ../design/start.txt:rankmean}}
```

Validation **NDCG@10 ↑** for the combined lists is **0.8687**. The
mean of the three separate metrics is **0.8658**. Higher is better.
Which venue comes first for `U1004` in `runs/diner-six/top3.csv`?

Now [reuse one Rust session](ensemble.md#serve-one-diner-at-a-time) for all
28 diners. Compare the 84 recommendations with the CSV. Which two venues
tie for `U1004`?

```sh
{{#include ../design/start.txt:rankserve}}
```

[Compare the same three models at `k=10`](ensemble-session.md#compare-one-request).
Select **Restaurants · Rows**. Warm time fell from 6.63 to 5.76 µs per
query. Switch to **Peak RAM**. Which method used less memory in all
six rounds? Lower is better for both measures.

## Recommend three restaurants per diner

Train the model, then [rank one diner’s list at a time](ranking.md#serve-one-list-at-a-time).

```sh
cargo tabrivet train examples/restaurants/ranking.yaml --run runs/dining
cargo run --no-default-features --example rank_session -- runs/dining/best.safetensors
```

Check the first result for `U1004`. Venue `135106` comes first even though
it was eighth in the input (`index = 7`). Earlier rows win ties.

Now [add the venue ID](rank-inputs.md#try-two-restaurant-models) with
`venue.yaml`. Compare the first and last lines: 38 channels become
169, but both sessions keep 224 bytes on a 64-bit Mac.

## Try a prediction interval

The [Abalone walkthrough](calibration.md) adds one step after training:
use a separate labeled CSV to choose an interval width. Then check how
often the interval contains the true number of rings on the test split.
For a range that [changes with each shell](calibration.md#vary-the-width-by-row),
train two quantile models.

## Experiment in a notebook

Run `cargo notebooks classification` to inspect the validation confusion
matrix, change a flower’s measurements and compare two guesses. The
[Rust notebooks](notebooks.md) also cover regression, counts, intervals,
ranking, retrieval, [tuning across seeds](tuning.md) and [rare events](decisions.md).

## Try regression

### How long does the bell ring?

One fictional bell rings for 6, 6, 2 and 10 seconds. The only input is
always the same. What single duration would you predict?

```sh
{{#include ../design/start.txt:bells}}
```

Compare both `seconds.csv` files. We measured **6 s** without weights.
With `training.weight_column: share`, all four rows fit in one batch.
The first two have zero weight and the 10 s ring counts three times as
much as the 2 s ring. The optimum is **(2 + 3 × 10) / 4 = 8 s**.

Why did **RMSE ↓** rise from 3 to about 3.61 s? Validation counts
3 and 9 s equally. [Change the weights](row-weights.md#change-one-weight)
to see how the error changes. In `skip.yaml`, the first two rows form a
batch of their own. Expect one skipped batch and one update.

In [lesson 35](weighted-evaluation.md#count-the-listeners), keep both
predictions fixed. At 8 s the **RMSE ↓** is 3.606 s per recording.
One person heard the 3 s recording and three heard the 9 s one.
Give each listener a vote and the RMSE falls to 2.646 s.
Try `--prediction short`. Why does predicting 6 s give 3 s either way?

```sh
{{#include ../design/start.txt:listeners}}
```

In [lesson 36](cross-validation.md#nine-trips-two-stops), a bus sign
always says 4 minutes. It misses by 1 minute eight times at Market and
by 7 minutes once at Hill. **RMSE ↓** is 2.517 minutes across all trips,
4 minutes if you average the two stop scores, or 5 minutes if you
weight the stops equally before taking the square root.
`--equal-groups stop` counts trips at each stop for you. Try changing
the Hill error to 1 minute in the interactive example.

```sh
{{#include ../design/start.txt:stops}}
```

Try `cargo xtask sections --archive --by-section` to [compare two news sections](sections.md#follow-one-section).
In training, **29,826** visitors were on `frontpage` at the fifth click
and **401** on `bbs`. Give both sections equal total weight. Does that
lower **log loss ↓** on the sixth click for both groups?

### Compare cars and bike rentals

Try two bundled datasets. Compare training and validation inputs
before fitting either model.

```sh
{{#include ../design/start.txt:analyze}}
```

Open `runs/cars.svg`. Weight and fuel economy move in opposite directions
**(r = −0.89)**. The cells involving horsepower show **278** cars because
two of the 280 training cars lack that measurement.

Open `runs/calendar.svg` for the [daily bike rentals](analysis.md#plot-category-shift).
July–September account for 92 of 547 training days and all 92 validation
days. That explains the **83.18%** change in month shares. This figure
measures a change in the inputs, not prediction error.

Which measurements does the fuel economy model use? Compare weight and
horsepower separately, then [shuffle them together](embeddings.md#shuffle-related-inputs-together).

```sh
{{#include ../design/start.txt:shuffle}}
```

**RMSE ↓** measures error in miles per gallon. Lower is better. Giving
each of the 58 validation cars a weight and horsepower from the same
donor car raised RMSE by **5.30 mpg** on average over ten shuffles.
That tells us how much the model relies on those inputs. It cannot
predict the effect of modifying a real car.

On [Microsoft Web validation](msweb.md#when-a-shuffle-helps), shuffling
text scores raised NDCG@10 ↑ by 0.00045 on average. Ranking loss went
down, so `loss_increase` is negative.

Try `cargo playbook --peer-votes`. Each reference visitor
[splits a vote among the other areas they saw](peer-votes.md).
Replacing mean confidence with this input raised Microsoft Web
validation NDCG@10 ↑ from **0.54914 to 0.56576** for seed 42.

Try the rule alone with `cargo xtask peer-links --archive`.
[Ten links per area](peer-votes.md#how-many-links-do-you-need) used 15% of
the full graph’s storage and found 2,622 hidden visits instead of 2,625.

Run `cargo xtask sparse-inputs --archive` to [pack a visitor’s five
requests into nine values](sparse-inputs.md#follow-one-visitor). With
8,192 rows per batch on one CPU thread, switching from dense inputs to
compressed sparse rows (CSR) cut median process peak RAM ↓ from **10.33
to 7.24 MiB**. Predictions for all 37,053 MSNBC validation visitors matched.

Try `cargo xtask embedding-reuse --archive`. With the same CSR settings,
[reusing the original vectors](embedding-reuse.md#keep-the-original-vector)
cut median embedding plus prediction time ↓ from **21.91 to 14.40 ms**.
All predictions matched.

Run `cargo notebooks shuffle`. The file begins in January. Can the
first 32 days drawn include July? [Mix 1, 4 or 18 batches](packing.md#which-days-can-meet).
Only 18 reaches July. It also gives the lowest mean validation deviance ↓.

In the [MSNBC experiment](suffix.md#follow-five-clicks), choose visitor 91 and depth 5.
The path ends in `misc`. Its only training match led to another `misc`.
Change strength from 1 to 100. The first choice switches from `misc`
(83.92%) to `local` (58.74%), the actual next click in validation.
[Counts from shorter paths](clicks.md#fit-and-reuse-history-counts) can
outweigh one example. That helps here, but not always.

Run `cargo notebooks similar` and [follow a letter in lesson 19](letter-neighbors.md#follow-a-letter).
Validation row 9 is a D. Its closest training letter is an H using
standardized inputs and a D using learned vectors. Try row 12: this
time the inputs find the right letter.

Run `cargo notebooks digits` and [follow a digit in lesson 20](digit-votes.md#follow-a-digit).
On validation row 205, three training examples help correct an 8 to a 1.
On row 337, they turn a correct 2 into a wrong 1. Compare 48 searches
with 769. Does log loss ↓ (lower is better) change even though both
rules get 760 right?

Run `cargo xtask compact-index --archive` and [watch two letters swap](compact-index.md#when-two-letters-swap).
With `--index-precision int8`, rounding changes the third vote on Letters
validation row 1169. A correct E becomes a wrong S.

Run `cargo notebooks links` and [change the link limit in lesson 15](graph-sweep.md).
With 128 products and one vote per buyer, 50 links gave the best validation
recall@50 ↑ (70.84%), but five gave the best raw NDCG@10 ↑ (0.3180).
Higher is better for both.

Run `cargo notebooks trolley`. On 128 bundled products, filtering the
top five leaves shopper 0 with no suggestions. Searching just the 102
eligible products returns five. Which product moves from fifth to fourth
with Int8? [Try lesson 39](dense-filter.md#try-the-search-in-rust).
In step 7, sparse rows give the same scores. [Do they always save space?](csr-cosine.md#when-does-csr-save-space)

Run `cargo xtask repeats --archive` and [count first-time purchases](repeats.md).
On 2,877 products, a repeat bonus of 1 gave 28 first-time hits in the
first ten suggestions. Reserving every third slot for something the
shopper hadn’t bought raised that count to 297.
On 128 products, run `cargo notebooks repeats` and [try the same rule
with RankNet](repeats.md#let-ranknet-fill-the-shelf). First-time hits
in the first ten rose from 366 to 463.

[Follow shopper 0](retail.md#follow-one-shopper-across-windows) with `cargo run --example history`.
On 1 August, 10 of 21 products were bought in the previous 30 days.
How many qualify if you add `-- --within-days 8`?

[Request three history rows](retail.md#look-up-one-shopper) for 1 October.
Why does `1,3976,,` appear between two copies of shopper 0’s purchases?

```sh
{{#include ../design/start.txt:counts}}
```

Add `--products 128` to [read just the events](retail.md#work-from-events-alone).
Do you get the same CSV without the product names?
Now add `--max-events 79149`. [Which record exceeds the limit](purchase-csv.md#try-eight-receipts)?

In the [eight-receipt example](purchase-csv.md#export-every-earlier-buyer),
try `--all-shoppers`. Why does shopper 8 change rows between days 2 and 5?

[Build one list per request](live-profiles.md#move-the-date). Change
`--before 304` to `--before 365`. Why does shopper 3976 now get
product 116 first? Try day 372. How does `no_candidates` differ from
`no_profile`?

```sh
{{#include ../design/start.txt:live}}
```

[Follow the words in shopper 9’s profile](inverted-cosine.md#follow-one-word).
Only 36 eligible products share a word. Why does the doormat (ID 0)
take place 37 with a score of zero? Try `--explain 22` instead.

```sh
{{#include ../design/start.txt:postings}}
```

[Keep only positive scores](live-profiles.md#stop-at-the-last-positive-score).
Why does shopper 598 get `no_positive` instead of `no_profile`?

[Change the tile width](inverted-cosine.md#reuse-32-product-sums) from
32 to 1. Why does the doormat stay at rank 37 even though the search
looks up 3,120 lists instead of 104?

Run `cargo notebooks buckets` and [follow two products](hash-buckets.md#follow-two-products)
in lesson 31. With 256 buckets, both of shopper 203’s keys land in
bucket 159. Switch to **Hash 1,024**. Which product gets the higher
probability of a repeat purchase? Do the trees agree?

Run `cargo xtask decay --archive`. [Give recent purchases more weight](decay.md#compare-the-same-buyers).
In October–November, 38 buyers gained a first-time hit in the top ten
on 2,877 products. Select **Over 30 days ago**: 36 of them were in this
group. Why did NDCG@10 ↑ fall even as first-time hits rose?

Try the [eight products in stock](features.md#recommend-only-available-products).
Shopper 0 gets a lunch bag first. Remove `4` from `--within` and run
the example again. Which product enters the first three?

[Compare cosine with BM25](buyer-bm25.md#who-gets-a-match). Keep **2,877 products**,
**All** and **First-time**. Select **Top 20**. Each method predicts a
first-time purchase for 617 buyers. How many buyers do both methods reach?

Run `cargo notebooks snap`. For [shopper 2738](buyer-bm25.md#follow-shopper-2738),
switch from **Top 4** to **Top 5**. Which method finds the cards?

Try [three shoppers and a missing plate](sparse-reports.md#try-three-shoppers).
Why does recall ↑ double from **16.7% to 33.3%** when the third
suggestion has a score of **−1**?

```sh
{{#include ../design/start.txt:sparse_reports}}
```

[Time a whole report](sparse-reports.md#how-long-does-a-report-take).
Keep **2,877** products and **Full**. Switch from **Discovery** to
**Ranking**. Which shoppers account for the 300,039 scores CSR can skip?

Run `cargo xtask hybrid-age --archive` and [change just the text search](hybrid-age.md#change-one-search).
On 2,877 products, select **Text** and **Recall@50** ↑. Giving recent
purchases more weight only in the text search raised recall from 30.35%
to 31.23%. Does it still rise when you switch to 128 products?

Run `cargo notebooks diversity` and [follow the red clock in lesson 18](diversity.md#move-the-red-clock).
With a text penalty of 8, it moves from slot 2 to slot 5 for one shopper.
Across all validation shelves, average text overlap ↓ falls from 0.1195
to 0.1012. Items on the same shelf are less alike, but ranking accuracy
dips: validation NDCG@10 ↑ slips from 0.5131 to 0.5071.

Run `cargo notebooks robust` for [lesson 17](robust.md). In a copy of
the Abalone data, multiply every twentieth training ring count by ten.
On the same 453 validation shells, mean **RMSE ↓** across three seeds was
4.32 rings with squared error and 2.09 with Huber δ 0.25. Lower is better.
Squared error won on the original training data.

With the same altered labels and Huber δ 0.25, [robust scaling](scaling.md)
lowered mean validation RMSE from 2.086 to 2.017 rings. Check with
`cargo xtask robust --scaling --archive`.

Now set `huber_cutoff: 1.0` under `training` to [hold the Huber transition
at one ring](scaling.md#hold-the-cutoff-at-one-ring) instead of fixing δ.
On the same altered shells, mean validation RMSE (lower is better) fell
from 2.058 rings with standard scaling to 2.017 with robust scaling.
All three seeds favored robust scaling.

For a larger example, predict how many bikes people rent in an hour.
To [use an external drive](config.md#use-an-external-drive), set
`TABRIVET_DATA_ROOT` to an existing directory there. Check it with
`cargo xtask data-root` and replace `data/bike/` with `@data/bike/`
in the two input paths below.

```sh
cargo xtask bike
tabrivet train data/bike/seed-7.toml --run runs/rentals
tabrivet evaluate runs/rentals/best.safetensors data/bike/validation.csv
```

The first command downloads the original UCI Bike Sharing archive, verifies
it and prepares a time-based split. The [recipe](evaluation.md) explains why
two columns give away the answer. Later calls to `cargo xtask bike` verify the
prepared files locally. Copy a seed config to another name in the same
directory before editing it for additional experiments.

Look at **RMSE ↓** and **MAE ↓** in rentals per hour. Lower is better.
MAE is the average absolute miss; RMSE gives large errors more weight.

[Compare TabRivet, XGBoost and scikit-learn](bench-atlas.md) on the
calendar-only Bike test. Choose **Bike Sharing**, then **Warm p95**.
How does a 64-row request compare with 64 individual predictions?

On [IEEE-CIS](bench-atlas.md#how-many-frauds-can-reviewers-catch), switch
between **Frauds found** and **ROC-AUC**. Does transaction history help
if you can review only 1% of transactions?

On [Olist](bench-atlas.md#which-orders-will-arrive-late), which model
has the highest **Average precision**? Does it also find the most late
orders in 96 reviews?
How many more late deliveries became visible after
[four weeks](bench-atlas.md#what-if-we-wait-four-weeks)?
[Which labels changed the winner](bench-atlas.md#which-labels-changed-the-winner) on Route?
With [numeric ramps](bench-atlas.md#do-ramps-help-on-olist), which model finds 16 late orders?

On [Concrete](bench-atlas.md#what-if-you-train-again), select **Seed 123**.
Which XGBoost version has lower RMSE? How does it compare with **Ramps 32**?
For [unseen mixtures](bench-atlas.md#do-ramps-still-help-with-extra-features),
does the model with the lowest validation error also win on the test?

## Follow a prediction and read a benchmark

```sh
{{#include ../design/start.txt:signals}}
```

1. [Forecast a reading in lesson 23](energy.md#follow-a-reading). Compare
   validation `t=1011` (870 Wh) with `t=1017` (110 Wh). The second
   forecast starts at `t-6`, just as the first reading arrives. Lower
   RMSE ↓ is better.
2. [Inspect two windows in lesson 24](motion.md#follow-a-window). Change
   `row = 173` to `row = 0`. The same person is standing in both. Which
   one does the model call sitting? Higher accuracy ↑ is better.
3. [Find Online Retail in the atlas](atlas-ranking.md#online-retail).
   The 428,928 test candidates form 3,351 shopping lists. Only the 1,521
   lists with a purchase count toward NDCG@10 ↑. Higher is better.

**Who appears on both sides?** Check the `group-folds` preview.
Fold 0 holds out 1,078 windows from three people. All 4,884 training
windows come from the other 14. [Compare this with shuffling rows](folds.md).

In [`audit-labels`](time-folds.md#which-labels-are-missing), change
`--test-start 20` to `21`. Which delivery raises the visible late rate
in validation from 0% to 50%?

**Which readings have arrived?** In `time-folds`, the first forecast
for 16:30 uses readings through 15:30. [Cut both gaps to four rows](time-folds.md#move-the-clock).
The last reading used to select the model now arrives at 15:40, ten minutes too late.

Restore both gaps to five rows and run `backtest`. In
[the five-week report](time-folds.md#fit-and-score-all-five-weeks), compare
`pooled` with `equal_fold`. Why does RMSE ↓ change from 90.03 to
89.60 Wh while MAE ↓ stays at 48.58 Wh?

Run [`score-folds`](time-folds.md#rescore-the-saved-forecasts) on the
original CSV. Why does `first_source_row` say 7,630? The first 7,629
readings are history. Check that `rows` counts only the 5,040 forecasts.

[Find export record 2,017](score-folds.md#match-a-prediction-to-a-reading).
Switch from **Expanding** to **Rolling**. Why does the forecast change
while the reading stays at 640 Wh?

## How much can you review?

```sh
{{#include ../design/start.txt:review}}
```

Both lessons score validation data with seed 42. In
[lesson 25](spam.md#choose-a-review-budget), review 10% of Spambase’s
875 messages. Of the 87 selected, 86 are spam (precision ↑), but that’s
only 25.83% of all 333 spam messages (recall ↑). Set `review_percent = 20`.
Now you catch 173 of 333.

In [lesson 26](bank.md#follow-the-calls), the Bank model gets 88.93%
accuracy ↑ without predicting `yes` once. Yet the 8,238 later calls
include 912 subscriptions. Change `parts = 3` to `parts = 2` and compare
the expected and observed subscriptions in each half.

Then [compare one queue with five](groups.md#one-queue-or-five).
At 10%, separate weekday lists find 109 subscribers versus 107 on one
list. Which approach finds more at 50%?

In the [CSV timing comparison](analysis.md#compare-the-same-csv-twice),
choose **Bank · Grouped**. Does **Reuse** finish sooner in both rounds
1 and 4? Run `cargo xtask csv-speed --archive` for all six pairs.

Now average three independent fits on Spambase.

```sh
{{#include ../design/start.txt:inbox}}
```

Open `runs/inbox/budgets.svg`. At 10%, [one queue finds 86 spam
messages in 87 reviews](ensemble-review.md#where-did-20-places-go).
Why do the 81 groups together get only 67 places?

## Which purchases made the top ten?

```sh
{{#include ../design/start.txt:shoppers}}
```

In [lesson 27](shoppers.md#follow-the-purchase), compare **Gain** and
**Loss** on Online Retail validation, seed 42. With votes from up to
200 similar shoppers, shopper 1754’s tea glass moved from rank 17 to 9.
Shopper 1512’s lunch bag fell from 10 to 12. Only the first ten count.
Higher NDCG@10 ↑ is better. Change `k` in step 2 to inspect the vote.

## Which frequency is loudest?

Run `cargo notebooks airfoil`. On [validation sweep 15](airfoil.md#follow-a-sweep),
which curve, `Raw` or `Logged`, peaks at the measured 4,000 Hz?
In [lesson 28](notebooks.md), set `sweep = 12` in step 5 and rerun just
that cell. Which prediction is closer at 200 Hz?

Run `cargo notebooks ramps` and [try 500 Hz](piecewise.md) in lesson 32.
`piecewise_bins` in `examples/airfoil/ramp5.yaml` gives frequency five
ramps. Change `i` from `4` to `3` in step 4. Which ramp moves at 400 Hz?
Below the training range all five read zero. Above it all five read one.
When frequency is missing (`None` in `examples/piecewise.rs`), you get
five zeros with a missing flag of one. Which model has the lowest
validation RMSE ↓ in dB?

Run `cargo notebooks ensemble` and [compare three predictions](ensemble.md)
in step 3 of lesson 33. Change `row` from `1` to `17` and rerun that
cell. Which is closer to the microphone reading of 110.515 dB,
seed 42 or the mean of all three predictions? Lower absolute error is better.

## A robot joins the band. Which desk gets the story?

Run `cargo notebooks headlines`. All 16 headlines in [lesson 29](notebooks.md)
are invented. [Rewrite the headline](headlines.md#rewrite-the-headline):
drop `on stage` from `Robot joins band on stage`. Which word disappears
from the list of known words? Which topic overtakes `entertainment`?

Check your guess: `stage` disappears and `technology` takes the lead.

## Two reviews of the soup. Can the model tell them apart?

Run `cargo notebooks reviews`. In [lesson 30](notebooks.md),
[try two invented restaurant reviews](reviews.md#try-a-review): `Delightful soup`
and `Disappointing soup`. With words alone, both get the same probability
of a positive review (**50.37%**) because neither contains a known word.
Which gets the higher probability when you add character triples? Why?

Check your guess: `Delightful soup` wins, **94.01%** to **3.14%**.
`Delightful` shares `del`, `eli` and `lig` with `delights` from training.

```sh
{{#include ../design/start.txt:bundle}}
```

[Inspect the saved model](bundles.md). It uses **84 words** and
**349 triples**. Under `labels`, `positive` comes second. Open
`runs/soup.csv` and check the first two values in `p_positive`.

[Try three messages](messages.md#try-three-messages) in one Rust session.
The first message comes up again at the end. Do the first and third
`p_positive` scores match?

```sh
{{#include ../design/start.txt:messages}}
```

Yes. Both score **94.01%**. The middle message scores **3.14%**.

[Get probabilities and vectors together](text-pair.md#read-the-two-scores).
In `runs/soup-vectors.csv`, compare `embedding_0` and `embedding_1`.
Which raw score is higher for the second review?

```sh
{{#include ../design/start.txt:withvector}}
```

`embedding_0` wins: **1.71** for negative versus **−1.71** for
positive. [Compare one call with two](text-pair.md#compare-one-message).
On June headlines with ReLU 32, one call saved **37.25%** of warm time.

```sh
{{#include ../design/start.txt:groups}}
```

Open `runs/focus.svg`. [Compare the same six reviews by topic](groups.md#six-reviews).
The model got all four `dish` labels right but only one of the two
`mixed` labels. Which group has higher **log loss ↓**?

## Which headline comes first?

[Search six invented titles with BM25](story-search.md#try-three-queries).
Open `runs/harbor.csv`. Why does `Ferry` return `index` 2 before 4?
Why is there no row for `Orchard`?

```sh
{{#include ../design/start.txt:story}}
```

Both ferry titles score **1.112357**. The earlier catalog row wins
the tie. No title contains `Orchard`, so `empty_lists` is **1**.

[Compare two lists of real news headlines](story-search.md#follow-one-query).
For June query 0, both methods find two related titles in the first five.
Which method finds two more when you show ten?

[Follow title 14936 in three BM25 engines](story-engines.md#follow-one-title).
Why does it move from tenth to ninth? Compare its score with 3859’s.
Only the `bm25` crate gives 14936 a higher score. The other engines
break the tie by putting the smaller ID first.

[Try a 3 MiB limit on the Unique catalog](story-build.md#choose-a-limit).
BM25 fits. Why does TF-IDF need 395,272 more bytes for the same titles?

[Save the index and search it again](story-search.md#save-the-index-for-later).
`text query` reads the index instead of the catalog. Compare
`runs/reopened.csv` with `runs/harbor.csv`. All four results should match,
including the scores and the tie order.

```sh
{{#include ../design/start.txt:savedstory}}
{{#include ../design/start.txt:harbor}}
```

In step 5 of [lesson 37](story-search.md#try-three-queries), change
`Ferry` to `Harbor lighthouse`. You’ve already read rows 0 and 2.
Which two headlines do you expect to see when you skip those rows?

Now [search only rows 1, 3 and 4](story-search.md#search-only-available-titles).
In `runs/available.csv`, which headline fills the second spot?

```sh
{{#include ../design/start.txt:within}}
```
