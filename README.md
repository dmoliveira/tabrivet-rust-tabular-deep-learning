<p align="center">
  <a href="https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/"><img src="docs/assets/tabrivet.webp" width="100%" alt="TabRivet — tabular neural networks in Rust"></a>
</p>

<h1 align="center">Tabular machine learning in Rust</h1>

<p align="center">
  <strong><a href="https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/">Playbook</a></strong> ·
  <strong><a href="notebooks/">Rust notebooks</a></strong> ·
  <strong><a href="docs/recipes.md">Dataset recipes</a></strong> ·
  <strong><a href="docs/predict.md#use-the-rust-api">Rust API</a></strong> ·
  <strong><a href="docs/tuning.md">Tuning</a></strong> ·
  <strong><a href="https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/benchmarks/">Benchmark charts</a></strong> ·
  <strong><a href="docs/metrics.md">Metric guide</a></strong>
</p>

[![Public alpha](https://img.shields.io/badge/status-public%20alpha-116e65?style=flat-square)](docs/plan.md)
[![Native CLI tests on Linux, macOS and Windows](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/actions/workflows/ci.yml)
[![Native Rust CPU](https://img.shields.io/badge/Rust-1.90%2B-b44c29?style=flat-square)](docs/install.md)
[![Lean 4 proofs](https://img.shields.io/badge/Lean%204-46%20checks-315778?style=flat-square)](docs/contributing.md#what-lean-checks)

**TabRivet** trains residual neural networks on numeric and categorical CSV
columns. Predict a value, estimate uncertainty, classify rows, rank items
or search embeddings. The native Rust CPU trainer streams batches, learns
preprocessing from training rows and resumes mid-epoch. Deploy the same
SafeTensors file in a CLI job or Rust application.

**Quickstarts** · [English](docs/quickstart.md) ·
[Español][es] · [Português][pt] · [Français][fr] · [Italiano][it] · [日本語][ja] · [简体中文][zh] · [العربية][ar] · [Deutsch][de] · [हिन्दी][hi] · [한국어][ko] · [Bahasa Indonesia][id] · [Türkçe][tr]

[es]: https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/start-es.html
[pt]: https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/start-pt-BR.html
[fr]: https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/start-fr.html
[it]: https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/start-it.html
[ja]: https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/start-ja.html
[zh]: https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/start-zh-Hans.html
[ar]: https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/start-ar.html
[de]: https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/start-de.html
[hi]: https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/start-hi.html
[ko]: https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/start-ko.html
[id]: https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/start-id.html
[tr]: https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/start-tr.html

## Start with a real question

Install [Rust](https://rustup.rs/) 1.90+ and your platform’s linker.
The data is included. From a terminal:

```sh
git clone https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning.git tabrivet
cd tabrivet
cargo notebooks regression
```

**Can we predict fuel economy for newer cars?** This trains on 1970–78
models and checks 58 validation cars from 1979–80. The training-mean
baseline scored **11.86 mpg RMSE** and the network **4.17 mpg**.
**Lower is better:** RMSE measures error in miles per gallon and gives
large misses extra weight.

**What does it rely on?** Giving each car another car’s weight and
horsepower together raised RMSE by **5.30 mpg** on average.
[Compare all ten shuffles](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/embeddings.html#try-a-different-shuffle)
or change `shuffle` in the final exercise.

[See benchmark charts](#what-we-measured) · [How to read a score](docs/metrics.md)

To [score the baseline](docs/analysis.md#set-a-baseline-before-fitting)
and [compare inputs before training](docs/analysis.md), run:

```sh
cargo tabrivet baseline examples/mpg/regression.yaml
cargo tabrivet describe examples/mpg/regression.yaml --correlate horsepower,weight,year,mpg --heatmap cars.svg
cargo tabrivet describe examples/bikes/poisson.yaml --category-shift calendar.svg
```

Open `cars.svg` for training correlations. In `calendar.svg`, the month
distribution changed by [83.18% total variation](docs/analysis.md#plot-category-shift)
even though every validation month appeared in training. The JSON includes
runtime and peak RAM. Both commands accept `--compare incoming.csv`:
`baseline` needs labels, while `describe` needs only the inputs.
Read [`row_shift.novel_input`](docs/analysis.md#count-affected-rows-once)
to count affected rows once, even when several features change together.

| Open a Rust notebook | What you’ll learn | Run from the checkout |
| --- | --- | --- |
| [01 · Classification](notebooks/classification.ipynb) | Read an Iris confusion matrix and shortlist species | `cargo notebooks classification` |
| [02 · Regression](notebooks/regression.ipynb) | Plot correlations and shuffle weight and horsepower separately and together | `cargo notebooks regression` |
| [03 · Counts](notebooks/counts.ipynb) | Plot calendar shifts and predict daily bike rentals across seasons | `cargo notebooks counts` |
| [04 · Intervals](notebooks/intervals.ipynb) | Compare fixed and adaptive ranges on Abalone | `cargo notebooks intervals` |
| [05 · Ranking](notebooks/ranking.ipynb) | [Reweight 17 preferences](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/rank-weighting.html), compare three seeds and check two baselines | `cargo notebooks ranking` |
| [06 · Retrieval](notebooks/retrieval.ipynb) | Compare candidate formats, recommend books and search hidden vectors by cosine | `cargo notebooks retrieval` |
| [07 · Tuning](notebooks/tuning.ipynb) | Compare width and dropout, then replay a [member-count search](examples/cars/members.yaml) across three seeds | `cargo notebooks tuning` |
| [08 · Decisions](notebooks/decisions.ipynb) | Weigh rare failures and set a cutoff for costly misses | `cargo notebooks decisions` |
| [09 · Online Retail](notebooks/retail.ipynb) | Turn sparse purchase histories and product descriptions into a ranked list | `cargo notebooks retail` |
| [10 · Clicks](notebooks/clicks.ipynb) | Predict the next news section from five requests and compare a transition matrix | `cargo notebooks clicks` |
| [11 · Candidates](notebooks/candidates.ipynb) | Search by text, rerank with RankNet and count the purchases that search missed | `cargo notebooks candidates` |
| [12 · Hybrid](notebooks/hybrid.ipynb) | Combine text and shared buyers, match list lengths and check recall over time | `cargo notebooks hybrid` |
| [13 · Microsoft Web](notebooks/msweb.ipynb) | Recover a hidden visit, shuffle inputs and compare two networks with six rules | `cargo notebooks msweb` |
| [14 · Confidence](notebooks/confidence.ipynb) | Plot confidence before and after scaling, then inspect a misread U | `cargo notebooks confidence` |
| [15 · Links](notebooks/links.ipynb) | Trim two product graphs, compare recall and let one RankNet reorder both pools | `cargo notebooks links` |
| [16 · Repeats](notebooks/repeats.ipynb) | Reserve slots for new products and count first purchases before and after RankNet | `cargo notebooks repeats` |
| [17 · Robust regression](notebooks/robust.ipynb) | What if 8 rings becomes 80? Compare four losses on original and altered labels | `cargo notebooks robust` |
| [18 · Diversity](notebooks/diversity.ipynb) | Spread similar products apart and measure the cost in lost matches | `cargo notebooks diversity` |
| [19 · Similar letters](notebooks/similar.ipynb) | Find the ten closest letters before and after learning features | `cargo notebooks similar` |
| [20 · Handwritten digits](notebooks/digits.ipynb) | See when three votes fix a mistake and when they cause one | `cargo notebooks digits` |
| [21 · Click history](notebooks/suffix.ipynb) | Give shorter paths a vote when only one reader matches | `cargo notebooks suffix` |
| [22 · Shuffle blocks](notebooks/shuffle.ipynb) | Can the first update include July if the file starts in January? | `cargo notebooks shuffle` |
| [23 · Appliance forecasts](notebooks/energy.ipynb) | Predict one reading an hour ahead and see why RMSE and MAE disagree | `cargo notebooks energy` |
| [24 · Phone activities](notebooks/motion.ipynb) | Summarize nine signals and trace sitting versus standing errors by person | `cargo notebooks motion` |
| [25 · Spambase](notebooks/spam.ipynb) | Review one message in ten and see how much spam stays in the inbox | `cargo notebooks spam` |
| [26 · Bank Marketing](notebooks/bank.ipynb) | Predict before each call and compare expected subscriptions with recorded counts | `cargo notebooks bank` |
| [27 · Similar shoppers](notebooks/shoppers.ipynb) | [Follow two purchases across rank ten](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/shoppers.html#follow-the-purchase) with a vote from similar baskets | `cargo notebooks shoppers` |
| [28 · Airfoil noise](notebooks/airfoil.ipynb) | [Trace a frequency sweep](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/airfoil.html#follow-a-sweep) and compare raw and logged inputs | `cargo notebooks airfoil` |
| [29 · Headlines](notebooks/headlines.ipynb) | [Edit a headline](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/headlines.html#rewrite-the-headline) and watch sparse word inputs change the predicted topic | `cargo notebooks headlines` |
| [30 · Reviews](notebooks/reviews.ipynb) | [Edit a review](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/reviews.html#try-a-review) to see which parts of an unfamiliar word match | `cargo notebooks reviews` |
| [31 · Hash buckets](notebooks/buckets.ipynb) | [Follow two purchases](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/hash-buckets.html#follow-two-products) that share a bucket and compare three models | `cargo notebooks buckets` |
| [32 · Ramps](notebooks/ramps.ipynb) | Turn 500 Hz into five numbers and [compare equally wide models](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/piecewise.html) | `cargo notebooks ramps` |
| [33 · Three predictions](notebooks/ensemble.ipynb) | Average the answers from three seeds and [check where the error grows](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/ensemble.html) | `cargo notebooks ensemble` |
| [34 · Bookmarks](notebooks/bookmarks.ipynb) | [Move the second match](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/rank-map.html) and score predictions from another ranker | `cargo notebooks bookmarks` |
| [35 · Listeners](notebooks/listeners.ipynb) | [Give each listener a vote](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/weighted-evaluation.html) and see why two classifiers swap places | `cargo notebooks listeners` |
| [36 · Bus stops](notebooks/stops.ipynb) | [Hold out an entire stop](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/cross-validation.html) and compare scores per window, fold and person | `cargo notebooks stops` |
| [37 · Harbor](notebooks/harbor.ipynb) | [Search six titles](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/story-search.html), hide articles you’ve read and reopen two indexes | `cargo notebooks harbor` |
| [38 · Petals](notebooks/petals.ipynb) | Check every Iris probability and [compare three fits with one shared network](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/shared-ensemble.html) | `cargo notebooks petals` |
| [39 · Trolley](notebooks/trolley.ipynb) | [Fill the empty places](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/dense-filter.html) in a recommendation list and compare Float32 with Int8 | `cargo notebooks trolley` |
| [40 · Spool](notebooks/spool.ipynb) | [Follow a word to its products](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/inverted-cosine.html#follow-one-word) and see why the doormat takes place 37 with a score of zero | `cargo notebooks spool` |
| [41 · Kettle](notebooks/kettle.ipynb) | [Check when the labels arrive](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/time-folds.html#move-the-clock), forecast a week with two training histories and see why RMSE and MAE disagree | `cargo notebooks kettle` |
| [42 · Snap](notebooks/snap.ipynb) | [Reveal the fifth suggestion](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/buyer-bm25.html#follow-shopper-2738) and see why BM25 finds fewer first-time purchases but reaches more buyers | `cargo notebooks snap` |
| [43 · Prism](notebooks/prism.ipynb) | Calibrate three members together and [see why a more confident mistake can cost less](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/shared-temperature.html#can-the-first-two-guesses-both-gain-probability) | `cargo notebooks prism` |

Run all 43 with `cargo notebooks`, or [work cell by cell](notebooks/README.md#work-cell-by-cell)
with Evcxr. Each lesson shows the settings, draws SVG charts and reports
[runtime and peak RAM](docs/notebooks.md#time-and-memory).
The full run saves `lessons.csv`, `time.svg` and `ram.svg` for your machine.

Try [two YAML recipes](examples/reviews/) for word and character features.
Train with `cargo tabrivet text train examples/reviews/triples.yaml -o reviews.safetensors`.
Check the label order with `cargo tabrivet text inspect reviews.safetensors`.
Then [evaluate a labeled CSV](docs/classification.md#evaluate-labeled-text) or
[predict one sentence in Rust](docs/predict.md#predict-one-document).
For real reviews, `cargo xtask sentiment --archive` replays the
[Amazon, IMDb and Yelp comparison](benchmarks/README.md#sentiment-transfer).

Have titles but no labels? [Search a CSV with BM25 or TF-IDF](docs/story-search.md).
Try `cargo run --locked --no-default-features --example story_search` to see
why the methods rank two lighthouse headlines differently. The [Rust example](examples/story_search.rs)
reuses one index across queries and excludes a previous match before selecting the next two.
On **16,100** eligible news queries, BM25 improved NDCG@10 ↑ from **0.5871 to 0.5958**.
[Inspect a query where TF-IDF won](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/story-search.html#follow-one-query)
or replay the results offline with `cargo xtask story-search --archive`.
Compare [TabRivet, Tantivy and the `bm25` crate](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/story-engines.html)
on the same titles with `cargo xtask story-engines --archive`.
The chapter shows where the lists diverged, plus build time, search time and peak RAM.

For a recurring search, [save an index once](docs/story-search.md#save-the-index-for-later)
with `text index`, then run `text query` without the original catalog.
On this machine, saving paid off [by the second batch of 64 queries](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/story-search.html#when-does-saving-pay-off).
[Choose an index budget](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/story-build.html#choose-a-limit)
and compare logical bytes, file size and peak RAM on four catalogs.
Pass [`--within examples/harbor/available.csv`](docs/story-filter.md#try-it-with-three-cards)
to rank only available titles. In Rust, `session.search_within` accepts a new list per query.
With 252 of 64,407 titles available, this took **9.39 µs/query** versus
**86.23 µs** for excluding the other 64,155. Both returned identical results.
[Watch a related title enter at rank eight](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/story-filter.html#fill-the-empty-places)
or replay the comparison with `cargo xtask story-filter --archive`.

For a larger text example, [follow one news desk](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/news.html#follow-one-desk).
Run `cargo xtask topics --archive` to replay [News Aggregator](benchmarks/README.md#news-aggregator)
offline. On 253,441 training titles, the word matrix used **19.79 MiB**
as sparse rows versus **21.81 GiB** for dense floats.
`cargo xtask text-speed --archive` compares [word lookup, CSV export and RAM](docs/latency.md#how-much-does-word-lookup-cost)
using the same saved models in both builds.

For individual messages, [reuse a Rust text session](docs/messages.md).
On the news ReLU model, median warm time fell from **679 to 443 ns/call**
and peak RAM from **13.35 to 13.11 MiB**. All six models matched the saved
probabilities bit for bit. [Try a deadline](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/messages.html#try-a-deadline)
or replay the measurements with `cargo xtask text-calls --archive`.
Need a vector too? `session.predict_with_embedding(text)?` returns both
in one pass. [Find the closest training review](examples/review_neighbors.rs)
or append vectors to a CSV with [`text predict --with-embeddings`](docs/text-pair.md).
On June headlines with ReLU 32, [one call instead of two](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/text-pair.html#compare-one-message)
cut warm time from **680.3 to 429.7 ns/message ↓**. Peak RAM rose
from **13.156 to 13.164 MiB ↓**. Both outputs matched bit for bit.
Replay the six comparisons with `cargo xtask text-pair --archive`.

[Which file should my application load?](docs/bundles.md) See how to
distinguish a predictor from a training checkpoint and [check a text model’s
identity in Rust](examples/load_text.rs). In a paired storage test with
100,000 words and 256 hidden units, streaming reduced median peak RAM for
saving from **302.20 to 105.86 MiB**. The smallest model used slightly
more RAM. Replay all four sizes with `cargo xtask bundles --archive`.

Try the [meter](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/energy.html#follow-a-reading)
and [phone](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/motion.html#follow-a-window)
in the browser. Run `cargo xtask signals --archive` to replay the
[three-seed network and XGBoost comparisons](benchmarks/README.md#appliance-forecasts-and-smartphone-activities) offline.

Set a [review budget](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/spam.html#choose-a-review-budget)
or [follow the calls](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/bank.html#follow-the-calls).
`cargo xtask review --archive` replays the [paired classification benchmarks](benchmarks/README.md#messages-and-later-calls).

[Combine three classifiers](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/ensemble-review.html)
with `ensemble --group-by word_freq_make --review-percent 10`. On Spambase,
one queue found **86 spam messages in 87 reviews**. Rounding down within
81 groups left only **67 reviews**. [Run the Rust example](examples/ensemble_review.rs).

**Inspect a RankNet update** with `cargo tabrivet check examples/restaurants/ranking.yaml --preview-query 1`.
The diner rated two venues differently, yet all eight inputs match.
[Step through the pairs](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/rank-pairs.html#follow-one-update)
or [compare training time and peak RAM on five workloads](benchmarks/README.md#ranknet-pairs).
Run `cargo run --example rank_weights` to see how [giving the first ten
positions more weight](docs/ranking.md#weight-the-first-ten-results) changes each comparison.
On Retail, Swap won validation but improved test NDCG@10 ↑ on only one
of three seeds. [Reorder 84 real lists](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/rank-weighting.html#follow-a-lunch-bag)
or run `cargo xtask rank-weighting --archive` for the comparison with XGBoost.

**Score a ranking CSV** with `cargo tabrivet score-ranking examples/shelf/bookmarks.csv --group visit --target relevance`.
Both lists start with a match. Add `--score together` to see MAP@5 ↑
rise from 0.70 to 1.00 while MRR@5 stays at 1.
[Compare six metrics at four cutoffs](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/rank-map.html#compare-the-same-predictions)
or run `cargo xtask rank-map --archive`. The same Rust scorer checked
[25.18 million exported predictions](benchmarks/README.md#mean-average-precision-at-four-cutoffs)
in 4.15 s of scoring time across 54 processes, each peaking below 3.68 MiB.
In a separate [before/after test](docs/rank-map.md#when-a-query-id-repeats),
reusing a checked query ID cut Retail wall time from **96.605 to 87.199 ms**
on 428,928 rows. With a new ID on every row the Rust accumulator slowed
by **4.26%** on the paired measure.

For restaurants, try [adding distance or cuisine](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/dining.html#try-a-pair).
Distance separated all 69 validation pairs with identical inputs, yet
only one of three training seeds improved the ranking.
To serve a shortlist, [reuse one CPU ranking session](docs/ranking.md#serve-one-list-at-a-time)
across diners. The [Rust example](examples/rank_session.rs) works with
`--no-default-features`. The warmed session made zero allocations on
all twelve inputs and met the speed criteria on eight.
[Compare six rounds](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/rank-session.html#compare-one-round)
or run `cargo xtask rank-session --archive`.

With [three resident rankers](docs/ensemble.md#serve-one-diner-at-a-time),
`Ensemble::rank_session(3)` shares one row of scratch space across the
models. [Serve 28 diners](examples/ensemble_session.rs) and compare
the 84 results with the CSV export. At `k=10`, [the three-model session](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/ensemble-session.html#compare-one-request)
used less peak RAM in all 54 pairs and met the speed rule on eight of
nine inputs. On raw Web rows, paired p99 rose **19.28%**. Replay
`cargo xtask ensemble-session --archive`.

The [width-16 CPU update](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/rank-projection.html)
cut warm query time in all 108 pairs that used the new loop. On Retail,
ranking 128 products from dense inputs took **14.08 → 8.00 µs** per
session call. Peak RAM rose **16 KiB**. Replay the paired measurements
with `cargo xtask rank-projection --archive`.

With categorical IDs, a ranking session [reads only active category weights](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/rank-inputs.html).
On Microsoft Web the same top ten took **76.59 → 42.44 µs** per query.
Session buffers fell **1,696 → 512 bytes** while paired process peak
RAM rose **400 KiB**. Replay `cargo xtask rank-inputs --archive`.

At the [default width of 32](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/row-projection.html),
the same idea cut warm time by **8.89–16.19%** across 24 dense and
sparse workloads. Six had **higher p99 by more than 5%**. Try the
[inference-only Rust example](examples/score_rows.rs) or replay
`cargo xtask row-projection --archive` for all six models and peak RAM.

With three models, the Rust SDK [encodes raw inputs once](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/ensemble-inputs.html).
Bank Marketing batches of up to 64 contacts took **66.30 → 52.24 µs**
with identical probabilities. Peak RAM moved from **7.508 to 7.430 MiB**.
One Abalone workload had **12.24% higher p99**. Try the
[two-contact example](examples/bank_mean.rs) or replay
`cargo xtask ensemble-inputs --archive`.

For classifier CSVs, [reusing probability buffers](benchmarks/README.md#classifier-csv-buffers)
cut heap requests ↓ from **74,516 to 549** on 24,608 Digits rows. The
median paired peak RAM ↓ fell **160 KiB**. Scoring time ↓ changed only
**−0.16%**. Replay `cargo xtask ensemble-csv --archive`.

<details>
<summary><strong>Run 26 recipes on 20 datasets</strong> · model files, CSVs and reports</summary>

Open the [benchmark atlas](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/atlas.html)
or run `cargo xtask atlas --archive --only energy` for [recorded scores,
row counts, runtime and peak RAM](benchmarks/README.md#dataset-atlas).
Use `--only bank` for later calls, or omit the filter for all 27 fits.

For larger downloads, [choose a dataset drive](docs/config.md#use-an-external-drive)
with `TABRIVET_DATA_ROOT`. Check it with `cargo xtask data-root` and
use paths like `"@data/bike/train.csv"` in portable recipes.

`cargo playbook` fits 25 models for the 24 default recipes. Run
`cargo playbook --peer-votes` for the alternative Web ranker or
`cargo playbook --shopper-votes` for [similar shoppers](docs/shoppers.md).
All report validation scores. Open the new
`runs/playbook.*/` folder:

| File | Look for |
| --- | --- |
| `spam/classifier/review.svg` | [Find 86 spam messages](docs/recipes.md#review-one-message-in-ten) in 87 places with `cargo playbook --only spam` |
| `bank/classifier/classification.json` | [Why 88.93% accuracy misses every subscription](docs/recipes.md#score-later-calls) with `cargo playbook --only bank` |
| `energy/forecast/scores.json` | [Forecast one home’s next-hour reading](docs/recipes.md#forecast-a-meter-reading) with `cargo playbook --only energy` |
| `airfoil/regression/scores.json` | [Predict a sound level](docs/airfoil.md) in decibels with `cargo playbook --only airfoil` |
| `motion/classifier/classification.json` | [Recognize six activities](docs/recipes.md#read-a-phone-sensor) on new people with `cargo playbook --only motion` |
| `letters/classifier/shortlist.csv` | Three guesses per printed letter, with full-distribution probabilities |
| `digits/classifier/neighbors.json` | [Ask for votes only below 95% confidence](docs/recipes.md#read-handwritten-digits) with `cargo playbook --only digits` |
| `letters/classifier/reliability.svg` | [Confidence vs accuracy](docs/classification.md#plot-reliability) in each band. Add `--only letters --test` for a second chart after scaling. |
| `restaurants/ranking/ranked.csv` | Up to three venues per diner, in rank order |
| `mpg/regression/shuffles.json` | [Paired effects](docs/embeddings.md#shuffle-related-inputs-together) for weight, horsepower and both together |
| `cars/ranking/shuffles.json` | [Why some shuffles score zero](docs/embeddings.md#when-a-whole-query-can-be-reused) · price, doors and boot size define each search |
| `shelf/recommend/books.csv` | Two titles per reader |
| `retail/ranking/ranked.csv` | Ten products per shopper; compare `retail/ranking/ranking.json` with `retail/validation-top-k.json` |
| `msnbc/next/shortlist.csv` | Three sections per visitor; check `baselines.json` for repeats and switches |
| `msweb/ranking/comparison.json` | [Recover a hidden site area](docs/msweb.md) with RankNet and five rules. Run `cargo playbook --only msweb`. |
| `msweb/ranking/shuffles.json` | [When shuffling text helps](docs/msweb.md#when-a-shuffle-helps) · ten validation rounds on 3,398 visitors |
| `abalone/upper/regions.csv` | A [calibrated interval](docs/calibration.md) from a pair of quantile models |
| `maintenance/classifier/threshold.json` | A binary decision rule that counts a missed failure as ten false alarms |

Use `cargo playbook --test` after model selection. For a single classifier
run `cargo xtask demo`. Run `cargo xtask guide` to execute the multilingual
quickstarts and check five CSV outputs, four SVGs and the Auto MPG shuffle results.

</details>

## What will shoppers buy next?

<a href="https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/retail.html"><img src="docs/assets/retail.webp" width="100%" alt="Shopping basket, sparse purchase history and ranked products"></a>

```sh
cargo playbook --only retail
```

Rank 128 products for each returning shopper using only earlier purchases
and catalog text. This offline [UCI Online Retail study](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/retail.html)
compares popularity, repeats, description similarity and a neural ranker.

On the final two months, **RankNet scored 0.4558 vs 0.4295 for repeats**.
**NDCG@10 ↑** rewards putting purchases near the top. It averages over
1,521 shoppers who bought a catalog item; 1,830 others were skipped.

With three slots, repeats matched **24 more shoppers**. With ten, RankNet
matched **34 more**. [Try different list sizes and metrics](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/retail.html#three-slots-or-ten).

Run `cargo run --example history` to [follow one shopper](examples/history.rs).
On 2,877 products, [reusing a compact log](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/retail.html#reuse-one-log)
cut median preparation time ↓ for four windows from **24.023 to 5.729 ms**
and peak RAM ↓ from **23.016 to 16.258 MiB**. Replay the six pairs with
`cargo xtask history-speed --archive`.

[Dense and sparse features](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/features.html) · [Compare feature sets](docs/tuning.md#compare-feature-sets) · [Scores by seed and peak RAM](benchmarks/results/native-retail-604eb12.json)

### What if similar shoppers vote?

```sh
cargo notebooks shoppers
cargo xtask shoppers --archive
cargo xtask shopper-speed --archive
```

[Follow a tea glass across rank ten](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/shoppers.html#follow-the-purchase).
With one extra input from up to 200 similar baskets, mean test
**NDCG@10 ↑** rose **0.45724 → 0.46429** over three paired seeds.
With the same saved voting model, [faster neighbor search](docs/shoppers.md#same-votes-less-time)
cut median ranking time for all 2,920 validation lists from **118.38 to
76.40 ms**. Peak RAM was **7.09 → 7.05 MiB**.

### How many products should reach the ranker?

```sh
cargo notebooks candidates
```

First retrieve products by description. Then let the same network pick
ten. On **validation**, a 50-item pool sent **68% fewer rows** to RankNet
than all 128 items. NDCG@10 fell from **0.5131 to 0.5119**. Seven fewer
buyers got a match. [Explore individual lists](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/candidates.html).

<p align="center">
<img width="48%" src="docs/assets/benchmark-rerank-ndcg.svg" alt="Validation NDCG@10: text 0.4560, rerank 10 items 0.4799, rerank 50 items 0.5119, rank all 128 items 0.5131. Higher is better.">
<img width="48%" src="docs/assets/benchmark-rerank-rows.svg" alt="Network rows: text only 0, pool of 10 up to 28,475, pool of 50 up to 119,852, full catalog 373,760. Lower is better at equal quality.">
</p>

With the **same 50-item limit**, in-memory scoring with sparse product
text returned identical ranked IDs and scores. For 2,920 shoppers, median
wall time fell from **106.61 to 30.43 ms** vs CSV and peak RAM from
**9.02 to 8.50 MiB**. [Compare runs](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/candidates.html#time-the-ranking-step)
or [reproduce the 27 trials](benchmarks/README.md#in-memory-ranking-vs-csv).

On the [optional 2,877-product catalog](examples/README.md#retrieve-candidates-from-a-larger-catalog),
sparse top-10 retrieval took **30.60 ms** and **10.53 MiB** peak RAM
vs **106.88 ms** and **64.83 MiB** for dense scoring. Same item IDs and
scores for 3,138 shoppers. [Three-run medians on an Apple M5 Pro](benchmarks/README.md#candidate-retrieval),
before reranking.

Already have sparse scores? [Stream the top pairs](examples/sparse_reports.rs)
with `pool.rank_each` or evaluate them directly with
`pool.report_discovery(&past, &labels, &[1, 3, 5, 10])?`. On 778,916
scores for 3,602 shoppers, the same report took **4.841 ms** instead
of **19.686 ms** with ranked lists. Peak RAM was **17.65 MiB** for
both, rounded. [Inspect each round](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/sparse-reports.html#how-long-does-a-report-take)
or [replay the benchmark](benchmarks/README.md#time-a-top-ten-report).

### What if product names share no words?

```sh
cargo xtask related
```

[Explore shared buyers](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/related.html).
On 2,877 products, a ten-link graph raised validation recall@50 from
**31.58% for text to 33.16%**, but reached 11 fewer buyers. Sparse and
dense graphs returned identical candidates at **18.19 vs 49.77 MiB**
peak RAM. On the bundled 128 products, dense built the graph faster.

Try [BM25 on shopping baskets](docs/features.md#weight-repeat-orders-with-bm25)
with `cargo run --locked --no-default-features --example related -- --method bm25 --item 82`.
Purchase counts and basket sizes change the green clock’s third match
from kitchen scales to a bird ornament. [Compare the buyers reached](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/buyer-bm25.html#who-gets-a-match).
On 2,877 products in October–November, each graph predicted first-time
purchases for 617 buyers in its top 20, but only 517 appeared in both groups.

Try `cargo xtask graph-sweep --archive` to [fit a graph in 256 KiB](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/graph-sweep.html).
With peer votes on 2,877 products, ten links gave **34.95% recall@50 ↑**
versus **33.25%** for fifty. Reusing the graph across five limits
cut median wall time from **757 to 378 ms** with **20.88 MiB** peak RAM.

### Who still gets something new?

```sh
cargo xtask repeats --archive
```

With 20 links, a repeat-purchase bonus raised **recall@50 ↑ from
34.99% to 44.18%** on 2,877 products. First-time hits@10 fell from
487 to 28. [Reserve every third slot](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/repeats.html)
and that count rises to **297**, with **42.39% recall@50**.

See how [discounting older purchases](docs/features.md#give-recent-purchases-more-weight)
changes one shopper’s first five suggestions:

```sh
cargo run --locked --release --no-default-features --example decay -- --half-life-days 60 --shopper 0
```

On 2,877 products in October–November, [decay vs counts](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/decay.html)
reached **71 vs 34 buyers** with a first-time hit in the top ten.
But **NDCG@10 ↑ fell from 0.35468 to 0.34266** and paired peak RAM ↓
rose by **3.54 MiB**. Check both catalogs with `cargo xtask decay --archive`.

On 128 products, [lesson 16](notebooks/repeats.ipynb) tries the same
display rule with RankNet. Scoring shared products once cut median
ranking time from **55.84 to 25.78 ms**, with **10.77 MiB** peak RAM.
Run `cargo xtask pool-reuse --archive` for the three comparisons.

### How many clocks belong on one shelf?

[![Three similar clocks become a clock, a teacup and a bag. Try the interactive shelf.](docs/assets/diversity.webp)](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/diversity.html#move-the-red-clock)

Run `cargo notebooks diversity`. On one shopper’s list, a penalty of
eight ranks for similar descriptions moved the red clock from second
to fifth. Across all 2,920 lists, text overlap ↓ fell **15.3%**, while
validation NDCG@10 ↑ slipped from **0.5131 to 0.5071**.

`cargo xtask diversity --archive` compares six penalties. With a 64.5 KiB
cache and four threads, the six text reranks took **4.78 ms** instead
of **46.91 ms**. Process peak RAM rose from **8.30 to 8.78 MiB**.
[See the timing boundaries](benchmarks/README.md#variety-within-a-list).

### Does combining the searches help?

```sh
cargo notebooks hybrid
```

On the bundled products, the hybrid found **75.79% vs 74.13%** of each
validation buyer’s purchases on average, giving each shopper exactly as
many slots as text search. With up to 50 slots, it found **76.77%**.
After RankNet picked ten, **1,033 vs 1,027** buyers got a match.

That cost two searches and 9,686 extra rows to score. Median retrieval
time rose from **11.25 to 28.25 ms**, peak RAM from **7.97 to 10.44 MiB**.
[Try the vote weights](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/hybrid.html)
or [inspect all 54 trials](benchmarks/README.md#hybrid-retrieval).

### Can I reuse the catalog?

```sh
cargo xtask index
```

All three methods returned identical products and scores. For 3,138
shoppers and 2,877 products, four threads cut median repeat-search time
from **152.35 to 63.19 ms** versus separate matrices. Peak RAM fell from
**26.52 to 20.20 MiB**. One thread used **18.33 MiB** but took **199.78 ms**.
Including the initial build, the first batch was nearly tied between
matrices and four threads. [Explore the nine rounds](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/indexing.html#compare-nine-rounds).
The command uses the bundled 128 products; [run both sizes](benchmarks/README.md#reusing-a-hybrid-index).

Want recent purchases to guide the text search while the shared-buyer
graph uses every purchase day? [Give each search its own input](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/features.html#different-signals-for-text-and-buyers)
with `HybridQuery`. Compare all four combinations on one index:

```sh
cargo run --locked --release --no-default-features --example hybrid_query -- --shopper 0
```

In October–November, weighting recent days only in the text search raised
recall@50 ↑ from **30.35% to 31.23%** on 2,877 products, but lowered it
from **73.24% to 72.52%** on 128. Weighting both searches missed the
top-ten target and added **2.28 MiB** of peak RAM per pair at the median
on the larger catalog. [Change one search](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/hybrid-age.html#change-one-search)
or replay the comparison with `cargo xtask hybrid-age --archive`.

### What if an item sells out?

```sh
cargo run --locked --no-default-features --example hybrid_query -- --shopper 0 --within 0,4,8,12,16,20,24,28 --exclude-seen
```

Remove `4` and try again. Both searches vote on the remaining products
while keeping the shopper’s whole history. On a separate 2,877-product
test with synthetic stock, recall@50 ↑ rose **1.90% → 4.15%** versus
filtering after the vote. With the same number of places per buyer,
recall was **1.90% → 1.98%**. The top-ten result was inconclusive.
Warm time ↓ rose **11.18 → 15.00 µs** per shopper and peak RAM ↓ was
**16.555 → 16.539 MiB**. [Follow three buyers](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/hybrid-stock.html#follow-a-buyer)
or [replay all four comparisons](benchmarks/README.md#recommend-what-is-in-stock).

### Which products fill the empty places?

```sh
cargo run --locked --no-default-features --example active_products
cargo xtask dense-filter --archive
```

The first command filters the five closest products for shopper 0.
All five disappear. Give `CosineIndex::search_within` the 102 eligible
row IDs instead and it returns five suggestions. Add `-- --precision int8`
to see the last two trade places. Try `-- --sparse` to
[keep the product rows in CSR](docs/csr-cosine.md) at the original
precision. The example prints the index size and the caller’s workspace.
Add `--explain 74` to the sparse command to see
[which words favor the lunch bag](docs/csr-cosine.md#which-words-put-the-bag-ahead).

On the [2,877-product catalog](benchmarks/README.md#fill-a-recommendation-list),
we recommended recently sold products the shopper had never bought.
October Float32 recall@50 ↑ rose **4.04% → 6.62%**. Just **four** of
the **1,134** extra hits appeared in the first ten places, and mean
precision@50 ↑ fell **3.82% → 2.96%**. [Follow a bag to rank 38](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/dense-filter.html#find-the-bag)
or try [lesson 39](notebooks/trolley.ipynb) offline.

With the same eligible IDs and ready-made Float32 profiles,
[CSR reproduced all 180,100 scores and ranks](benchmarks/README.md#keep-cosine-rankings-in-csr).
On one Ubuntu CPU caller, warm time ↓ fell **2,275.14 → 27.09 µs**
per shopper and peak RAM ↓ fell **54.22 → 16.67 MiB**.
Replay the matched processes with `cargo xtask csr-cosine --archive`.

For the same 2,877 products, try `--inverted` instead of `--sparse`
to [follow product lists by word](benchmarks/README.md#search-by-product-or-by-word).
On a fresh Ubuntu host, Float32 **Rows → Postings** took **20.18 → 15.20 µs**
per warm shopper ↓ with identical rankings. The paired reduction was
**24.93%**. Peak RAM ↓ was **16.38 → 16.49 MiB**. Budget 15,784 more
bytes per caller. Replay with `cargo xtask inverted-cosine --archive`.

### Can I get just one shopper’s history?

```sh
cargo run --quiet --locked --no-default-features --example history -- \
  --counts-before 304 --shopper 0,3976,0 --max-bytes 416
```

Use `log.history_for(304, &[0], budget)?` for one shopper. The command
above requests three rows so you can see how it handles duplicates
and empty histories. Shopper 0 bought **24 products** before 1 October.
Shopper 3976 first appears later, so the CSV keeps `1,3976,,` between
the two copies. [Try the example and compare lookup costs](docs/retail.md#look-up-one-shopper).

Have just `events.csv`? Add `--products 128` for this extract. In Rust,
`PurchaseHistory::new(product_count, events)?` indexes distinct purchase
days without a product matrix. For 2,877 products it [kept 125,136
fewer heap bytes](benchmarks/README.md#index-purchases-without-product-vectors)
than copying the matrix into a full log (−8.53%).

The example reads columns by name. To cap the input, add `--max-events 79150`.
[`PurchaseHistory::from_csv`](docs/purchase-csv.md#read-your-own-file)
reads the file in one pass. On 302,614 records the import requested
[45.86% fewer heap bytes](benchmarks/README.md#read-purchases-in-one-pass)
than collecting all the triples first. [Try eight receipts](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/purchase-csv.html#try-eight-receipts)
to see how the input limit differs from the prediction date.

Need **every earlier buyer**? Use `sales.counts_before(304, budget)?`
for sorted IDs and counts or [`sales.window(304..365, budget)?`](docs/retail.md#export-a-purchase-window)
to add the next 61 days of labels. On 2,877 products, extracting that
window directly used [53.58% fewer allocated bytes](benchmarks/README.md#extract-a-purchase-window)
than making a full snapshot and taking the same rows.

For a stream of IDs, replace `--max-bytes 416` with `--session-bytes 1536`.
The CSV is identical. A [reusable history session](docs/retail.md#borrow-one-history-row-at-a-time)
made **zero heap requests** during 11,099 lookups across two catalogs.
For an owned row on the 2,877-product catalog,
[looking up shopper 0 directly](benchmarks/README.md#look-up-selected-shoppers)
took **0.73 µs** versus **1,356.43 µs** to build and select from a
fresh snapshot. Peak RAM ↓ was **16.88 vs 16.68 MiB**.

### How do I turn that ID into a list?

```sh
cargo run --quiet --locked --no-default-features --example live_shoppers -- \
  --before 304 --shopper 0,3976,0 --top-k 5 --max-bytes 5540
cargo xtask live-profiles --archive
```

[Change the date](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/live-profiles.html#move-the-date)
to day 365. The middle request now returns a zinc candle holder first.
The [Rust example](examples/live_shoppers.rs) borrows one history,
projects it into word weights and searches only active, unseen products.
To [search by word](docs/live-profiles.md#reserve-space-once) instead,
add `--inverted` and change the day-304 budget to `--max-bytes 5632`.
For the same five suggestions with **4,864** caller bytes, use
`--inverted --tile-products 32 --max-bytes 4864`. [Inspect the tiles](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/inverted-cosine.html#reuse-32-product-sums)
to see the trade-off between caller space and list lookups.

Want fewer suggestions when the descriptions share no words? Use
`--positive-only` or `search.set_positive_only(true)` on a sparse
cosine session. [Compare shoppers 9, 598 and 3976](docs/live-profiles.md#stop-at-the-last-positive-score):
one gets 36 matches, one has no positive score and one has no profile.

Across 13,906 measured requests after setup, reusing those buffers
cut heap requests ↓ from **182,322 to zero** with identical rankings.
On 2,877 products, Float32 used **48,988 extra bytes per caller**.
Warm time ↓ was **30.31 → 29.38 µs** and peak RAM ↓ **16.38 → 16.37 MiB**.
The [paired reduction of 3.11%](benchmarks/README.md#build-a-profile-on-request)
fell short of the 10% speed target.

### How long does one shopper wait?

```sh
cargo xtask requests --archive 2877 --deadline-us 100
```

Replay the recorded timings offline. For one shopper, reusing a session
cut median warm search time from **14.85 to 13.65 µs** on 2,877 products.
Both workers peaked at **22.17 MiB**. With four shoppers per request,
four threads finished **99.02%** of calls within 100 µs. With sixteen,
throughput rose but only **49.22%** finished on time.
[Try another deadline](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/requests.html#try-a-deadline)
or [time your machine](benchmarks/README.md#warm-requests-from-new-shoppers).

**Can we return the same products faster?** In a separate six-round
comparison, adaptive selection cut single-shopper p50 from **14.83 to
7.83 µs** and p99 from **49.73 to 26.00 µs**. At four shoppers, serial
peak RAM rose by **0.30 MiB** per pair at the median. Run
`cargo xtask request-speed --archive` or
[explore the 941,400 timed calls](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/shelves.html#compare-a-pair).

## Which news section comes next?

<a href="https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/clicks.html"><img src="docs/assets/clicks.webp" width="100%" alt="Five requests at a desktop computer lead to three possible news sections"></a>

```sh
cargo playbook --only msnbc
```

**Top 3 accuracy ↑** asks whether any suggestion matched the sixth request.
On 37,276 held-out visitors the neural network scored **87.27%**, compared
with **85.62%** for the best of three rules. The network gained 628 matches
when readers switched sections and lost 14 when they stayed.
[Explore five click paths](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/clicks.html)
or [inspect the paired results and RAM measurements](benchmarks/results/native-msnbc-be2e577.json).

**What if only one training visitor matches?** [Try visitor 91](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/suffix.html#follow-five-clicks)
or run `cargo notebooks suffix`. On **validation**, mixing 25% click-history
counts with 75% network probabilities lowered mean **log loss ↓** across
three seeds from **1.10117 to 1.09395**. With seed 42, the blend gained
140 correct first choices on repeats and lost 75 on switches.
[Compare scores, time and peak RAM](docs/suffix.md).

**Should a quiet section count more?** On the same visitors, giving each
section equal training weight raised average **test log loss per section ↓**
from **1.17117 to 1.17973** for TabRivet and **1.15388 to 1.17578** for
XGBoost. With one vote per visitor, XGBoost had better probabilities.
Median fit peak RAM was **12.58 MiB** for TabRivet and **440.59 MiB** for
XGBoost. [Follow one section and compare the work each fit includes](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/sections.html)
or run `cargo xtask sections --archive --by-section`.

For inference, [see which nine of 103 channels are active](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/sparse-inputs.html#follow-one-visitor).
At 8,192 rows per batch on one CPU thread, compressed sparse rows reduced
peak RAM from **10.33 to 7.24 MiB**. Predictions and embeddings matched
for all 37,053 validation visitors. Run `cargo xtask sparse-inputs --archive`
for all three batch sizes and the four-thread comparison.

Need both outputs? [Use the same embedding for prediction and search](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/embedding-reuse.html).
With sparse inputs on one CPU thread, median time to produce both the
vectors and predictions fell from **21.91 to 14.40 ms**. Peak RAM was
**8.07 vs 8.03 MiB**. Inspect all six pairs with `cargo xtask embedding-reuse --archive`.

**How long does one reader wait?** Three networks suggested three sections
in **2.6588 µs** per warm call with a borrowed list, versus **3.4213 µs**
with an owned list. Paired p99 ↓ fell **23.16%** and peak RAM ↓ fell
**450 KiB** on one CPU thread. [Try the 80 requests](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/class-speed.html#time-the-same-list)
or replay them offline with `cargo xtask class-speed --archive`.

## Does training make better neighbors?

<a href="https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/letter-neighbors.html#follow-a-letter"><img src="docs/assets/letter-neighbors.webp" width="100%" alt="An H beside a D, with a matching D under a magnifying glass"></a>

```sh
cargo notebooks similar
cargo xtask letter-neighbors --archive
```

On 1,891 validation letters, **precision@10 ↑** rose from **84.25% to
93.27%** with seed 42. That’s 1,705 more matching letters across
18,910 slots. [Inspect a D and a Y](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/letter-neighbors.html#follow-a-letter)
to see why the same method doesn’t win on every row.

For the learned vectors, median search time fell from **613.46 ms**
for individual queries to **212.48 ms** batched on one thread and
**63.31 ms** on four. All 18,910 IDs and scores matched. A separate
[preparation comparison](benchmarks/README.md#letter-neighbors) cut peak
RAM from **11.70 to 9.38 MiB** by encoding 512 rows at a time.

Can those neighbors help the classifier? [Give three training examples
half the vote](docs/classification.md#ask-three-neighbors-for-a-second-opinion).
On the same validation letters, this corrected **23** network mistakes
and introduced **4**. The extra index takes **4.55 MiB**.

Need to fit the index into 2 MiB? Try [`--index-precision int8`](docs/embeddings.md#pack-a-smaller-index).
The labeled index shrank to **1.22 MiB**. On the same 1,891 letters,
median CSV prediction fell from **72.02 to 33.82 ms** and peak RAM from
**9.71 to 5.16 MiB**. One correct E became an S.
[Watch the third vote change](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/compact-index.html#when-two-letters-swap)
or replay [the comparison](docs/compact-index.md) with `cargo xtask compact-index --archive`.

## Is that a 1 or an 8?

<a href="https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/digit-votes.html#follow-a-digit"><img src="docs/assets/digit-votes.webp" width="100%" alt="An eight on squared paper becomes a grid. A network and three handwritten examples vote."></a>

```sh
cargo notebooks digits
cargo xtask neighbor-votes --archive
```

[Change the vote weight](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/digit-votes.html#follow-a-digit)
on two actual handwritten digits. On 1,797 test examples from **13 unseen
writers**, mixing three votes with the network cut mean **log loss ↓**
from **0.15505 to 0.13913** across three seeds. XGBoost reached **0.13318**.
The blend made the fewest mistakes: **63.67** per fit versus **68** for trees.

Searching only below 95% confidence cut median CSV prediction time from
**27.54 to 14.04 ms** at **5.19 MiB** peak RAM for both voting rules.
Seed 42 lost two correct answers. [See all three seeds and timings](docs/digit-votes.md).

Another way to use those three fits is to [average their predictions](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/ensemble.html).
On the same Digits split this gave **0.12423 log loss** and **64 errors**
without a neighbor search. Serving 24,608 validation rows took **226.82 ms**
with all three models resident versus **108.89 ms** with seed 42 alone.
Peak RAM rose from **9.305 to 9.812 MiB**.

For three predictions from **one fit**, try
[`model.shared_members: 3`](examples/iris/shared.yaml) on native CPU.
The [Iris exercise](examples/iris/README.md#inspect-a-shared-ensemble)
compares one member with the mean using `predict --member 0` and the
[inference-only Rust SDK](examples/shared.rs). [See why all three missed
flower 13](docs/ensemble.md#train-three-members-together).

To find both mistakes, run `cargo tabrivet evaluate runs/petals/best.safetensors examples/iris/validation.csv --group-by petal_width`.
The [report](docs/groups.md#two-missed-flowers) scores the mean probabilities.
The correct species was the **second guess** for both misses. In Rust,
`GroupedClassificationScores::push_probabilities_f64` accepts those same
probabilities directly.
For a shared classifier, [fit one temperature after averaging](docs/classification.md#adjust-a-shared-classifier).
The [Banknote example](examples/shared_temperature.rs) compares log loss ↓,
Brier score ↓ and a 10% review queue with the inference-only SDK.

On Digits, [sharing the hidden weights](docs/shared-ensemble.md) cut
deployed bytes ↓ from **398,880 to 142,680** versus three independent
fits. Test mistakes ↓ fell from **64 to 60**, but log loss ↓ rose
**8.70%**. On 24,608 validation rows, peak RAM ↓ went from **10.141 to
9.805 MiB** and paired prediction time fell **0.12%**. None of the
six workloads met our [speedup rule](benchmarks/shared-ensemble.md).
Replay with `cargo xtask shared-ensemble --archive`.

Can we improve a shared model’s probabilities? In a [separate three-seed
study](benchmarks/README.md#calibrate-the-shared-mean), one temperature
lowered mean test log loss ↓ **4.93% on Digits** and **1.38% on Spambase**.
The rankings stayed identical. [See why seed 42 got worse on Digits](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/shared-temperature.html#try-the-same-guess-twice).
Serving individual messages cost an extra **1.214 µs** at p99, with
peak RAM near **17 MiB**. Replay with `cargo xtask shared-temperature --archive`.

The [shared CPU scorer](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/shared-scratch.html)
now reuses one row of temporary memory. For a calibrated, encoded
Spambase message in a batch of one, heap requests ↓ fell **12 → 2**
and allocated bytes ↓ **1,244 → 48**. The answer still holds **48 bytes**.
Replay [all 55 comparisons](benchmarks/README.md#shared-prediction-scratch-space)
with `cargo xtask shared-scratch --archive`.

In a separate [timing study](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/shared-speed.html),
the same API took **3.3943 → 3.1014 µs** per warm call. The paired
reduction of **8.53%** missed the 10% target. Peak RAM ↓ was **17.260 →
17.223 MiB**. Nine of 55 requests met the speed rule, all with one row.
[Replay the six pairs and inspect three regressions](benchmarks/README.md#shared-prediction-speed)
with `cargo xtask shared-speed --archive`.

A [fixed-width experiment](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/residual-speed.html#compare-the-two-builds)
won all six warm rounds for up to 32 raw messages. The paired reduction
was **9.90%** against a 10% target. Only **5 of 24** affected requests
qualified, and p99 rose **24.26%** for one sparse message. We kept
the generic projection. Replay with `cargo xtask residual-speed --archive`.

With a [wide shopper key](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/shared-categories.html),
the shared CPU scorer can keep one active column ID instead of a full
one-hot array. On 30,946 single-pair calls with 256 buckets, allocated
bytes ↓ fell **98.50%**, heap requests ↓ **61,892 → 30,946**. Every
probability matched. [Run the example](examples/README.md#predict-a-repeat-purchase)
or replay `cargo xtask shared-categories --archive`.

## What if the visits have no order?

<a href="https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/msweb.html"><img src="docs/assets/msweb.webp" width="100%" alt="Support and search point to a missing visit to the knowledge base"></a>

```sh
cargo playbook --only msweb
cargo playbook --peer-votes
```

Hide one visit, exclude the visible areas and rank every remaining
choice. On **3,453 held-out Microsoft Web visitors**, replacing mean
confidence with peer votes raised RankNet’s **hit rate@10 ↑** from
**77.18% to 79.26%**. **NDCG@10 ↑**, which rewards earlier hits,
rose from **0.5575 to 0.5710**.

[Explore the 110 gains and 38 losses](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/peer-votes.html#who-gained-a-hit)
or [compare time and peak RAM on a million candidates](benchmarks/README.md#peer-votes).

Try `cargo xtask peer-links --archive` to compare the rule alone.
[Ten links per area](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/peer-votes.html#how-many-links-do-you-need)
kept 2,622 validation hits versus 2,625 at full size, using **15% of
the graph storage**. Whole-process peak RAM stayed near 6.45 MiB.

## Use the library

Add `tabrivet = { path = "../tabrivet" }` and `anyhow = "1"` under
`[dependencies]` in a neighboring Rust project. Run this once with a new
directory:

```rust
use tabrivet::{Config, fit};

fn main() -> anyhow::Result<()> {
    let config = Config::load("../tabrivet/examples/shelf/recommend.yaml".as_ref())?;
    let model = fit(&config, "runs/books")?;
    let row = [Some("Ada"), Some("science"), Some("print")];
    println!("{:?}", model.predict_mixed(&[], &row)?);
    println!("{:?}", model.embed_mixed(&[], &row)?);
    Ok(())
}
```

For repeated requests [load the best model](docs/predict.md#use-the-rust-api)
once. The [books example](examples/neighbors.rs) shows how to [search a batch
of vectors](docs/embeddings.md#find-neighbors-for-many-rows) and recommend similar
books without matching each title to itself. For CSV files,
[`neighbors-batch` and `related`](docs/embeddings.md#search-a-csv-of-queries)
build one index under a byte budget, stream matches and report peak RAM.
For preference scores, see [grouped ranking](docs/ranking.md).

When most inputs are zero, [encode once as sparse rows](docs/predict.md#score-sparse-inputs-on-cpu).
If you need scores and embeddings, [reuse the learned vectors](docs/predict.md#score-learned-vectors)
to skip a second pass through the hidden layers:

```rust
let books = [tabrivet::Row::new(&[], &row)];
let x = model.transform_sparse(&books, 1024)?; // 1 KiB for these inputs
let vectors = model.embed_sparse(&x)?;
let scores = model.predict_embeddings(&vectors)?;
```

## Bring your own table

```sh
cargo tabrivet init experiment.yaml --interactive
cargo tabrivet check experiment.yaml
cargo tabrivet train experiment.yaml --run runs/first
```

Choose the target, features and separate training and validation files.
Use [YAML or TOML](docs/config.md). Only training rows determine numeric
scales and category IDs. Keep calibration and test rows separate.

Too many distinct codes? Try [hashing one column](docs/config.md#bound-a-large-category)
with `--hash-buckets sku=256` during `init`. Codes can share a bucket.
Run `cargo run --locked --example hash_buckets` to see how a collision
affects two recommendations.

Should a number have different slopes in different ranges? Try
`--piecewise-bins frequency_hz=5` with `init`, or run
`cargo run --locked --release --example piecewise`. [Move the input
from 400 to 500 Hz](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/piecewise.html#try-500-hz)
and see how the five channels and missing flag work.
With a saved model, run `cargo tabrivet audit-ramps best.safetensors incoming.csv`
to [count values outside its fitted ranges](docs/piecewise.md#check-for-clipping)
before you have labels.

<details>
<summary><strong>Pause, resume and deploy</strong> · try an Iris checkpoint</summary>

```sh
cargo tabrivet doctor --device cpu
cargo tabrivet check examples/iris/multiclass.toml
cargo tabrivet train examples/iris/multiclass.toml --run runs/flowers --max-steps 7
cargo tabrivet inspect runs/flowers/latest.safetensors
cargo tabrivet resume runs/flowers
cargo tabrivet evaluate runs/flowers/best.safetensors examples/iris/test.csv --detailed
cargo tabrivet benchmark runs/flowers/best.safetensors examples/iris/validation.csv --batch-size 8 --passes 100
cargo tabrivet predict runs/flowers/best.safetensors examples/iris/test.csv -o runs/flowers/predictions.csv
```

The seventh update is in epoch two. Resume restores the weights, AdamW
moments, shuffle position and validation history. A new experiment needs a
fresh run directory. Press **Ctrl+C** during training to checkpoint at an
update boundary. For [fine-tuning](docs/training.md), start a new run with
`train --from` and a compatible configuration.

Check `peak_rss_mib` after `train`, `resume` or `tune`. For CSV scoring,
`benchmark` reports `timings.peak_rss_mib`. These are whole-process RAM
peaks. Run each comparison in a fresh process.

</details>

## Tune with evidence

For forecasts, [move through five later weeks](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/time-folds.html).
Preview the training, checkpoint selection and evaluation rows, then
fit all five windows. A label must arrive by the first forecast that
uses it. For `time-folds`, `backtest` and `group-folds`, [one CSV
is enough](docs/time-folds.md#preview-five-weeks): use
`data: {train: train.csv}` in your YAML recipe.

```sh
cargo tabrivet time-folds examples/energy/forecast.yaml --time target_time --origin origin_time --test-rows 1008 --selection-rows 1008 --gap 5
cargo tabrivet backtest examples/energy/forecast.yaml --time target_time --origin origin_time --test-rows 1008 --selection-rows 1008 --gap 5 --out-of-fold --run runs/weeks
cargo tabrivet score-folds runs/weeks examples/energy/train.csv --target appliances_wh
cargo xtask score-folds --archive
cargo xtask backtest --archive
cargo xtask time-folds --archive
```

`score-folds` checks the whole CSV against `runs/weeks/report.json`
and scores the 5,040 forecasts starting at data row **7,630**.
[Use `FoldExport` in Rust](examples/backtest.rs) to do the same with
just the source, report and predictions. Both work in inference-only builds.
[Try 15 saved runs without fitting](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/score-folds.html#try-it-without-training).
Rescoring the Expanding forecasts took [5.33 ms wall ↓ and 4.34 MiB peak RSS ↓](benchmarks/README.md#rescore-saved-folds)
at the median of three processes.

Add `--max-train-rows 4032` to the first two commands
to keep four weeks of training. In the [three-seed replay](benchmarks/README.md#five-later-weeks-of-electricity-readings),
native pooled RMSE ↓ rose from **89.80 to 91.57 Wh** with the cap.
The [five-fit command with export](benchmarks/README.md#one-command-for-five-weeks)
matched all 30,240 forecasts. With expanding history, median wall
time ↓ was **1.85 s** and peak RSS ↓ was **13.125 MiB**.

**Can you see the outcomes yet?** Run [`audit-labels`](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/time-folds.html#which-labels-are-missing)
on six fictional orders. Change `--test-start 20` to `21`. The late
delivery on day 20 now counts toward validation. In the
[Olist replay](benchmarks/bench_atlas/README.md#audit-delayed-labels),
only 34 of 165 late deliveries were visible at the cutoff.

```sh
cargo tabrivet audit-labels examples/shipments/clock.csv --origin purchase --available arrival --target late --time-order integer --validation-start 10 --test-start 20
```

[What if we wait four weeks?](benchmarks/bench_atlas/olist-wait-scores.md)
For an earlier set of validation orders, waiting revealed 66 more late
deliveries. Both models improved on the same 9,695 test orders. TabRivet
won all three Route comparisons on average precision, but XGBoost with
the original inputs led overall. [Holding the purchase dates fixed](benchmarks/bench_atlas/olist-controls-scores.md)
showed why Route changed hands: extra training labels lowered XGBoost’s
score while TabRivet’s barely moved.

If customers or participants have multiple rows, [keep each person in
one fold](docs/tuning.md#keep-each-person-together). Preview the five
splits, then train and score all five:

```sh
cargo tabrivet group-folds examples/motion/classifier.yaml --group subject
cargo tabrivet cross-validate examples/motion/classifier.yaml --group subject --equal-groups --run runs/new-people
```

The original validation file selects each checkpoint. Its IDs must be
separate from every training ID. `report.json` scores each held-out
window once (`pooled`) and gives each fold one vote (`equal_fold`).
`--equal-groups` also gives each person one vote (`weighted.pooled`),
using the window counts already in the split plan.
Add `--out-of-fold` to [save each window’s prediction in source order](docs/tuning.md#save-held-out-predictions-in-source-order).
For ranking, [rescore four list lengths in Rust](examples/cross_validate.rs) with
`cargo run --release --example cross_validate`. A top-three list found
a match for [67 of 72 diners](docs/cross-validation.md#rescore-a-shorter-list)
but recovered only 37.9% of their positive ratings on average (seed 42).

On the [same 5,962 phone windows](docs/folds.md), shuffled rows gave
XGBoost lower log loss ↓ (0.11015 vs 0.38875). With whole people held
out, TabRivet had lower loss (0.46293 vs 0.52087) and XGBoost still
had higher accuracy ↑ (83.83% vs 82.35%). [Replay all 60 fits](benchmarks/README.md#five-fold-validation).

With seed 42 the [same predictions score three ways](docs/cross-validation.md#count-windows-or-folds):
log loss ↓ **0.489616** per window, **0.477767** per fold and
**0.493032** per person. Five unweighted Motion fits took a median **1.77 s**
at **12.53 MiB** peak RAM on an Apple M5 Pro. Run
`cargo xtask cross-validation --archive` to [check 45 fits](benchmarks/README.md#grouped-cross-validation)
across Motion, Cars and Restaurants.

Start with [AdamW weight decay](docs/config.md#regularization-and-optimization).
For [early stopping](docs/training.md#how-much-improvement-counts), `patience`
sets how long to wait and `min_delta` sets how much improvement counts.
Compare [selected and completed epochs](docs/tuning.md#compare-stopping-rules).
At `min_delta: 0.01`, [15 restaurant fits used 116 instead of 169 passes](docs/stopping.md)
and held-out NDCG@10 ↑ rose from **0.8210 to 0.8289**. Cars trained
faster too, but NDCG fell. The default remains zero.

Try four rules on [a saved run](examples/README.md#preview-early-stopping) without training:

```sh
cargo tabrivet preview-stopping examples/restaurants/seed-123 --min-delta 0,0.01 --patience 5,0
```

With five epochs of patience, the two margins select epoch 11 of 16
and epoch 1 of 6. With patience disabled, both rules need the missing
17th score. [`StoppingGrid::preview`](src/stopping.rs) reads the log once
and reports `insufficient_history` per rule. For a sequence of losses,
use [`Training::preview_stopping`](src/config/stopping.rs) instead.
On an Apple M5 Pro, [one grid took 8.83 ms instead of 34.40 ms](benchmarks/README.md#stopping-replay)
for four separate commands, with both peaks near 8.5 MiB.

Try dropout or classifier label smoothing to reduce overfitting. Control
updates with global gradient clipping, linear warmup and cosine decay.

**One network or three shared members?** On Car Evaluation, three members
won two seed pairs, but one network had the lower mean validation log loss ↓
(**0.097669** vs **0.099751**). [Try the seed selector](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/tuning.html#compare-one-network-with-three-shared-members)
or preview the [six fits](examples/cars/members.yaml) before training:

```sh
cargo tabrivet tune examples/cars/classifier.yaml --grid examples/cars/members.yaml --dry-run
```

**Check the fit count first.** In [this restaurant grid](examples/restaurants/search.yaml),
`sample: {trials: 4, seed: 2026}` draws four of twelve settings. All three
model seeds run for each setting: 12 fits instead of 36. Preview the
[exact settings in Rust or the CLI](docs/tuning.md#put-a-budget-on-a-search):

```sh
cargo tabrivet tune examples/restaurants/ranking.yaml --grid examples/restaurants/search.yaml --dry-run
```

On an Apple M5 Pro, [four settings cut median wall time from 6.76 to 2.09 s](benchmarks/README.md#budgeted-search).
Peak RAM fell from 11.94 to 11.61 MiB. All three samples missed the best
mean validation NDCG@10 ↑: **0.85567–0.87291** vs **0.87875**.
[Replay the search](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/tuning.html#try-another-budget)
to see why one still picked the same model for serving.

**Split a search across sessions.** Replace `--dry-run` with
`--run runs/diner-stages --max-fits 6`. Later, replace `--max-fits 6`
with `--resume`. [Search recovery](docs/tuning.md#finish-a-search-in-stages)
verifies the six saved models and completes the other six fits before
selecting a winner. In Rust use `Grid::run_with` and `TuningOptions`.
In a [separate six-pair benchmark](benchmarks/README.md#search-recovery),
resuming took **5.22 s** versus **8.15 s** to start over, with identical
models and a slightly higher median peak (**11.64 vs 11.54 MiB**).

**Try two more settings.** Once `runs/diner-stages` is complete,
[extend that sample](docs/tuning.md#grow-a-completed-search) into a new folder:

```sh
cargo tabrivet tune examples/restaurants/ranking.yaml --grid examples/restaurants/search.yaml --trials 6 --extend-from runs/diner-stages --run runs/diner-six
```

This verifies and copies twelve earlier models, then trains six new ones.
The new folder can be used independently. In Rust, call `grid.with_trials(6)?`
and `Grid::extend_from`.

[Extending the search](benchmarks/README.md#search-extension) took **1.72 s**
versus **4.19 s** to retrain, with median peak RAM of **11.88 vs 11.84 MiB**.
If you know you want six trials, one run was faster than two in five of six
pairs. [Compare the winners](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/tuning.html#does-a-better-mean-give-you-a-better-model):
mean validation NDCG@10 ↑ improved, but the seed-42 model scored lower.

You can also [average each candidate’s three scores](docs/ensemble.md#rank-the-mean-score)
before ranking. `ensemble --top-k 1,3,5,10` evaluates complete lists;
`--item venue --top-k 3 -o top3.csv` writes recommendations.
On Restaurants, the combined validation NDCG@10 ↑ was **0.86870**,
above seed 42’s **0.85571**. Test NDCG@10 fell **0.84813 → 0.83739**.
[Follow one venue from fourth to first](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/rank-ensemble.html#follow-a-restaurant)
or run `cargo xtask rank-ensemble --archive` for all three datasets.

For a full search, omit `sample` and give `--run` a fresh directory:

```sh
cargo tabrivet tune examples/cars/classifier.yaml --grid examples/cars/grid.yaml --run runs/grades-grid
```

![Car Evaluation validation log loss: three seeds per setting. Width 32 without dropout had the best mean, 0.0977.](docs/assets/validation-grid.svg)

Log loss penalizes confident mistakes. Lower is better. On Car Evaluation,
10% dropout reduced variation but raised mean loss.
The [grid search](docs/tuning.md) writes `report.json` and a reusable
`selected.yaml`. It compares settings on validation and keeps the first
declared seed of the winning trial.

For regression, [compare Huber loss with squared error](docs/tuning.md#compare-regression-losses).
`training.huber_delta` uses the training target’s standard deviation by
default. If a few large values move that scale, [try the median and
interquartile range](docs/tuning.md#compare-target-scales) with
`schema.target_scaling: robust`. Validation **RMSE ↓** stays in the original units.

Know what a large error means in your own units? Use `training.huber_cutoff`
instead of `huber_delta`. This [six-fit example](docs/tuning.md#keep-the-cutoff-at-one-ring)
holds the cutoff at **one ring** across both target scales:

```sh
cargo tabrivet tune examples/abalone/regression.yaml --grid examples/abalone/ring.yaml --run runs/one-ring
```

In a [stress test on Abalone and Auto MPG](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/robust.html),
squared error won on both original tables. After multiplying every twentieth
training label by ten, Huber cut mean validation RMSE from **4.32 to 2.09
rings** and from **9.29 to 4.09 mpg**. Run `cargo xtask robust --archive`
for per-loss results, XGBoost baselines, response time and peak RAM.

Does [robust target scaling](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/scaling.html)
help? On the altered shells with Huber δ 0.25, validation RMSE ↓ fell
from **2.086 to 2.017 rings**. With squared error it rose from **4.323
to 5.090**. Run `cargo xtask robust --scaling --archive` to compare.
For the [same cutoff in rings or mpg](docs/scaling.md#hold-the-cutoff-at-one-ring),
run `cargo xtask robust --cutoffs --archive`.

For [rare events](docs/decisions.md), `class_weights` changes training.
The `threshold` command changes the alert decision after fitting. Set
the cost of a false alarm and a miss, then apply the saved rule with
`predict --threshold` or `evaluate --threshold`.

To give two rows of the same class different costs, set
`training.weight_column` to a training CSV column. It also works for
regression, quantiles and counts. [Try four bell recordings](docs/row-weights.md):
the weighted prediction moves from **6 to 8 seconds**, but validation
RMSE ↓ rises from **3.00 to 3.61 s**. Why?

```sh
cargo tabrivet check examples/bells/weighted.yaml
```

**Who gets a vote at evaluation?** `evaluate MODEL CSV --weight-column listeners`
gives each listener a vote. For an existing prediction column, try
`cargo run --locked --no-default-features --example weighted_evaluation`.
In [two recordings](examples/bells/README.md#change-who-counts-at-evaluation),
the fixed 8 s prediction scores **3.606 s** RMSE ↓ per take and **2.646 s**
per listener. The 6 s prediction scores **3 s** either way.

```sh
cargo tabrivet score-predictions examples/bells/listeners.csv --target seconds --prediction long --weight-column listeners
```

Use `--classes 2` instead of `--prediction long` for a binary probability
export, or `--probabilities no,yes` for named columns. The Rust SDK offers
`PredictionCsv` for files and `WeightedScores` for a stream of rows.
On Spambase, seed 42 got one more message right than seed 123. Which
won when [both classes counted equally](docs/weighted-evaluation.md#which-seed-wins)?
See [the six timing and RAM comparisons](benchmarks/README.md#weighted-evaluation).

## Choose an objective

**↓ Lower is better** · **↑ Higher is better** · **◎ Check against the target** · [Metric definitions](docs/metrics.md)

| Task | Output | Evaluation |
| --- | --- | --- |
| Regression | A prediction in the target’s original units | RMSE ↓, MAE ↓, R² ↑ |
| [Poisson regression](docs/recipes.md#predict-a-count) | A positive expected count | Mean Poisson deviance ↓, RMSE ↓, MAE ↓ |
| Quantile | A conditional percentile | Pinball loss ↓, coverage ◎ |
| Binary classification | Class and two probabilities | Log loss ↓, accuracy ↑, macro F1 ↑ |
| Multiclass classification | Class and one probability per class | Log loss ↓, accuracy ↑, macro F1 ↑ |
| Ranking | Score per row and optional top-k per group | NDCG@10 ↑, MRR@10 ↑ |

`evaluate --detailed` adds a [classifier report](docs/classification.md)
with a confusion matrix, per-class scores, top-k accuracy, Brier score and confidence bands.
Binary reports also include exact ROC AUC and average precision.
With `evaluate --group-by day_of_week`, [compare each weekday with all contacts](docs/groups.md#one-queue-or-five)
in one scan. `text evaluate` accepts the same option. Add `--group-chart loss.svg`
to see row counts, log loss ↓ and accuracy ↑. [Compare time and peak RAM](docs/groups.md#what-does-grouping-cost)
with `cargo xtask group-costs --archive`. At the [binary sort limit](docs/groups.md#when-does-a-report-need-disk),
`cargo xtask report-speed --archive` compares the same requests across builds.

Run `cargo xtask csv-speed --archive` to [compare the CSV reader on 15 workloads](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/analysis.html#compare-the-same-csv-twice).
On 1,046,226 repeated Bank rows, median time for the overall report fell
from **530.2 to 492.7 ms**. Peak RAM stayed near **14.5 MiB**.

`evaluate --reliability bands.svg` prints the same report and saves a
[confidence vs accuracy chart](docs/classification.md#plot-reliability) in one pass.
Use `predict --top-k 3` for a [ranked list of likely labels](docs/classification.md#shortlist-three-letters).
For independent fits, `ensemble --top-k 3 -o guesses.csv` ranks the mean
probabilities. On Digits, [three guesses covered 768 of 769 validation images](docs/ensemble-review.md#shortlist-three-digits)
and used **68.52% fewer CSV bytes** than the full distribution.
In Rust, [request a shortlist from cached inputs](docs/classification.md#choose-a-shortlist-by-input)
with `top_classes_transformed` for dense rows or `top_classes_sparse` for CSR.
To consume one list at a time, [reuse a CPU class session](docs/class-session.md#reuse-one-list-in-rust).
On 37,053 MSNBC validation visitors, the three-network session made **9 heap
requests** at setup and zero while scoring. Owned lists used **407,583**
requests over the same pass. [Replay all 80 comparisons](benchmarks/README.md#class-shortlist-sessions).

With the [three newsstand models](docs/class-session.md#reuse-one-list-in-rust),
count correct suggestions [one batch at a time](examples/class_batches.rs).
Replace `csr` with `rows` or `dense` to compare the same 37,053 readers.
All three routes kept **32,322 top-three hits**. At 512 readers per
batch, the largest fitted input used **40,968 bytes** in CSR versus
**210,944 bytes** dense, excluding spare capacity and model memory.

```sh
cargo run --locked --release --no-default-features --example class_batches -- runs/newsstand/trial-001 csr 512
```

Need random access to every list? In one CSR batch, [sharing lists
for identical inputs](examples/class_groups.rs) kept all 37,053 results
in **936,584 heap bytes** instead of **2,667,816**. At 32 rows per
batch, the indices cost more than they saved. [Compare all 18 cases](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/row-groups.html#compare-the-batches)
or run `cargo xtask row-groups --archive`.

To [adjust probabilities without changing class order](docs/classification.md#adjust-the-probabilities),
fit `temperature` on separate labeled rows. Use the saved JSON with
`predict --temperature`, `evaluate --temperature` or `benchmark --temperature`.
On 3,010 test letters, mean **log loss ↓** across three seeds fell from
**0.14286 to 0.13957**. Brier score rose slightly on two seeds.
[Try the dial on a misread U](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/confidence.html#try-a-temperature)
or run `cargo xtask confidence --archive` for [timing and RAM studies](benchmarks/README.md#classifier-confidence).

For a ranking model, `evaluate --top-k 1,3,5,10` compares [shortlist lengths](docs/ranking.md#compare-shortlist-lengths)
in one pass. Hit rate ↑ counts queries with a match, precision ↑ measures
how much of each list was relevant, and recall ↑ measures how many of the
relevant items it found. MRR ↑ rewards the first match, MAP ↑ rewards
early matches throughout the list and NDCG ↑ accounts for relevance grades.
Use [`RankingScores` or `RankingCsv`](docs/rank-map.md#rust-sdk) to
apply the same measures to another ranker.

For a range of values or a set of likely classes, use `calibrate` on a
separate labeled split. Pass the saved JSON to `predict --calibration`
and check coverage on fresh data with `evaluate --calibration`.
For [intervals that adapt to the row](docs/calibration.md#vary-the-width-by-row),
pair lower and upper quantile models with `--upper-model`.

Use JSON on standard output for scripts and `metrics.jsonl` for experiment
tracking. Applications can load `best.safetensors` once and use the
[Rust prediction API](docs/predict.md) for single rows, batches or files.
For a smaller deployment, run `cargo build --locked --profile inference --no-default-features` to build
`target/inference/tabrivet`. Enable [optional LibTorch](docs/install.md)
for Apple MPS or compatible CUDA installations.

See the [coverage and gaps](docs/plan.md#coverage-and-gaps) for sample
weights, cross-validation, Parquet and larger
ranking benchmarks.

## What we measured

### Bench Atlas · three engines

**[Explore six passes on GitHub Pages →](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/benchmarks/)**
All 1,362 supervised fits reproduced the original predictions. Choose one of
34 main splits to compare training, prediction, memory and quality across
passes. [What we learned](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/benchmark-progress.html)
explains which savings held up when we alternated the old and new implementations.

[Download all engine results (CSV)](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/benchmarks/tabrivet-main-splits.csv)
· [Chart data (JSON)](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/benchmarks/progress.json)

[![Median peak RAM before and after changes to M5 evaluation, Fashion-MNIST preparation and the HIGGS online classifier](docs/assets/atlas-memory.svg)](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/benchmark-progress.html)

[Pick a dataset, score and seed](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/bench-atlas.html)
or [read the tables](benchmarks/bench_atlas/scores.md). We checked all
50 catalogue entries, with 44 full-data evaluations. On Forest Cover,
test accuracy rose from **85.99% to 90.32%** with numeric ramps, versus
**81.41%** for XGBoost. On Housing, trees still led on RMSE. The
[replay guide](benchmarks/bench_atlas/) covers splits, fit time, request
latency, peak RAM and checks against earlier runtimes. Compare both
[XGBoost serving interfaces](benchmarks/bench_atlas/scores.md#in-place-requests)
before drawing conclusions about latency. [Full pass reports](benchmarks/bench_atlas/cycles/)
track changes in predictions, resource use and failed attempts. Data stays local.

On the same three held-out building geometries, [native ridge regression](benchmarks/bench_atlas/ridge/)
reduced heating RMSE from **5.27 to 3.87** and cooling RMSE from **5.99 to 4.20**
versus the scalar network. The network had lower error on the other six
[regression splits](benchmarks/bench_atlas/ridge/scores.md).
For [classification](benchmarks/bench_atlas/ridge/classification-scores.md),
ridge beat the network and XGBoost on Cancer and HAR. XGBoost led on
Bank and ECG5000. [Fit and score class margins in Rust](benchmarks/bench_atlas/ridge/#classify-a-row).

On [MovieLens 100K](benchmarks/bench_atlas/ratings/scores.md), adding
24 user–movie factors reduced mean test RMSE from **0.95510** for the
scalar network to **0.94383**. All three seeds improved overall, but the
network did better on the 36 ratings for unseen movies.
[Fit and restore a rating model in Rust](benchmarks/bench_atlas/ratings/).

On [12.9 million OTTO sessions](benchmarks/atlas_temporal/successors-scores.md),
filling open slots with likely next products raised weighted Recall@20 from
**0.8671 to 0.9002**. It kept every recent-item hit, but throughput fell from
3.75 to 1.87 million sessions/s. [Try the Rust index](benchmarks/atlas_temporal/#finding-new-products-on-otto).

### Prediction quality · held-out test

Native Rust vs XGBoost 3.4.1 trees. Same input rows, different training
budgets. Each bar shows the **median of three seeds** after validation
selected the best epoch or tree round.

<p align="center">
  <img src="docs/assets/benchmark-bike.svg" alt="Test rentals per hour, TabRivet vs XGBoost: RMSE 71.03 vs 83.63, MAE 49.03 vs 58.24. Lower is better.">
  <img src="docs/assets/benchmark-iris.svg" alt="Test log loss, TabRivet vs XGBoost: binary 0.1440 vs 0.2154, multiclass 0.1400 vs 0.2634. Lower is better.">
</p>

- **Bike Sharing:** On the final 2,168 hours, the average absolute miss
  (MAE) was **49.03 vs 58.24 rentals per hour**. RMSE gives larger misses more weight.
- **Iris:** Both got **28 of 30** test flowers right in each task.
  Log loss distinguishes their probabilities even when accuracy ties.

[Test scores by seed](benchmarks/results/native-quality-2026-12-14.json) · [Splits, budgets and limitations](docs/evaluation.md)

### CPU speed · repeated validation rows

<p align="center">
  <img src="docs/assets/benchmark-latency.svg" alt="Single-row p99 latency in microseconds, TabRivet vs XGBoost: binary Iris 0.292 vs 6.291, multiclass 0.334 vs 10.541, Bike Sharing 1.042 vs 64.875. Lower is better.">
  <img src="docs/assets/benchmark-throughput.svg" alt="At batch 512, million rows per second, TabRivet vs XGBoost: binary Iris 4.473 vs 4.850, multiclass 3.874 vs 1.685, Bike Sharing 1.149 vs 0.129. Higher is better.">
</p>

**p99 ↓** is the time within which 99% of warm calls finish. TabRivet
had lower single-row p99 on all three tasks. **Throughput ↑** counts rows
per second. At 512 rows per call, XGBoost led on binary Iris and TabRivet
led on the other two tasks.

These are medians of nine processes on one Apple M5 Pro CPU thread.
Timings exclude startup, CSV parsing and network traffic.
[Explore all batch sizes and metrics](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/latency.html) · [Timing records](benchmarks/results/native-response-2026-12-13-summary.csv)

### Peak RAM · training and inference

<p align="center">
  <img src="docs/assets/benchmark-fit-ram.svg" alt="Peak training RAM in MiB, TabRivet vs XGBoost: binary Iris 4.52 vs 7.09, multiclass 4.55 vs 8.31, Bike Sharing 13.33 vs 66.30. Lower is better.">
  <img src="docs/assets/benchmark-inference-ram.svg" alt="Peak single-row inference RAM in MiB, TabRivet vs XGBoost: binary Iris 2.45 vs 5.69, multiclass 2.47 vs 6.44, Bike Sharing 4.23 vs 28.72. Lower is better.">
</p>

**Peak RSS ↓** is the most RAM a process occupied at once, including
libraries and buffers. On Bike Sharing, reusing the shuffle buffer cut
TabRivet’s median training peak from **195.20 to 13.33 MiB**. All three
seeds produced identical model contents before and after the change.

Training and inference were separate runs on one Apple M5 Pro thread.
[Measurement details](docs/evaluation.md#peak-ram) · [RAM by batch size](docs/latency.md#peak-ram-by-batch-size)

[Preview a training batch](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/packing.html#watch-one-block)
with `cargo tabrivet check examples/msnbc/next.yaml --preview-batch 1`.
Mixing 131,072 visitors at once, packing reduced median process peak RAM
from **65.17 to 15.32 MiB**. At fixed settings all predictions matched.
The Cars ranker took longer in all six pairs. [See all five workloads](docs/packing.md#process-time-and-peak-ram).

### More native Rust results

| Experiment | Result | Scope |
| --- | --- | --- |
| [Letter Recognition](docs/classification.md#shortlist-three-letters) | Accuracy ↑ 95.85% top-1 · 99.50% top-3 | 3,010 held-out letters, 26 classes |
| [Airfoil Self-Noise](docs/airfoil.md#what-changed-on-test) | Mean test RMSE ↓ **2.27 dB** logged vs 2.46 raw · XGBoost 4.11 vs 3.19 | 309 readings at 21 unseen settings, three seeds; logged won one neural seed |
| [Numeric ramps](benchmarks/README.md#numeric-ramps) | Abalone test RMSE ↓ **2.170 → 2.138 rings** for XGBoost · fit peak **14.50 → 15.80 MiB** | Five ramps for shell weight. No TabRivet ramp cleared the quality rule across three seeds on Airfoil, Abalone or Bank |
| [News Aggregator](docs/news.md#check-july-and-august) | Mean test log loss ↓ **0.444** logistic · 0.556 ReLU · 0.614 XGBoost | 80,508 later headlines across 1,383 stories, three seeds |
| [Same-story search](benchmarks/README.md#same-story-search) | TF-IDF → BM25: test NDCG@10 ↑ **0.5871 → 0.5958** · wall ↓ **801.92 → 766.85 ms** · peak RAM ↓ **22.133 → 21.953 MiB** | Build an index of 64,407 titles, search 16,101 queries and export 160,987 matches, six pairs |
| [Reopen a saved index](benchmarks/README.md#reopen-or-rebuild-a-search-index) | Rebuild → reopen: wall ↓ **83.16 → 18.58 ms** · peak RAM ↓ **21.891 → 10.789 MiB** | Same 64,407 titles, first 64 queries, BM25. Save once: 85.16 ms. All 640 results matched in every pair |
| [Build a lexical index](benchmarks/README.md#building-a-lexical-index) | Heap requests ↓ **156,196 → 132,785** · operation ↓ **139.00 → 132.44 ms** · peak RAM ↓ **22.398 → 22.258 MiB** | Build and save July–August BM25. Paired time change −3.93% missed the 5% speed threshold. Both builds reproduced all 160,987 matches |
| [Search only available titles](benchmarks/README.md#search-only-available-titles) | Exclude → Within: warm ↓ **86.23 → 9.39 µs/query** · p99 ↓ **175.02 → 21.10 µs** · peak RAM ↓ **10.539 → 9.836 MiB** | Same 16,101 queries, 252 available titles. Separately, replacing missing results instead of dropping them raised NDCG@10 ↑ **0.0668 → 0.6486** on 5,516 eligible queries |
| [Frozen text lookup](benchmarks/README.md#frozen-text-lookup) | CSV export ↓ **112.45 → 60.94 ms** · peak RAM ↓ 6.64 → 6.53 MiB | 67,257 June headlines, six paired runs, identical predictions |
| [Sentiment transfer](docs/sentiment.md#check-both-tests) | Mean Yelp log loss ↓ with triples: 0.621 logistic · 0.578 ReLU · **0.491 XGBoost** | 1,227 Amazon and IMDb training sentences, 999 Yelp test sentences, three seeds |
| [AI4I rare events](docs/decisions.md) | Cost ↓ 183 → 63; 13 more failures caught, 10 more false alarms | 1,250 synthetic test rows; a miss costs ten false alarms |
| [Adaptive intervals](docs/calibration.md#vary-the-width-by-row) | Mean width ↓ 6.70 → 5.77 rings · coverage 90.81% → 90.36% | 664 test shells, 90% target |
| [Restaurant ranking](docs/ranking.md#does-re-ranking-help) | NDCG@10 ↑ 0.8479 → 0.8481, nearly tied with input order | 26 eligible test diners; two zero-gain groups skipped |
| [CSV benchmark RAM](docs/latency.md#timing-millions-of-calls) | Peak RAM ↓ 17.61 → 8.11 MiB · p99 0.667 µs both builds | 969,176 single-row calls, same MSNBC model; five-run medians |
| [CSV analysis](docs/analysis.md#speed-and-peak-ram) | 100M rows · 18.05 s · 7.80 MiB peak RSS | Generated data, one Apple M5 Pro thread; three-run medians |
| [Exact target quartiles](docs/scale.md#fit-a-target-scale) | Peak RAM ↓ 15.06 → 11.86 MiB · identical quartiles | 1,048,576 labels, six-run medians in the repeat session |
| [Training and memory charts](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/scale.html) | 100M rows · 86.93 s · 20.34 MiB peak RSS | Generated data, four Apple M5 Pro threads; resumed digests matched |

```sh
cargo xtask verify
cargo xtask compare --task binary
```

Open `runs/compare.*/report.html` for local timings, peak RAM and an archived
XGBoost validation reference. Pass `--xgboost PATH` to fit and time
both models. See the [reproduction guide](benchmarks/README.md).

<details>
<summary><strong>Earlier LibTorch results</strong> · separate trainer and timings</summary>

- **Bike Sharing.** In the [four-model comparison](docs/evaluation.md#earlier-libtorch-results),
  TabRivet and CatBoost had overlapping test RMSE ranges.
- **One billion generated rows.** With eight numeric features and one
  CPU thread, a full epoch took 12 minutes 13 seconds and peaked at
  104.72 MiB of process memory on an Apple M5 Pro. A separate Linux run
  trained on ten million rows in a 256 MiB container. See the [workload,
  recovery checks and limitations](docs/scale.md). Run `cargo xtask replay` to
  try the million-row comparison locally.

- **Inference.** [Historical latency and memory](docs/latency.md#earlier-libtorch-comparison)
  compare the LibTorch, standalone and earlier Rust builds with XGBoost.

</details>

This alpha supports mixed CSV on a single machine. [CPU tests](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/actions/workflows/ci.yml)
cover Linux x86-64, Apple Silicon and Windows x64. We also tested training
and recovery on an Apple GPU. CUDA still needs hardware verification.

## Build with us

`cargo tabrivet --help` lists model commands. `cargo xtask --help` lists repository
tools, including `bike`, `replay`, `proof` and `docs`. Run `cargo xtask check` for
formatting, Clippy and tests. Run `cargo xtask docs` and open `book/index.html`.
The [contribution guide](CONTRIBUTING.md) explains the optional Lean proofs
and device tests.

The code license is still undecided. Dataset credits and terms are
documented in the [dataset notes](examples/README.md).
