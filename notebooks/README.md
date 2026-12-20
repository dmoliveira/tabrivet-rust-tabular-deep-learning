# TabRivet · Rust notebooks

Run a lesson with `cargo notebooks retail` from the checkout. Run all
43 with `cargo notebooks`. Each uses included data, prints settings
and charts, and saves its outputs and SVGs under `runs/lab.*/`.
Cargo uses the repository lockfile. No notebook server is required.

**↓ Lower is better** · **↑ Higher is better** · Compare coverage with its
target. [See the metric guide](../docs/metrics.md) or [benchmark results](../docs/evaluation.md).

| Notebook | Question | Cargo argument |
| --- | --- | --- |
| [01 · Classification](classification.ipynb) | How often does a second guess fix an Iris mistake? | `classification` |
| [02 · Regression](regression.ipynb) | Can we beat a training-mean baseline on newer cars? | `regression` |
| [03 · Counts](counts.ipynb) | Does daily rental error change with the season? | `counts` |
| [04 · Intervals](intervals.ipynb) | Can we keep coverage with narrower intervals? | `intervals` |
| [05 · Ranking](ranking.ipynb) | [Change the weights on 17 pairs](../docs/rank-weighting.md#try-the-same-pairs). Does RankNet beat two baselines for new diners? | `ranking` |
| [06 · Retrieval](retrieval.ipynb) | Which books score highest? Which have similar embeddings? | `retrieval` |
| [07 · Tuning](tuning.ipynb) | Does dropout help? Can one seed change the [member count](../examples/cars/members.yaml) you choose? | `tuning` |
| [08 · Decisions](decisions.ipynb) | What if one missed failure costs ten false alarms? | `decisions` |
| [09 · Online Retail](retail.ipynb) | Do purchase histories and product text beat recommending repeats? | `retail` |
| [10 · Clicks](clicks.ipynb) | Can five clicks beat a transition matrix for next-section suggestions? | `clicks` |
| [11 · Candidates](candidates.ipynb) | Can we rerank 50 products instead of 128 and still find the same purchases? | `candidates` |
| [12 · Hybrid](hybrid.ipynb) | Does combining text and shared buyers help at equal list lengths? | `hybrid` |
| [13 · Microsoft Web](msweb.ipynb) | Does giving each visitor one vote help RankNet find a hidden visit? | `msweb` |
| [14 · Confidence](confidence.ipynb) | Can we improve letter probabilities without changing the first guess? | `confidence` |
| [15 · Links](links.ipynb) | Which product graph finds the most purchases, and which puts them first? | `links` |
| [16 · Repeats](repeats.ipynb) | Can RankNet find more first purchases if we save three slots for new products? | `repeats` |
| [17 · Robust regression](robust.ipynb) | What happens to validation error when 5% of training labels gain a zero? | `robust` |
| [18 · Diversity](diversity.ipynb) | Can we spread similar products apart and still predict purchases? | `diversity` |
| [19 · Similar letters](similar.ipynb) | Which letters move closer when a network learns their shapes? | `similar` |
| [20 · Handwritten digits](digits.ipynb) | Can three neighbors help a network tell a 1 from an 8? | `digits` |
| [21 · Click history](suffix.ipynb) | How much should a single matching path influence the next prediction? | `suffix` |
| [22 · Shuffle blocks](shuffle.ipynb) | How many days should we mix before each update? | `shuffle` |
| [23 · Appliance forecasts](energy.ipynb) | Should we repeat the latest meter reading or average the last six? | `energy` |
| [24 · Phone activities](motion.ipynb) | Can 2.56 seconds of motion distinguish sitting from standing? | `motion` |
| [25 · Spambase](spam.ipynb) | How much spam can you find by reviewing one message in ten? | `spam` |
| [26 · Bank Marketing](bank.ipynb) | How can a classifier get 88.93% right and miss every subscription? | `bank` |
| [27 · Similar shoppers](shoppers.ipynb) | Which purchases move into or out of the top ten when neighbors vote? | `shoppers` |
| [28 · Airfoil noise](airfoil.ipynb) | Which inputs put the sound peak at the measured frequency? | `airfoil` |
| [29 · Headlines](headlines.ipynb) | Does a robot on stage belong in entertainment or technology? | `headlines` |
| [30 · Reviews](reviews.ipynb) | Can a movie review teach us about soup? | `reviews` |
| [31 · Hash buckets](buckets.ipynb) | When do two products look the same? | `buckets` |
| [32 · Ramps](ramps.ipynb) | How far up the ramp is 500 Hz? | `ramps` |
| [33 · Three predictions](ensemble.ipynb) | Is the mean closer to the microphone reading? | `ensemble` |
| [34 · Bookmarks](bookmarks.ipynb) | Which list finds [both matches](../docs/rank-map.md) early? | `bookmarks` |
| [35 · Listeners](listeners.ipynb) | How does [counting each listener](../docs/weighted-evaluation.md) change the better prediction? | `listeners` |
| [36 · Bus stops](stops.ipynb) | Should you [pool the trips or average the stops](../docs/cross-validation.md)? | `stops` |
| [37 · Harbor](harbor.ipynb) | Which [lighthouse headline](../docs/story-search.md) comes first, and does it stay first after reopening the index? | `harbor` |
| [38 · Petals](petals.ipynb) | Can [three members sharing one network](../docs/shared-ensemble.md) correct a mistake on flower 13? | `petals` |
| [39 · Trolley](trolley.ipynb) | Does [searching only eligible products](../docs/dense-filter.md) leave room for a lunch bag? | `trolley` |
| [40 · Spool](spool.ipynb) | Why does a doormat [with no shared words](../docs/inverted-cosine.md#follow-one-word) make the top 50? | `spool` |
| [41 · Kettle](kettle.ipynb) | Which readings were [available at 15:30](../docs/time-folds.md#move-the-clock) to pick a model for 16:30? | `kettle` |
| [42 · Snap](snap.ipynb) | How can [two fewer first-time matches](../docs/buyer-bm25.md#follow-shopper-2738) reach twelve more buyers? | `snap` |
| [43 · Prism](prism.ipynb) | How can [two competing digits](../docs/shared-temperature.md#can-the-first-two-guesses-both-gain-probability) both gain probability? | `prism` |

## Read the output

```sh
cargo notebooks --output runs/my-lessons
```

Choose a **new** directory, or omit `--output` for an automatic name.
The full run creates one subfolder per lesson plus `lessons.csv`,
`time.svg` and `ram.svg`. Open the CSV to compare numbers of fitted
models, charts, seconds and peak RAM. If any peak is unavailable its
CSV cells stay blank and the runner skips the RAM plot.

The Cargo runner uses a fresh process per lesson. `lesson.json` records
elapsed seconds after compilation and that process’s peak resident RAM
in bytes and MiB. The lab timer includes CSV work, training, evaluation and
output files. A timer next to a model covers just that operation. See
[example runtimes and memory](../docs/notebooks.md#time-and-memory).

In [Classification](classification.ipynb), open `reliability.svg`.
The only wrong first guess was 82% confident. Its band has just one flower.
Check the counts before deciding how much a gap tells you.

The [regression lesson](regression.ipynb) starts with a [correlation heatmap](../docs/analysis.md).
Weight and horsepower rise together. Step 5 shows how a car with missing
horsepower becomes [17 network inputs](../docs/predict.md#export-and-reuse-network-inputs).
In step 8, compare `shuffle = 5`
and `shuffle = 9` on `shuffles.svg`. `shuffles.csv` saves the RMSE for
all three experiments in each of ten rounds.

In [Counts](counts.ipynb), open `calendar.svg`. Although all months are
familiar, their shares changed by **83.18% total variation**. Compare that
with `quarters.svg` to distinguish changes in the inputs from prediction
errors.

In [Ranking](ranking.ipynb), set `last_score` to `1.0` in step 3 to move
the last venue to the front. Compare the weights in `shares.svg`. The
six fits in step 4 produce `weighting.svg`. Open `ranking.svg` to compare
the selected model with two baselines on test diners.

In [Retrieval](retrieval.ipynb), open `candidates.svg` and compare book
formats before ranking. Step 6 writes `formats.csv` for three batches and
four choices of `min_frequency`. [Try the interactive comparison](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/analysis.html#what-does-pooling-hide).

![Shopping history becomes a sparse matrix and a product shortlist](../docs/assets/retail.webp)

For a validation-only retail run use `cargo playbook --only retail`.
Open `retail/ranking/shuffles.json` to see how much the fixed ranker
relies on product text and shared buyers, separately and together.
The [notebook](retail.ipynb) also scores the final two months with a fixed
recipe, compares four shortlist lengths, writes unlabeled candidates and
times batches of 128 items.

In [Similar shoppers](shoppers.ipynb), try `shopper = 1512`,
`product = 53` and `k = 8` in step 2. Inspect `votes.svg`, then compare
`base.csv` with `vote200.csv`. Both files keep all 128 ranks so you can
[follow a product past rank ten](../docs/shoppers.md#follow-the-purchase).

In [Airfoil noise](airfoil.ipynb), `rmse.svg` compares weighting each
reading equally with weighting each wind tunnel setting equally. Change
`sweep` from `15` to `12` in step 5. Check the first band in `sweep.svg`
against [the interactive curves](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/airfoil.html#follow-a-sweep).

In [Headlines](headlines.ipynb), 12 invented examples teach two classifiers
which words go with which topic. `validation.svg` compares their probabilities
on four more examples. Edit `headline` in step 5 and rerun that cell, or
[switch words on and off](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/headlines.html#rewrite-the-headline)
in the browser. The Cargo runner exports all 64 combinations to `headlines.json`
after measuring the lesson.

In [Reviews](reviews.ipynb), train two logistic models on the same 32
invented product and movie reviews. Open `dinner.svg` and compare the
soups. In step 5, remove `slow` from a review and check the change in
both probabilities. [Edit all six reviews](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/reviews.html#try-a-review)
in the browser. The Cargo runner saves 80 combinations in `reviews.json`
after timing the lesson.

In [Hash buckets](buckets.ipynb), create a chronological table of earlier
purchases. In step 3, change `sizes` to `[256, 512, 1024]`. At which
width do shopper 203’s two keys first separate? Compare `products.svg`
with `loss.svg` and `bytes.svg`. [Try the three training seeds](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/hash-buckets.html#follow-two-products)
to see whether the order of the two products changes.

In [Ramps](ramps.ipynb), train three networks on 64 wind-tunnel sweeps.
In step 4, change `i` from `4` to `3` and rerun that cell. Which channel
changes when the microphone reading moves from 500 to 400 Hz? Compare
`rmse.svg` with the [three-seed study](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/piecewise.html).

In [Three predictions](ensemble.ipynb), change `row` from `1` to `17`
and then `171` in step 3. Read `reading.svg`. When does averaging make
a miss larger? Check `validation.svg` for the result across 307 readings.
Try `batch = 32` in step 5 and [compare loading costs](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/ensemble.html#keep-the-models-or-reload-them).

In [Listeners](listeners.ipynb), change `audience` from `3.` to `2.`
and then `1.` in step 2. When do the two predictions tie? Compare
`bell.svg` with `mail.svg`. Why do seeds 42 and 123 swap places
when every class gets one vote?

In [Bus stops](stops.ipynb), change `hill` to `1.` in step 2. Check
`sign.svg` before comparing the two trained models in `bus.svg`.
Steps 5 and 6 hold out whole people. Compare the three losses in
`motion.svg` with the [five individual folds](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/cross-validation.html#count-windows-or-folds).

In [Harbor](harbor.ipynb), compare the order in `bm25.svg` and
`tfidf.svg`. In step 5, change `Ferry` to `Harbor lighthouse`.
Which two titles survive after you hide rows 0 and 2? Step 8 checks that
both indexes reproduce their original CSVs. The runner counts **zero
fits**: you built two indexes without training a model.

In [Petals](petals.ipynb), check the average of the three probabilities
for each species. Change `row` to `13` in step 5. Open `flower.svg`,
then compare `loss.svg` with `bytes.svg`. The native CPU lesson fits
three independent networks and one shared network. The first independent
fit doubles as the single-network baseline.

In [Trolley](trolley.ipynb), switch `places` to `4` in step 4. Does
the cake stand make both lists? [Compare its shared words](../docs/csr-cosine.md#which-words-put-the-bag-ahead)
with those for the lunch bag. In `shortlists.csv`, rank 29 is the
first refill. Count rows with `bought_later = true` at ranks 29–50 for each index,
then compare all buyers in `recall.svg`. See `index.svg` for logical
index bytes and `lesson.json` for process peak RAM. In step 7, share
one assortment across all 3,351 shoppers. Compare every ID and score
from a [reusable CSR session](../docs/csr-cosine.md#stream-a-group-of-shoppers)
with the dense batch.

In [Spool](spool.ipynb), find `cakestand` in `visits.csv`. Which
earlier word reached both products? Change `rank` to `15` and `16`
in step 5. Compare the word contributions with each cosine in
`scores.csv`. Step 6 checks all **167,415** Float32 recommendations
against a row scan. `zeros.svg` counts the places awarded to products
with no shared words. Compare `space.svg` with the [caller budgets](../docs/inverted-cosine.md#budget-the-shared-index-and-each-caller)
for the larger catalog.

In [Kettle](kettle.ipynb), set `gap = 5` in step 2. Why does that
one extra row make a forecast possible? In step 6, change `offset`
from `394` to `0`, then `6`. Check the clocks and `last_wh` against
`forecasts.csv`. Compare `rmse.svg` with `mae.svg`, then choose
**Fold 0** and seed **42** in the [weekly comparison](../docs/time-folds.md#move-the-clock).
Switch to the mean of three seeds. Which history now has lower RMSE?

In [Snap](snap.ipynb), set `slots` to 4, then 5 in step 3. Rerun steps
3–6 for each choice. Compare `ranks.csv` with shopper 2738 in `buyers.csv`.
Open `depths.csv` at `k = 10`. Why do `hits.svg` and `reach.svg` favor
different graphs at that cutoff? Choose **128 products**, **All** and
**First-time** in [the explorer](../docs/buyer-bm25.md#who-gets-a-match)
to check all 50 cutoffs. The lesson reads only `events.csv` and fits
no network. `cargo notebooks snap --check` compares both lists and
the first-time and repeat counts with the manual’s archived results.

In [Prism](prism.ipynb), separate epoch selection from calibration.
Fit three members in one network, then adjust their mean probabilities.
Check the log loss ↓ on `loss.svg`. In `penalties.csv`, filter for
`rank > 1` and `scaled_loss < raw_loss`. Which three mistakes got
cheaper? Start at row 679, then change `example` in step 6 to inspect
the other two in `digit.svg`. Compare with the [hosted predictions](../docs/shared-temperature.md#try-the-same-guess-twice)
or [replay your own model](#prism-replay).

In [Clicks](clicks.ipynb), calculate a visitor’s behavior counts,
fit a 17-section network and compare it with the last-section rule.
In step 6, try `batch = 8192` and check `inputs.svg`. Step 7 uses
[nine stored values per visitor](../docs/sparse-inputs.md) to make
suggestions and extract 32 learned features. Change `visitor` to `2`
and inspect `channels.csv`. Toggle `reuse` to score the vectors or run
the hidden layers twice. In step 8, set `reader = 6` to [compare vector
lengths](../docs/embedding-reuse.md#keep-the-original-vector). Open `vectors.csv`
for the first ten learned vectors and their neighbors.
Run `cargo playbook --only msnbc` for two more rules and results split
by whether the visitor changed sections.

In [Candidates](candidates.ipynb), search the 128-product catalog with
sparse matrices and rerank directly in memory. Change `pool_size` in
step 2. Compare `elapsed.svg` with `comparison.csv` for runtime, rows
scored, buyers matched, recall, NDCG and MRR at ten. Keep products missed
by search in the denominator. Step 8 prints a `cargo xtask rerank` command
to [compare CSV, direct and sparse scoring](../docs/candidates.md#time-the-ranking-step)
on your fitted model. [Try retrieval on 2,877 products](../docs/candidates.md#compare-speed-and-ram).

In [Hybrid](hybrid.ipynb), change the two vote weights in step 1.
Compare recall across three windows in `windows.svg`. Check equal
list lengths in `matched.svg`, then see how RankNet changes the first
ten in `display.svg`. Step 8 times repeat searches in `reuse.svg` and
step 9 checks streamed scores. Step 10 uses a session to recommend
products to shoppers outside the buyer graph. Compare [the two sources](../docs/hybrid.md),
[one and four threads](../docs/indexing.md) or [a single request](../docs/requests.md)
in fresh processes for timings and peak RAM.

In [Microsoft Web](msweb.ipynb), try `alternatives = 7` in step 4 instead
of 31. Compare training time and NDCG@10 ↑ on the same 989,271 validation
candidates. `rules.svg` shows why reversing a pair changes confidence.
`changes.svg` counts visitors where only one method succeeded.
In step 10 change `signal` from `"text"` to `"cosine"` or `"text + cosine"`.
`shuffles.svg` plots changes in NDCG@10 ↑ for ten rounds. Open
`shuffles.csv` for all 30 changes and the resulting scores.
[Why did shuffling text help?](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/msweb.html#when-a-shuffle-helps)

Step 11 fits a second network on the same rows, swapping one input
for [peer votes](../docs/peer-votes.md). Change `top` from `10` to `1`
and rerun just the chart cell. The peer rule finds more visits than
the original network at ten slots, but which puts more hits first?
Open `peer-votes.csv` for the four NDCG scores and the networks’
gained and lost hits at each cutoff.

In [Confidence](confidence.ipynb), fit a temperature on 2,963 calibration
letters. Compare test log loss, Brier score and calibration error in
`comparison.csv`. Start with `band.svg`, then compare all the bands in
`before.svg` and `after.svg`. Step 6 checks every class rank in batches
of 256. Change `example` in step 7 to inspect another letter without
refitting the network.

In [Links](links.ipynb), compare `recall.svg` with `early.svg` for two
graphs and five link limits. In step 7, change `choice` from `50` to
`5`, then `20`. Rerun just that cell to compare each pair of pools
with the same RankNet. Open `display-20.csv` for NDCG@10 ↑ and the
number of products shown. [Try both catalog sizes](../docs/graph-sweep.md).

In [Repeats](repeats.ipynb), compare three candidate pools in `pools.svg`.
Change `every` in step 6 from `3` to `2` or `5` and rerun steps 6–8.
Compare `order-3.svg` (NDCG@10 ↑) with `new-3.svg` (first-time hits@10 ↑).
Open `shelf-3.csv` for repeat hits, recall, buyers and catalog coverage.
The [interactive comparison](../docs/repeats.md#let-ranknet-fill-the-shelf)
includes all ten intervals.

In [Robust regression](robust.ipynb), open `limits.svg` to see what δ
means in rings under [two target scales](../docs/scaling.md).
Compare `means.svg` with the per-seed `scores.csv`.
Set `compare` to `0.5` or `1.0` in step 6 to redraw the paired chart
without training again. For [Auto MPG](../docs/robust.md#why-did-the-cars-improve),
start a fresh folder and change `dataset` from `"abalone"` to `"mpg"`.
Repeat with `TargetScaling::Robust` in step 1. Does the same loss win?
Set `fixed_cutoff = true` before fitting to use [cutoffs in rings or
mpg](../docs/scaling.md#hold-the-cutoff-at-one-ring). Step 3 then plots
the fitted δ for a fixed cutoff. `scores.csv` records both units.

In [Diversity](diversity.ipynb), set `penalty` to `0`, `8` and `32` in
step 4. [Follow one clock](../docs/diversity.md#move-the-red-clock).
In step 6, switch `by_text` to `false` to measure the same lists by their
buyers. Compare both overlap charts with `ndcg.svg` and `discovery.svg`.
The 12 rows of `diversity.csv` include the first shopper’s product IDs.

In [Similar letters](similar.ipynb), change `example` from `9` to `12`
and `k` from `5` to `1` in step 6. [Compare the two first choices](../docs/letter-neighbors.md#follow-a-letter)
with the network’s prediction. To time single-threaded search, rerun
from step 2 with `threads = 1` in step 3. The neighbor IDs and scores
in `examples.csv` should stay the same. In step 8, compare [the closest
four rows](../docs/compact-index.md#when-two-letters-swap). Why does
changing `voters` from `3` to `4` make the two predictions agree?

In [Handwritten digits](digits.ipynb), step 6 shows the ink counts of a
validation digit and three nearby training examples. Try `example = 337`
and compare it with `205`. In step 2 change the vote `weight` from `0.5`
to `0.25`. Which guess changes? [Try the slider](../docs/digit-votes.md#follow-a-digit)
or inspect `network.csv` and `matches.csv` in the printed evidence folder.

In [Click history](suffix.ipynb), [follow visitor 91](../docs/suffix.md#follow-five-clicks).
Set `depth = 1` in step 6 and run to the end. Compare the `Switch` rows
of `validation.csv` with the defaults. At `weight = 0.25`, does log loss ↓
improve even when fewer first guesses are correct? Try `weight = 0.5`.

In [Appliance forecasts](energy.ipynb), [advance the clock](../docs/energy.md#follow-a-reading)
from validation row `1011` to `1017`. Use `predictions.csv` to check
both forecasts. In step 5, raise `spike_wh` to `300` and compare
`scores.csv` for all six methods. Which misses affect RMSE ↓ the most?

In [Phone activities](motion.ipynb), set `stride = 4` in step 1. Which
of the four summaries changes? In step 5, switch `focus` from `4` to `3`.
Then [inspect the six probabilities](../docs/motion.md#follow-a-window)
for rows `173` and `0`. Both show person 7 standing.

In [Spambase](spam.ipynb), change `review_percent` to `20` in step 4.
Compare `budgets.svg` with the [review slider](../docs/spam.md#choose-a-review-budget).
How many extra messages would you read to find half the spam?

In [Bank Marketing](bank.ipynb), change `parts` from `3` to `2` in step 3.
Compare the expected and recorded counts in each half. Then [follow the
calls](../docs/bank.md#follow-the-calls) into the next period.

## Prism replay

The saved `shared.yaml` uses absolute paths to the local training and
selection files. Keep `digits/best.safetensors` and `temperature.json`
together to [serve the calibrated model](../docs/classification.md#adjust-a-shared-classifier).
Try this from the repository root with a new output folder:

```sh
cargo notebooks prism --check --output runs/prism
cargo tabrivet check runs/prism/shared.yaml
cargo tabrivet predict runs/prism/digits/best.safetensors examples/digits/test.csv \
  --batch-size 512 --top-k 10 --temperature runs/prism/temperature.json \
  -o runs/prism/replay.csv
```

Compare `replay.csv` with `scaled.csv`. The notebook check verifies
both split hashes, the temperature adjustment and penalty on every
test row, and the five seed 42 examples in the manual. It allows
small differences in fitted probabilities across CPUs.

## Work cell by cell

Use a Jupyter-compatible editor with the [Evcxr Rust kernel](https://github.com/evcxr/evcxr/tree/main/evcxr_jupyter).
For Evcxr 0.23.0 use Rust 1.98 or newer:

```sh
cargo install --locked evcxr_jupyter --version 0.23.0
evcxr_jupyter --install
```

Open an `.ipynb` from this folder, choose **Rust**, and set the kernel's
working directory to `notebooks/`. The first cell compiles the local
library from `..` and can take a few minutes. Run the cells in order.
Rerun the output-folder cell before repeating a fit or writing a CSV.
The local [lab helpers](lab/src/lib.rs) display SVGs with text alternatives.
Interactive dependencies resolve separately from the Cargo lockfile.
Kernel RAM includes earlier cells and loaded code. Use Cargo to compare
lessons in isolation.

## Edit a lesson

The [Rust sources](src/) are the canonical lessons. A paragraph of `//`
comments becomes Markdown. Separate cells with a blank line. Format with
`cargo fmt --all`, then run `cargo notebooks --write` to regenerate the
clean notebooks. This replaces edits in the `.ipynb` files. CI runs
`cargo notebooks --check` to compare each notebook and execute the
compiled lessons. See [data credits and split rules](../examples/README.md).

End a chart cell with a statement such as `lab::bars(...)?;`.
If you need a local scope, compute the values in a block and call
`lab::bars` afterwards, as in [Trolley step 6](src/trolley.rs).
Evcxr displays a final block’s value, even `()`, which can replace
the chart’s plain-text alternative. The generator checks for a final
semicolon in code cells with literal `.svg` filenames.
