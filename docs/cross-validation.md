# How should five folds count?

A busy bus stop has eight trips. A quiet one has just one. A sign
predicts the wait at both stops. **Should the quiet stop count for
one ninth of the score, or half?**

<img class="tr-cover" src="assets/cross-validation.webp" width="1200" height="400" alt="A red bus climbs from a busy market stop toward one person waiting under a yellow umbrella. A bridge crosses the river behind them.">

## Nine trips, two stops

The sign always says **4 minutes**. At Market, the bus arrives in 3 or
5 minutes. At Hill, it arrives in 11. In this [invented CSV](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/stops/train.csv)
we know all nine errors before we train anything.

| Stop | Trips | Error on each trip | Weight per trip for equal stops |
| --- | ---: | ---: | ---: |
| Market | 8 | 1 min | 1/8 |
| Hill | 1 | 7 min | 1 |

**RMSE ↓** squares the errors, averages them and takes a square root.
Lower is better. Try setting the Hill error to **1 minute**. Then put
it back at 7 and reduce Market to one trip. Which two scores agree now?

<div class="tr-response tr-paired" data-stops role="group" aria-label="Change the trip count and Hill error to compare three ways of averaging" hidden>
<template><!--
{{#include ../examples/stops/train.csv}}
--></template>
</div>

| Question | Calculation | RMSE ↓ |
| --- | --- | ---: |
| How large is the error across trips? | √((8 × 1² + 7²) / 9) | 2.517 min |
| What is the average of the two stop scores? | (1 + 7) / 2 | 4.000 min |
| How large is the error if stops have equal weight? | √((1² + 7²) / 2) | 5.000 min |

At one trip per stop, the first and last answers are both **5**.
The middle answer stays at **4** because it averages two *finished*
RMSEs. Switch to **MAE ↓** to remove the squaring and square root.
The two ways of counting stops equally now agree for any trip count.

From the repository root, score the sign twice and run
[lesson 36](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/stops.ipynb):

```sh
{{#include ../design/start.txt:stops}}
```

The second command, `score-predictions … --equal-groups stop`, counts
the trips at each stop. It gives the same **5 minutes** as using the
prepared `share` column. [Try this with another library’s predictions](weighted-evaluation.md#give-each-group-one-vote).

## Predict at a new stop

Replace the sign with a model. We want to know how it does at a stop
it has never seen. **Grouped cross-validation** keeps all trips from
one stop together. Each turn holds out a different group of rows, called
a *fold*. Each trip receives one prediction from a model trained elsewhere.

```sh
cargo tabrivet cross-validate examples/stops/wait.yaml --group stop --folds 2 --equal-groups --run runs/stops
```

<details>
<summary>See the complete recipe and the two rows that choose the checkpoint</summary>

```yaml
{{#include ../examples/stops/wait.yaml}}
```

```csv
{{#include ../examples/stops/selection.csv}}
```

</details>

Both models see only `rain` as input. A third stop, **Bridge**, provides
the validation rows that select an epoch. Neither held-out stop gets to
choose the model that will predict its wait.

| Fold | Train on | Choose epoch on | Score on | RMSE ↓ |
| ---: | --- | --- | --- | ---: |
| 0 | Hill · 1 trip | Bridge · epoch 1 | Market · 8 trips | 6.937 min |
| 1 | Market · 8 trips | Bridge · epoch 12 | Hill · 1 trip | 6.660 min |

Read `runs/stops/report.json`. The three questions above correspond to:

- **`pooled.rmse` = 6.907 min**. Pool the nine squared errors, then
  take one square root.
- **`equal_fold.rmse` = 6.799 min**. Average the two RMSEs. Each
  fold happens to contain just one stop.
- **`weighted.pooled.rmse` = 6.800 min**. Each stop has one unit of
  total weight. `--equal-groups` uses the stop counts from the split.
  Here `--weight-column share` gives the same answer.

The sign wins all three comparisons. The first model learned from a
single rainy trip with an 11-minute wait. That same trip is the entire
second holdout, so its target has no variation: the second fold’s R²
and the mean of the fold R² values are both `null`.

## Count windows or folds

For a larger example, classify [six activities from phone motion](motion.md).
Each of 17 people supplied hundreds of windows. Neighboring windows
can share sensor readings, so keep [each person together](folds.md).
Split only `train.csv`. Four **other** people in `validation.csv`
select the checkpoint for each of the five fits.

```sh
cargo tabrivet group-folds examples/motion/classifier.yaml --group subject
cargo tabrivet cross-validate examples/motion/classifier.yaml --group subject --equal-groups --run runs/new-people
```

Start with **Motion, seed 42, log loss ↓**. Folds 2 and 4 have the
most windows. Their losses, **0.657780** and **0.546334**, are both
above the pooled loss. Together they account for **45.8%** of the
windows but only **40%** of the fold mean.

<div class="tr-response tr-paired" data-cv role="group" aria-label="Inspect held-out scores, group sizes and checkpoint selection for all 45 fits" hidden>
<template><!--
{{#include ../design/cv-view.json}}
--></template>
</div>

The number beside each fold is the count of windows, car queries or
diners. Choose **Inspect fold** to compare the selection and held-out
scores for one checkpoint.

| Motion · seed 42 | What counts equally? | Log loss ↓ |
| --- | --- | ---: |
| `pooled` | 5,962 windows | 0.489616 |
| `equal_fold` | 5 folds | 0.477767 |
| `weighted.pooled` | 17 people | 0.493032 |

**One fold is not one person.** Folds contain three or four people.
`--equal-groups` assigns each window weight `1 / windows_for_this_person`.
It reuses the counts from the split plan. Step 5 of the notebook
shows the arithmetic by writing those same weights to a `share` column.
Step 6 reloads each selected model, computes a [separate log loss per person](groups.md)
and checks that their average matches the weighted result. All five
model digests match the unweighted run. The score changed because the
question changed.

## Compare three training seeds

Keep the same five folds, vary only the training seed (42, 7, 123),
then average **scores** across seeds. Δ is fold mean minus pooled,
calculated before rounding. The three recipes use the bundled
[UCI data and splits](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/README.md).

{{#include ../design/cv-means.md}}

For **macro F1 ↑**, the pooled score uses global counts for each class.
Even weighting the five F1 scores by fold size generally cannot recover it.
For **ranking**, each eligible query gets a vote, regardless of how many
rows it contains. Cars has 32 queries of 36 options. Restaurants has
72 diners with 610 ratings. Every held-out query had positive gain.
To see what happens when a small validation gain no longer resets
patience, [compare early stopping on these exact folds](stopping.md).

<div class="tr-figures">
<img src="assets/benchmark-cv-ndcg.svg" alt="NDCG at ten. Giving folds equal weight lowers the Cars score by 0.000792 and raises the Restaurants score by 0.000419.">
<img src="assets/benchmark-cv-mrr.svg" alt="Reciprocal rank at ten. The fold mean is slightly lower for Cars and slightly higher for Restaurants.">
</div>

Try **Cars, seed 123, MRR@10 ↑**. In fold 2 one of six queries finds
its first match in second place. That miss costs `0.5 / 32` in the
pooled score and `0.5 / 6 / 5` in the fold mean.

<details>
<summary>Compare the three seeds separately</summary>

{{#include ../design/cv-seeds.md}}

</details>

<details>
<summary>Inspect all 45 checkpoints, selection scores and held-out scores</summary>

Best / run shows the selected epoch and total epochs completed.
The last two columns are NDCG@10 ↑ for Cars and Restaurants and
log loss ↓ for Motion. Selection always uses the original validation file.

{{#include ../design/cv-fits.md}}

</details>

## Compare with XGBoost

On the same held-out people, **TabRivet assigned better probabilities**
by log loss ↓. **XGBoost predicted more activities correctly** and
scored higher on macro F1 ↑. Both conclusions hold for either summary.

<div class="tr-figures">
<img src="assets/benchmark-cv-loss.svg" alt="Lower log loss is better. TabRivet leads XGBoost under both averaging rules.">
<img src="assets/benchmark-cv-f1.svg" alt="Higher macro F1 is better. XGBoost leads TabRivet under both averaging rules.">
</div>

{{#include ../design/cv-paired.md}}

Both sides use the [earlier paired exports](folds.md#compare-the-same-windows),
including the same row normalization and probability floor. The new
Rust command reproduced all 15 selected Motion model digests, 17,886
predicted classes and 107,316 probabilities exactly. The official test
set stayed closed. The folds share training data, so these five scores
are not five independent experiments.

## Time and peak RAM

One command fits five models sequentially. In the original comparison
without extra weights, the median Motion run took
**1.77 seconds** and the median peak was **12.53 MiB**. Each median
uses three fresh processes on an Apple M5 Pro, one CPU thread per fit.
Wall time includes splitting, fitting, checkpoint writes, scoring,
reporting and process exit.

<div class="tr-figures">
<img src="assets/benchmark-cv-wall.svg" alt="Median wall time for five fits. Restaurants took 1,227.7 ms, Motion 1,766.2 and Cars 1,777.5.">
<img src="assets/benchmark-cv-ram.svg" alt="Peak RAM through exit ranged from 11.281 MiB for Restaurants to 12.531 MiB for Motion.">
</div>

{{#include ../design/cv-costs.md}}

**Split bytes are disk space.** Five `train.csv` and `outer.csv` pairs
hold about five copies of the source. The separate selection snapshot,
checkpoints and model files also need space. Both time and RAM here
describe TabRivet only.

<details>
<summary>See all nine runs, including the first start</summary>

The CLI records its own time and peak RSS just before writing the
report. The supervisor measures through exit. The first Cars command
took 373.43 ms longer outside than inside the CLI.

{{#include ../design/cv-processes.md}}

</details>

## Give each person one vote

Use `--equal-groups` when one person can supply many more windows than
another. A participant with 300 windows gets weight `1/300` on each.
The 17 people together have weight 17. All windows still contribute to
the ordinary `pooled` score.

With seed 42, giving people equal weight **raises** TabRivet’s log loss
from 0.489616 to 0.493032. For seeds 7 and 123 it **lowers** the loss.
Across all three seeds, TabRivet still has lower loss and XGBoost has
higher accuracy and macro F1.

<div class="tr-figures">
<img src="assets/benchmark-cv-people-loss.svg" alt="Mean log loss per window and per person. TabRivet 0.46293 and 0.46195, XGBoost 0.52087 and 0.51031. Lower is better.">
<img src="assets/benchmark-cv-people-f1.svg" alt="Macro F1 from pooled weighted counts is higher for both models than the mean of 17 individual F1 scores.">
</div>

**When do we calculate F1?** For `weighted.pooled.macro_f1`, give
each person one vote, combine their weighted class counts and calculate
F1 for each of the six activities. Average those six numbers. The last
column below instead calculates a complete macro F1 for each person
first. The two answers differ because F1 divides by a count that varies
from person to person.

{{#include ../design/cv-people.md}}

### Can we skip the extra CSV?

The command with `--equal-groups` reads the original 2,453,542-byte
training file. The `--weight-column share` command uses the
2,581,548-byte copy from lesson 36. Across five pairs of split files,
skipping the column saves **640,060 bytes**.

<div class="tr-figures">
<img src="assets/benchmark-cv-people-time.svg" alt="Median wall time for five fits with a prepared weight column and with automatic group weights. Lower is better.">
<img src="assets/benchmark-cv-people-ram.svg" alt="Median process peak RAM through exit with explicit and automatic weights. Lower is better.">
</div>

{{#include ../design/cv-people-cost.md}}

Each column shows the median of six commands. Δ is the median of the
six **paired** differences, automatic minus explicit. `CLI ms` ends
before the final report. The explicit CSV was ready before timing began.
Automatic weighting was faster in three of six pairs. Its paired peak
RAM was **0.102 MiB higher**. The benefit here is a smaller input and
one less preparation step. [Replay all 14 commands](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#equal-weight-per-person),
including the two warm-ups.

## Rescore a shorter list

Suppose the app has room for **three restaurants**. How many diners
see at least one place they rated positively? How many of their
positive ratings do we recover?

```sh
cargo tabrivet cross-validate examples/restaurants/ranking.yaml --out-of-fold --run runs/shortlist
cargo tabrivet score-folds runs/shortlist examples/restaurants/train.csv --target rating --top-k 1,3,5,10
```

With seed 42, three places give **67 of 72 diners** at least one
match. That’s a **93.1% hit rate**. But the list recovers only **37.9%**
of a diner’s positive ratings on average. Showing up to ten places
reaches all 72 diners and lifts recall to **96.5%**. We’re ranking the
places each diner rated, not searching the entire restaurant catalog.

The first command saves one score per rating. Every diner’s scores
come from a model trained without that diner. The second command
[checks both CSVs and each fold](tuning.md#save-held-out-predictions-in-source-order)
against `report.json` and reads `diner` as the query column. Change
`--top-k` and rerun just that line. Or use Rust with the same files:

```rust
let saved = tabrivet::FoldExport::open("runs/shortlist")?;
let result = saved.score_ranking("examples/restaurants/train.csv", "rating", &[3])?;
let top = &result.report.at_k[0];
println!("Top 3 · recall ↑ {:.1}%", 100. * top.recall);
```

`FoldExport` works without the `train` feature.
[Try the published restaurant run](score-folds.md#try-it-without-training)
with just the two saved files and the training CSV. For predictions
from another ranker use [`score-ranking` or `RankingCsv`](rank-map.md).

<div class="tr-figures">
<img src="assets/benchmark-cv-export-map.svg" alt="Mean average precision for four list lengths. Restaurants drops from 0.801 at one to 0.783 at three, then rises to 0.843 at ten. Higher is better.">
<img src="assets/benchmark-cv-export-recall.svg" alt="Mean recall increases with list length. At ten it reaches 0.806 for Cars and 0.965 for Restaurants. Higher is better.">
</div>

Here are the means over seeds 42, 7 and 123. **Recall** counts how
much of the full set of matches appears in the list. [**MAP**](rank-map.md)
also cares how early each match appears. Its denominator grows with
the list length until it reaches the number of matches, so MAP can
fall even as recall rises. **MRR** counts only the first match.
**NDCG** gives more credit to higher grades. Higher is better for all four.

{{#include ../design/cv-export-scores.md}}

### How much does one CSV cost?

The nine distinct files matched all **23,172 rows** reconstructed from
the earlier 45 individual prediction files, byte for byte. The exporter
stores the raw outputs in one temporary file while scoring. Motion has
six outputs per row, so it needs `5,962 × 6 × 4 = 143,088` temporary
bytes. The final CSV includes all six probabilities and the predicted
class. The last three columns show **CSV bytes by training seed**.

{{#include ../design/cv-export-files.md}}

<div class="tr-figures">
<img src="assets/benchmark-cv-export-time.svg" alt="Median wall time for five fits with and without a prediction CSV. The paired change ranged from 67 ms faster on Motion to 25 ms slower on Restaurants. Lower is better.">
<img src="assets/benchmark-cv-export-ram.svg" alt="Median peak RAM through exit with export was 11.555 MiB for Cars, 11.508 for Restaurants and 12.977 for Motion. Lower is better.">
</div>

Each pair runs the same five fits twice. One run also writes the CSV.
Across six pairs per dataset, the median extra wall time was **13 ms**
for Cars and **25 ms** for Restaurants. Motion finished **67 ms sooner**
with export. The times include training and checkpoint writes, so they
cannot tell us how long the CSV writer alone takes.

<details>
<summary>Time and peak RAM for each dataset</summary>

{{#include ../design/cv-export-costs.md}}

Each arm shows its own median. Δ is the median of the six differences
within pairs, with CSV minus report only. `CLI ms` includes the export
but ends before writing `report.json`. The other measurements include
process exit. [Replay the 42 commands and nine rescoring checks](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#source-ordered-predictions).

</details>

## Rust SDK and replay

```rust
use tabrivet::{Config, FoldOptions};

let recipe = Config::load("examples/stops/wait.yaml".as_ref())?;
let options = FoldOptions {
    group: Some("stop"),
    folds: 2,
    ..Default::default()
};
let report = options.run_equal_groups(&recipe, "runs/bus-sdk".as_ref(), None)?;
println!("Per trip: {:.3}", report.pooled.score());
println!("Mean of folds: {:.3}", report.equal_fold.score());
if let Some(weighted) = &report.weighted {
    println!("Equal stop weights: {:.3}", weighted.pooled.metrics.score());
}
```

Use a fresh output directory. [Add `--out-of-fold`](tuning.md#save-held-out-predictions-in-source-order)
to save the predictions in trip order, including Hill at row 4.
For [ranking](ranking.md), the recipe
supplies the query column. To run the [restaurant SDK example](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/cross_validate.rs)
and verify the archived predictions offline:

```sh
cargo run --locked --release --example cross_validate
cargo xtask cross-validation --archive
cargo xtask cross-validation --archive --json
cargo xtask equal-groups --archive
cargo xtask out-of-fold --archive
```

See [report fields and constraints](tuning.md#read-a-cross-validation-report),
[the protocol](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/cross-validation-protocol.md)
and [how to reproduce the measurements](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#grouped-cross-validation).
If the results guide a recipe change, reserve a separate test set to
evaluate the final model.
