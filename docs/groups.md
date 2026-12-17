# Where does the classifier miss?

The [restaurant classifier](reviews.md) got **five of six** reviews right.
All four reviews about a dish were easy. When the writer mentioned both
food and service, the model got **one of two** right. Which number would
you use to describe it?

<img class="tr-cover" src="assets/groups.webp" width="1200" height="400" alt="A brass sorter sends postcards from a single belt into three trays by stamp color.">

Use `--group-by` to score the same predictions overall and within each
group. Try [six reviews](#six-reviews), [two missed flowers](#two-missed-flowers),
[five weekdays](#one-queue-or-five) or [17 news sections](#follow-one-visitor).
Run from the checkout. Choose new output paths each time.

## Six reviews

Run the training line once. If you have `runs/soup.safetensors` from
the [quickstart](quickstart.md), go straight to evaluation.

```sh
cargo tabrivet text train examples/reviews/triples.yaml -o runs/soup.safetensors
{{#include ../design/start.txt:groups}}
```

`grouped.csv` adds a `focus` column to the six invented examples in
`new.csv`. The classifier reads **only the text**. `label` supplies the
answer, and `focus` tells us which errors to count together.

```csv
{{#include ../examples/reviews/grouped.csv}}
```

<figure class="tr-heatmap">
<a href="assets/groups-focus.svg"><img src="assets/groups-focus.svg" width="766" height="226" alt="Four dish reviews: log loss 0.03442, accuracy 100%. Two mixed reviews: log loss 0.60471, accuracy 50%."></a>
<figcaption>Shorter bars mean lower log loss ↓. Higher accuracy ↑ means more correct labels. Open the chart at full size.</figcaption>
</figure>

The last review praises the service but calls the dumplings awful.
The model gives **65.16%** to `positive`. That leaves just **34.84%**
for the correct answer, `negative`. [Log loss](metrics.md#class-labels-and-probabilities)
penalizes putting little probability on the answer.

- **One vote per review:** `overall.log_loss` is **0.22452**. Four
  `dish` reviews and two `mixed` reviews count equally as individual rows.
- **One vote per topic:** `mean_group_log_loss` is **0.31957**.
  Average the two group losses: `(0.03442 + 0.60471) / 2`. Each topic
  now carries half the weight.

These six sentences illustrate the calculation. To check performance
on new writing, collect more labeled reviews from each topic.

## Two missed flowers

The [shared Iris model](ensemble.md#train-three-members-together) got
**28 of 30** validation flowers right. Which two did it miss? Open
`runs/petals/widths.svg` from the [quickstart](quickstart.md#compare-three-predictions-from-one-fit)
or run these commands with the native CPU build:

```sh
cargo tabrivet train examples/iris/shared.yaml --run runs/petals
cargo tabrivet evaluate runs/petals/best.safetensors examples/iris/validation.csv \
  --group-by petal_width --group-chart runs/petals/widths.svg
```

<figure class="tr-heatmap">
<a href="assets/groups-petals.svg"><img src="assets/groups-petals.svg" width="766" height="526" loading="lazy" alt="Iris validation by petal width in cm. At 1.5, two of three were correct. At 1.6, the only flower was wrong. All ten other groups had 100% accuracy."></a>
<figcaption>Log loss ↓ was 0.13886 per flower and 0.21403 per width. Open the chart to read all 12 widths.</figcaption>
</figure>

- **1.5 cm:** the first guess was versicolor for all three flowers.
  [Flower 13](shared-ensemble.md#try-two-flowers) was virginica. The mean
  probability for that species was **27.13%**.
- **1.6 cm:** flower 4 was the only example. The model chose virginica
  and gave the correct species, versicolor, **17.88%**. This one mistake
  contributes **1/30** of the weight in the per-flower average but
  **1/12** in the per-width average.

Look at `overall.top_k_accuracy`. The correct species was in the first
two guesses **30 times**. The model uses petal width as an input. This
breakdown describes the same validation flowers used to pick the epoch.
One flower tells us little about future predictions at that width.

The [Rust example](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/shared.rs)
checks the grouped report against the individual mean probabilities
with `push_probabilities_f64`. Use `--reliability runs/petals/bands.svg`
in place of `--group-chart runs/petals/widths.svg` to plot the combined
model’s confidence against accuracy.

## One queue or five?

The [Bank Marketing](bank.md) model assigns a score to each contact.
Imagine you can review 10% of the contacts. Do you make one list, or
reserve 10% of the places within each weekday?

```sh
cargo tabrivet train examples/bank/classifier.yaml --run runs/weekdays
cargo tabrivet evaluate runs/weekdays/best.safetensors examples/bank/validation.csv \
  --group-by day_of_week --review-percent 10,25,50 \
  --group-chart runs/weekdays/loss.svg
```

<div class="tr-response" data-weekday-queues role="group" aria-label="Compare one shared review queue with five weekday queues" hidden>
<template><!--
{{#include ../design/group-queues.json}}
--></template>
</div>

At **10%**, one list finds **107** subscriptions in **823** places.
Five separate lists find **109** in **821** places. Each weekday has
its own cutoff, and each budget rounds down separately. The five lists
aren’t a breakdown of the first list.

At **50%**, the result reverses. The single list finds **496**.
The weekday lists find **486 or 487**. Look at Thursday: two contacts
tie for the last place and one subscribed. A fair draw gives **144.5**
expected subscriptions on Thursday and **486.5** across the five days.
For combined precision, divide that total by **4,118** places.
For combined recall, divide by **912** subscribers.

<figure class="tr-heatmap">
<a href="assets/groups-bank.svg"><img src="assets/groups-bank.svg" width="766" height="316" loading="lazy" alt="Among 8,238 validation contacts, log loss was lowest on Friday at 0.27274 and highest on Thursday at 0.45043. The pooled loss was 0.36827."></a>
<figcaption>The model predicted “no” for every contact. Thursday had 298 subscribers in 2,125 contacts; Friday had 138 in 1,808.</figcaption>
</figure>

`day_of_week` is extra information in this CSV. The model did not use
it as an input. The groups describe these past contacts. They cannot
tell us what would happen if a call moved to a different day.

## Follow one visitor

A group can also be a model input. In [MSNBC](clicks.md), `lag1` is
the section a visitor opened at click five. The model predicts click six.

```sh
cargo tabrivet train examples/msnbc/next.yaml --run runs/visitors
cargo tabrivet evaluate runs/visitors/best.safetensors examples/msnbc/test.csv \
  --group-by lag1 --group-chart runs/visitors/sections.svg
```

Find `"group": "15"` (`bbs`) in the JSON. Of **99** visitors there,
**89** stayed. The model always guessed `bbs` first. It got **89.90%**
accuracy but only **20% balanced accuracy**: it recognized one of the
five next sections that actually occurred. Its first **three** guesses
covered **96 of 99** answers.

On this reused test split, seed 42 gives **1.10646** log loss per visitor
and **1.17109** per section. Both describe the same model. To change the
training objective too, [compare the two training recipes](sections.md).

## Read the report

`evaluate --group-by COLUMN` returns the fields below. `text evaluate`
puts them under `scores` next to the usual file, vocabulary and runtime
details. Both commands include [detailed classifier scores](classification.md).

| Field | What to read |
| --- | --- |
| `overall` | All rows together. Each score uses its usual denominator. |
| `groups` | One `{group, scores}` per observed ID. Look up the ID by name. |
| `mean_group_log_loss` | Mean of the group losses, giving each group one vote. Lower is better. |

**Missing labels.** Every group keeps the full class list. Macro F1
counts an absent, never-predicted class as zero. Balanced accuracy
averages recall over present classes. Undefined precision and recall
are `null`. Binary ROC AUC needs both labels. Average precision needs
at least one positive.

**Review budgets.** Use `--review-percent` with increasing whole
percentages from 1 to 100 for a binary classifier. In the two `mixed`
reviews, 25% gives zero places, so precision is `null`. Equal scores
across groups stay tied in the overall queue.

**Charts.** Choose one new file: `--group-chart` compares groups,
`--reliability` plots overall confidence and accuracy, and
`--review-chart` plots overall precision and recall. You can combine
grouping with `--temperature` for a single tabular network or a
[shared classifier](classification.md#adjust-a-shared-classifier).
Evaluate on data separate from calibration.
Run `--threshold`, `--calibration` and ranking cutoffs separately.

**IDs.** Rows may arrive in any order. Each ID must be 1–256 UTF-8
bytes with no control characters or surrounding whitespace. Case,
leading zeros and Unicode spelling matter. IDs sort as text:
`"01"`, `"1"`, `"10"`, `"2"`. Group by a column other than the target.
For text, choose a column distinct from both text and label. To keep
the same person out of training and validation, [split by ID](folds.md)
before fitting.

## Use Rust

Print a short table from either saved model:

```sh
cargo run --locked --no-default-features --example grouped_scores -- \
  runs/weekdays/best.safetensors examples/bank/validation.csv day_of_week
cargo run --locked --no-default-features --example grouped_scores -- \
  --text runs/soup.safetensors examples/reviews/grouped.csv focus
```

The [example](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/grouped_scores.rs)
passes `&[]` to skip review budgets. Pass `&[10, 25, 50]` to include
them for a binary model. The batch size limits how many rows are
scored together.

```rust,ignore
{{#include ../examples/grouped_scores.rs:evaluate}}
```

`report.loss_svg()?` returns the chart as a string.
`report.save_loss(path)?` writes a new file. `report.table()?` prints
IDs in full, including those abbreviated in the chart.

### Bring your own predictions

```rust
use tabrivet::GroupedClassificationScores;

let mut scores = GroupedClassificationScores::new(2)?.with_review(&[50])?;
scores.push_probabilities("shop", 1, &[0.2, 0.8])?;
scores.push_probabilities("app", 0, &[0.2, 0.8])?;
let report = scores.finish()?;
assert_eq!(report.overall.roc_auc, Some(0.5));
assert_eq!(report.groups[0].group, "app");
assert_eq!(report.groups[0].scores.roc_auc, None);
```

Choose `push_probabilities`, `push_probabilities_f64` or `push_logits`
for the entire stream.
Supply a zero-based label and follow the [class order and input rules](classification.md#score-another-classifier).
`Predictor` ranks binary logits directly for one network. A shared or
[independent ensemble](ensemble-review.md#where-did-20-places-go) ranks
mean class-1 probabilities in `f64`. The text predictor scores
exported probabilities, including rows with no recognized words.

**Memory.** One scan updates both reports. The limit is 1,024 groups
and **1,048,576** confusion cells in total:
`(groups + 1) × classes²`. With 256 classes, up to 15 groups fit.
Binary scores share one **8 MiB** sort buffer across all groups. The
model, batches, IDs and reports use additional memory. [Check the
temporary space needed](#when-does-a-report-need-disk) for your input.

## What does grouping cost?

In the first version with groups, adding the five weekday reports took
about **half a millisecond** on **8,238 Bank contacts**. We also
repeated those rows 128 times to cross
the binary sort limit. That run measures disk and memory costs. It
contains no new contacts.

<div class="tr-figures">
<img src="assets/benchmark-groups-wall.svg" alt="Wall time ↓ on 1,054,464 rows. Previous CLI 548.60 ms, overall 557.91 ms, overall plus weekdays 581.26 ms.">
<img src="assets/benchmark-groups-ram.svg" alt="Peak RAM ↓ on the same rows. Previous CLI 14.41 MiB, overall 14.52 MiB, overall plus weekdays 14.62 MiB.">
</div>

**Overall** asks for one detailed report. **Grouped** asks for that
same report plus each group. Both read the CSV once. Time includes
starting the process, loading the model, scoring, sorting binary
predictions, printing the JSON and exiting. Peak RAM covers the whole
process. Smaller is better for both.

{{#include ../design/group-costs.md}}

Each column shows a median from six runs. For **Δ**, subtract overall
from grouped in each round first. The six-review example is so short
that the 0.016 ms difference tells us little about scoring speed.

<details>
<summary>Did overall evaluation get slower?</summary>

On the repeated file, yes. Overall scoring took longer in **six of six**
pairs than in the previous CLI. The paired increase was **12.305 ms**.
On [Motion](motion.md) and the six reviews, four of six pairs got faster.
Here the arrows go from the previous CLI to the newer one, **without
grouping** on either side.

{{#include ../design/group-control.md}}

One CPU thread on an Apple M5 Pro, macOS 26.4.1, Rust 1.100.1. Each
round ran the previous CLI, overall and grouped once, in a different
order. We excluded the warm-ups. Other work on the machine can affect
small differences.

</details>

Replay with `cargo xtask group-costs --archive`.
[See the recipes, commands and individual runs](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/tree/main/benchmarks#cost-of-a-group-breakdown).

## When does a report need disk?

Detailed binary reports sort scores for ROC AUC, average precision
and review. These three measures share one sort. Multiclass reports
and ordinary summary scores skip it.

| Binary report | Bytes per key | Rows in 8 MiB | Temporary disk during merges, up to |
| --- | ---: | ---: | ---: |
| Single tabular network, text or `f32` inputs, with or without groups | 8 | 1,048,576 | 16 bytes/row |
| Either ensemble or `f64` probabilities, overall only | 8 | 1,048,576 | 16 bytes/row |
| Either ensemble or `f64` probabilities, grouped | 16 | 524,288 | 32 bytes/row |

The first row **beyond** the limit makes TabRivet sort the buffered
scores and write them to a temporary file. The buffer is then free
for more scores. Keeping a group ID alongside an `f64` probability
requires the wider key. No probability is rounded to fit.

In a [check on 1,050,000 repeated messages](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/shared-ensemble.md#check-detailed-classifier-reports),
the shared model used **19.60 MiB** of peak RAM overall and **20.05 MiB**
with 81 groups (medians of four processes). Both gave the same overall
scores, even where the queue ended halfway through a tie.

Try multiplying the **8,238** contacts from the single Bank network by
127 and by 128. Which file needs the extra step?

| Copies | Contacts scored | Where the scores go |
| ---: | ---: | --- |
| 127 | 1,046,226 | All in memory |
| 128 | 1,054,464 | One sorted file and 5,888 scores in memory |

**Before → after** below compares the first build with groups against
two changes together. Binary scoring now keeps just the numbers it
needs for each row. With one sorted file from the Bank model, TabRivet
reads up to 8,192 scores at a time and merges them directly with the scores left
in memory. Equal scores stay together, even across reads and weekdays.

<div class="tr-figures">
<img src="assets/benchmark-report-time.svg" loading="lazy" alt="Median wall time ↓. With one sorted file, overall went from 548.16 to 537.82 ms and grouped from 580.95 to 564.56 ms.">
<img src="assets/benchmark-report-ram.svg" loading="lazy" alt="Peak RAM ↓ stayed close to 14.5 MiB with or without a sorted file. All values follow.">
</div>

With one sorted file, the overall report was faster in **six of six**
pairs. The median saving was **9.733 ms**. Asking for weekdays too
saved **17.132 ms** compared with the same request in the earlier
build. The model, contact order, review budgets and all scores matched.

<details>
<summary>All six inputs · time and peak RAM</summary>

{{#include ../design/report-speed.md}}

**Δ** is the median of the six paired changes, after minus before.
A negative value means less time or memory. Small files gave mixed
results. For example, on MSNBC the overall report took 0.269 ms longer
per pair at the median, while the grouped report saved 0.675 ms.

</details>

<details>
<summary>What happened when we tried the changes separately?</summary>

Each comparison here starts from the same later build, just before
we changed the report code. A **block read** only runs when there’s
a sorted file. The in-memory rows show how much timing can vary even
when the changed code never runs.

{{#include ../design/report-stages.md}}

The single change with the most consistent gains was binary scoring.
Block reads alone gave mixed results. We kept both changes after the
combination saved time in 22 of 24 pairs on these two large files.

</details>

<details>
<summary>Did we recover the time lost when grouping first shipped?</summary>

Yes on Bank × 128. In a separate follow-up we ran the CLI from before
grouping and the revised one side by side. Both produced just the
overall report. It went from **550.910 to 536.278 ms**, faster in all
six pairs. The median paired change was **−12.088 ms**. Peak RAM rose
by **0.078 MiB** per pair at the median.

{{#include ../design/report-history.md}}

The follow-up also ran the grouped request in each round. On this
file, asking for weekdays now added **29.570 ms** at the median.
All three requests used the same model. These comparisons come from
the same rounds, so we don’t have to subtract times from different runs.

</details>

```sh
cargo xtask report-speed --archive
```

[Read the plan and replay the comparisons](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/tree/main/benchmarks#binary-report-speed).

In a later comparison we changed how both reports read CSV fields.
[Inspect each round](analysis.md#compare-the-same-csv-twice) or run
`cargo xtask csv-speed --archive`. On Bank × 128, reusing the record’s
UTF-8 check saved **41.283 ms** per grouped report at the paired median.
