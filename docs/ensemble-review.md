# Combine three spam scores

You can read **87 of 875 messages**. One classifier finds 86 spam
messages. Averaging three classifiers also finds 86. Did they choose
the same messages?

<img class="tr-cover" src="assets/ensemble-review.webp" width="1200" height="400" alt="Three birds carry envelopes to a single brass inbox beside three empty pigeonholes.">

**They agree on 82 of the 87.** Five messages leave the list and five
others enter. All ten are spam. To see how the lists differ, look at
the scores on either side of the last place.

## Find the last message

Run from the checkout with a new `runs/inbox` folder. The first command
fits [one recipe](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/spam/classifier.yaml)
with seeds **42, 7 and 123**. The second evaluates their mean on
[Spambase validation](spam.md#what-counts-as-a-message). If you ran
the quickstart, open `runs/inbox/budgets.svg` instead.

```sh
{{#include ../design/start.txt:inbox}}
```

For each message, average the three probabilities of spam. Sort all
messages by that number, highest first. Use the labels only to count
how much spam you found. At 10%, round **87.5 down to 87**.

| Place | Validation row | Mean probability of spam | Read it? |
| ---: | ---: | ---: | --- |
| 87 | 563 | 0.9991754620487056 | Yes |
| 88 | 500 | 0.9991714073076223 | No |

Both display as **0.9992** at four decimal places. They are different
scores. Row 500 made the list with seed 42 alone. For a real tie,
look at rows 505 and 506: both scored `0.9999611531910392`. Both fit.
Count rows from 1, skipping the header.

To check the numbers, repeat the second command with the same three
`--model` arguments. Replace `--group-by` and `--review-chart` and
their values with `-o runs/inbox/mean.csv`. The export keeps the
original row order. Sort on `probability_1` at full precision.

| Validation measure | Seed 42 | Mean |
| --- | ---: | ---: |
| Correct classifications ↑ | 830 / 875 | 832 / 875 |
| Log loss ↓ | 0.155052 | 0.151343 |
| Precision at 10% ↑ | 86 / 87 | 86 / 87 |
| Recall at 10% ↑ | 86 / 333 | 86 / 333 |

Classification compares the two probabilities **within each message**.
Review compares the spam probabilities **across messages**. The mean
improved classification and log loss without improving recall at 10%.

## Where did 20 places go?

Keep the three models and the same 875 rows. Compare one list with
a separate list for every distinct value of `word_freq_make`, the
percentage of words in a message that are “make”. This input gives
us **81 groups** of very different sizes.

<div class="tr-response" data-mail-queues data-review-view role="group" aria-label="Compare one inbox with 81 separate review queues on validation messages" hidden>
<template><!--
{{#include ../design/ensemble-queues.json}}
--></template>
</div>

| At 10% | Messages | Spam | One list: found / read | Separate: found / read |
| --- | ---: | ---: | ---: | ---: |
| `0` | 678 | 216 | 32 / 32 | 66 / 67 |
| Other 80 groups | 197 | 117 | 54 / 55 | No reviews |
| **All** | **875** | **333** | **86 / 87** | **66 / 67** |

With one list, **55** places go to messages outside group `0`. With
separate lists, every one of those 80 groups has fewer than ten rows.
Rounding 10% down gives each of them **zero** places. Only group `0`
gets any: `floor(678 × 0.10) = 67`. The two policies change both
**who gets reviewed** and **how many reviews you do**.

You can lose at most one place each time you split a list in two.
For example, 10% of 15 messages gives one place, but splitting them
into lists of 7 and 8 gives none. With 81 lists you can lose at most
[80 places](contributing.md#what-lean-checks). That limit says
nothing about which messages make the cut.

Try **Find half** with each policy. The first whole percentage to
reach half of the 333 spam messages is **20%** with one list (173 in
175 reviews) or **24%** with separate lists (169 in 174). Compare
[five weekday lists](groups.md#one-queue-or-five) for a case where
separate lists find more positives with fewer places.

<figure class="tr-heatmap">
<a href="assets/ensemble-review.svg"><img src="assets/ensemble-review.svg" width="748" height="550" loading="lazy" alt="One list. Precision and recall at 10% are 98.85% and 25.83%. At 20% they are 98.86% and 51.95%."></a>
<figcaption>The CLI chart shows the pooled list. The JSON also contains all 81 group reports.</figcaption>
</figure>

## Read the report

`ensemble` puts scores under `metrics`. Keep the model paths in order
and use one of the following options on a labeled CSV.

| Add to `ensemble` | Where to look |
| --- | --- |
| `--detailed` | `metrics.confusion_matrix`, `per_class`, `top_k_accuracy` and [confidence bins](classification.md#plot-reliability) |
| `--review-percent 10,20` | `metrics.review.budgets` for a binary classifier |
| `--group-by word_freq_make` | `metrics.overall`, `metrics.groups` and `metrics.mean_group_log_loss` |
| `--group-by word_freq_make --review-percent 10,20` | `metrics.overall.review` for the pooled list; `metrics.groups[i].scores.review` for each separate list |

Use **one new SVG path** per call. `--review-chart` defaults to 1, 5,
10, 20, 50 and 100%. Like `--reliability`, it plots the overall report.
With `--group-by`, use `--group-chart` instead to compare group scores.
These options request the detailed report automatically. `evaluate_seconds`
includes saving any chart. `-o` is a separate prediction export.

Group IDs preserve CSV spelling. The target cannot be a group. A group
with no places has `null` precision. For combined precision, sum expected
hits and divide by the total places. When a tie crosses a cutoff,
`min_positives` and `max_positives` bound the count and `expected_positives`
averages over fair tie orders.

## Try a second guess

For [handwritten digits](digit-votes.md), the question changes. Which
two **classes** should you show for each image?

```sh
cargo tabrivet tune examples/digits/classifier.yaml --grid examples/ensemble.yaml --run runs/numbers
cargo tabrivet ensemble examples/digits/validation.csv \
  --model runs/numbers/trial-001/seed-42/best.safetensors \
  --model runs/numbers/trial-001/seed-7/best.safetensors \
  --model runs/numbers/trial-001/seed-123/best.safetensors --detailed
```

Find `metrics.top_k_accuracy`. The mean gets **759 / 769** validation
images right on the first try. The best two guesses cover **767 / 769**.
For image 64, the first guess is **7** (87.23%) and the second is
**3** (12.71%). It was a **3**.

Use `--group-by p33` to compare the 17 ink counts in one block of the
image. The report includes every class cutoff. To save the guesses, pick
one length and replace `--detailed` with `--top-k K -o FILE`.

## Shortlist three digits

What did a third guess buy us? **One more correct digit on the list.**
Choose image **414** and change the list length from two to three. Then
try image **34**. How many guesses does it take to include its label?

<div class="tr-response" data-digit-shortlist role="group" aria-label="Explore the first image and all ten first-choice mistakes on Digits validation" hidden>
<template><!--
{{#include ../design/digit-shortlist.json}}
--></template>
</div>

<figure class="tr-shortlist">
<figcaption>Validation image 414 · three independent fits · true digit 8</figcaption>
<ol>
<li><strong>6</strong><span>First guess</span>75.12%</li>
<li><strong>5</strong><span>Second guess</span>19.60%</li>
<li class="correct"><strong>8</strong><span>Correct · rank 3</span>4.03%</li>
</ol>
</figure>

On image 414 the three models picked **6, 5 and 6** first. Each also
assigned some probability to **8**. We average each digit’s probability
across the three models, then rank the means. The first two probabilities
stay the same when we add **8** in third place. The other seven digits
still hold **1.24%** between them.

```sh
cargo tabrivet ensemble examples/digits/validation.csv \
  --model runs/numbers/trial-001/seed-42/best.safetensors \
  --model runs/numbers/trial-001/seed-7/best.safetensors \
  --model runs/numbers/trial-001/seed-123/best.safetensors \
  --top-k 3 -o runs/numbers/top3.csv
```

Reuse the [three fits above](#try-a-second-guess). The new CSV keeps
input order. Read `class_rank_1,probability_rank_1`, then the pairs at
ranks 2 and 3. Labels are optional. Add `--stream` to keep one model in
memory at a time. To rank **items per group**, use
[`--item` with a ranker](ensemble.md#rank-the-mean-score), a regression
model or a binary classifier.

The top three covered **768 of 769** validation images and took
**52,743 bytes**, down **68.52%** from the full **167,543-byte** file.
At ten ranks, the paired columns use *more* space: they repeat each
class ID on every row. To get all probabilities in class order, omit
`--top-k`. Shorter output still requires all three networks to run.

<details>
<summary>All ten list lengths · validation hits and file sizes</summary>

{{#include ../design/digit-shortlist.md}}

Each hit means the correct digit appears somewhere in the list.
Image 34 is the last to enter, at rank 5. These rows helped select
the models. [Check performance on different writers](ensemble.md#did-the-mean-pass)
before drawing conclusions about new images.

The [file-size check](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#ranked-digit-exports)
uses the 769 original images once and includes CSV headers. The
[timings below](#did-fewer-allocations-make-scoring-faster) cover
summaries and full exports.

</details>

### Inspect an image in Rust

```sh
cargo run --locked --no-default-features --example digit_shortlist -- runs/numbers/trial-001 414
```

The [example](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/digit_shortlist.rs)
checks the column order and reads the 64 pixel counts. Change `414` to
another row, counting from 1 after the header.

```rust,ignore
{{#include ../examples/digit_shortlist.rs:shortlist}}
```

```text
1. Digit 6: 75.12%
2. Digit 5: 19.60%
3. Digit 8: 4.03%
Validation image 414 · true digit 8
Top 1: 759 / 769
Top 2: 767 / 769
Top 3: 768 / 769
```

For batches use `models.top_classes_batch(&rows, 3)?`. If you have
already transformed the rows with one member, reuse its
[dense or sparse inputs](classification.md#choose-a-shortlist-by-input).
For a file use `models.top_classes_csv(input, output, 512, 3)?`.
To process lists as they arrive, [borrow one at a time](class-session.md#reuse-one-list-in-rust).

## Score the mean in Rust

Reuse the trial from the inbox example:

```sh
cargo run --locked --no-default-features --example ensemble_review -- runs/inbox/trial-001
```

```text
One queue: review 87, expect 86.00 spam messages
81 queues: review 67, expect 66.00 spam messages
```

The [full example](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/ensemble_review.rs)
uses `anyhow::{Context, Result}`, `std::path::Path` and
`tabrivet::{ClassificationReport, Ensemble}`.

```rust,ignore
{{#include ../examples/ensemble_review.rs:review}}
```

For the overall report alone, call `models.classification_report(csv, 512)?`
or `models.classification_report_with_review(csv, 512, &[10, 20])?`.
Use `&[]` to skip the review budgets in a grouped report.

- The ensemble averages **each class probability** in `f64` in member
  order. Smaller class IDs win exact ties. With one member, class order
  follows its original logits, even if two probabilities round to a tie.
- Binary ROC AUC, average precision and review use the decoded class-1
  probability, even for one member. Only log loss floors the true-class
  probability at `1e-15`. A single `Predictor` can distinguish logits
  that decode to the same probability.
- Reports read the CSV once. Binary reports use [one 8 MiB sort buffer](groups.md#when-does-a-report-need-disk)
  across all groups. Above 524,288 grouped rows or 1,048,576 ungrouped
  rows, the sort uses temporary files. Multiclass reports skip that sort.

## What does a batch cost?

For three loaded models, the classifier encodes each input once and
runs all three networks. A reusable buffer holds the sums for the batch.
For **512 rows and ten classes**, the sums take `512 × 10 × 8` bytes,
or **40 KiB**, even for a one-class shortlist. A single member needs no
sums. Inputs, weights, logits, reports and the operating system need
more memory.

Lower `--batch-size` to shrink the batch. `--stream` keeps one model’s
weights at a time and reopens and verifies every file for every batch.
It still needs the sums. [Compare loading with reloading](ensemble.md#keep-the-models-or-reload-them).

## Did fewer allocations make scoring faster?

**No clear speedup.** On 24,608 Digits rows the new scorer made
**99.26% fewer heap requests**. Yet it finished sooner in only four
of six rounds. Both versions still ran all three networks.

We compared two versions of `ensemble` on the **same files and models**.
**Before** built a probability vector for every member and row.
**Reuse** writes into the same buffers across batches. The two versions
gave identical summaries and byte-for-byte identical CSVs.

| Digits · three models in memory · summary | Before | Reuse |
| --- | ---: | ---: |
| Heap requests ↓ | 74,516 | 549 |
| Bytes allocated over the call ↓ | 12,820,321 | 4,593,121 |
| Peak RAM ↓ | 5.484 MiB | 5.320 MiB |
| Scoring time ↓ | 198.085 ms | 181.096 ms |

**Why did allocated bytes fall by 7.85 MiB when peak RAM was under
6 MiB?** Total bytes count each allocation, even if you immediately
free the memory and use it again. Peak RAM measures how much memory
the process held at once. The median reduction within pairs was
**160 KiB**. We counted allocations in separate runs to keep the
counters out of the timing and RAM measurements.

<div class="tr-figures">
<img src="assets/benchmark-ensemble-csv-requests.svg" loading="lazy" alt="Heap requests ↓. For each summary and export of 32 copies, Reuse made fewer than 600 requests. Before made more than 74,000.">
<img src="assets/benchmark-ensemble-csv-bytes.svg" loading="lazy" alt="Allocated MiB ↓. For summaries, Spambase fell from 5.644 to 1.806 MiB and Digits from 12.226 to 4.380 MiB.">
</div>

### Compare the same round

Try **Digits ×32 · Summary**. Switch from the medians to
**round 1**. Reuse took about **14 ms longer**. In **round 4** it took
about **48 ms less**. The workloads ran on a shared computer. Comparing
each pair first gives a median change of **−0.271 ms**. Subtracting
the two medians in the table would suggest a much larger saving.

<div class="tr-response" data-ensemble-csv role="group" aria-label="Compare scoring time, wall time and peak RAM before and after reusing probability buffers" hidden>
<template><!--
{{#include ../design/ensemble-csv.json}}
--></template>
</div>

**Operation** reads the CSV and computes an ordinary summary or writes
a new prediction CSV. **Wall time** includes startup, model loading
and exit. **Peak RAM** is the highest resident memory through exit.
Lower is better for all three ↓. The heap counts cover one warmed
call per build and stay fixed when you change the round.

By default all three models stay in memory. **Solo** loads just seed
42. **Stream** reloads all three, one at a time, for each batch.

<div class="tr-figures">
<img src="assets/benchmark-ensemble-csv-time.svg" loading="lazy" alt="Operation time ↓. Both summary medians fell. Export medians rose from 77.55 to 77.90 ms on Spambase and from 233.40 to 236.83 ms on Digits.">
<img src="assets/benchmark-ensemble-csv-ram.svg" loading="lazy" alt="Peak RAM ↓. Median peak fell for all four large files. Reuse peaked at 4.953 to 5.438 MiB.">
</div>

We used one copy of each validation file (875 messages or 769 images)
and repeated the rows 32 times for longer files. Repeating rows tests
cost, without adding new evidence about accuracy. The timings cover
the ordinary summary and export. Detailed reports do extra work, such
as sorting binary scores and counting errors by group.

<details>
<summary>Heap requests and bytes for all 16 workloads</summary>

Three loaded models had to save at least two requests per row. They
saved just over three. Every workload, including the single-model and
streaming controls, used fewer requests and allocated fewer bytes.

{{#include ../design/ensemble-csv-heap.md}}

</details>

<details>
<summary>Speed checks and regression flags</summary>

We required a median paired reduction of at least 5% and five wins
in six rounds for a speedup. We flagged increases above 5% in paired
operation time or above 1 MiB in paired peak RAM. No workload met
the speedup rule or raised a flag.

{{#include ../design/ensemble-csv-flags.md}}

</details>

<details>
<summary>All process medians and paired differences</summary>

After a warm-up pair, we alternated which version ran first.
**Paired change** subtracts Before from Reuse in each round and
takes the median of those differences. **Lower** counts the rounds
in which Reuse used less.

{{#include ../design/ensemble-csv-costs.md}}

</details>

## Replay the comparison

```sh
cargo xtask ensemble-csv --archive
cargo xtask ensemble-csv --archive --json > inbox.json
```

No training is needed. In `inbox.json`, look for `examples.spam.at_10`
for the last two scores, `examples.digits.example` for image 64 and
`primary.operation_ms.pairs` for the six Digits rounds.
[See the data, builds and checks](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#classifier-csv-buffers).
