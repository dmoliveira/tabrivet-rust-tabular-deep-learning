# Which desk gets tomorrow’s news?

Train on three months of headlines. Which model will recognize the
topics of later stories? **Logistic regression** led in June
and stayed ahead in July–August. On **80,508 test headlines** it got
**83.78%** right, compared with **80.61%** for the neural network and
**79.94%** for XGBoost.

<img class="tr-cover" src="assets/news.webp" width="1200" height="400" alt="A printing press sends four paper planes toward a chart, a clapperboard, a stethoscope and a microchip.">

Want to find **another article about the same event**? Compare
[BM25 and TF-IDF on the same titles](story-search.md#find-the-same-story).

## Follow one desk

**June · Logistic · Seed 42 · Health.** Of 5,848 health headlines,
the model sent 4,578 to the right desk. Where did the other 1,270 go?
Now change **Follow** to **Prediction → actual topics**. You are reading
the health desk’s inbox. How many headlines came from other desks?

<div class="tr-response" data-news hidden role="region" aria-label="Explore predicted and actual news topics by month, model and seed">
<template><!--
{{#include ../design/news.json}}
--></template>
</div>

- **Recall ↑**: of the 5,848 health headlines, **4,578** reached Health.
  Business received the largest share of the misses: **673**.
- **Precision ↑**: of the 5,501 sent to Health, **4,578** belonged there.
  The other **923** were false positives.

<details>
<summary>Read both count tables · Logistic, seed 42</summary>

Read across a row to follow one actual topic. Read down a column to
inspect the predictions. Correct assignments form the diagonal.

**June · validation**

{{#include ../design/news-validation-counts.md}}

**July–August · test**

{{#include ../design/news-test-counts.md}}

</details>

## Count headlines and stories

[UCI News Aggregator](https://doi.org/10.24432/C5F61C) has **422,937
headlines** for **7,231 stories**. A story can appear under many titles.
If two publishers cover the same event, their examples are related.

We ordered the records by time in 2014 (UTC). Train on **March–May**,
choose the model on **June**, then test once on **July–August**.

{{#include ../design/news-windows.md}}

**Earlier matches** include any story seen in an earlier raw window
and any title whose set of words overlaps an earlier title by at least
80% of their combined distinct words. This is **Jaccard similarity**:
four shared words out of five qualify. Here the story IDs were already
disjoint, but the word check still caught **1,908** titles.

**Within a window**, keep the first surviving copy of each word sequence.
This leaves **401,206 headlines**. Paraphrases can still slip through.

{{#include ../design/news-classes.md}}

The ten biggest test stories account for **3,070 headlines**. The
largest alone has **386**. That is why we report two ways to average
loss: give each **headline** a vote, or give each **story** a vote.

## Turn a title into a sparse row

Only the title goes into the model. The time sets the split and the
story ID groups related examples. Publisher, URL and hostname stay out.

1. Lowercase the whole title. Split it into runs of letters and digits.
2. Keep words seen in three or more **training** titles. Freeze those
   **23,104 columns** in alphabetical order.
3. Record each known word once. Skip unknown words and keep empty rows.
   An empty row still gets a prediction from the model.

{{#include ../design/news-storage.md}}

Only **0.040%** of training cells are active. Storing every cell as
a 32-bit float would take **21.81 GiB**. The compressed sparse row
(CSR) matrix takes **19.79 MiB**, including row offsets. These are
logical sizes. The [process measurements](#time-and-peak-ram) include
the model, working space and other allocations.

Want to try it on a smaller scale? [Edit a made-up headline](headlines.md)
or [train a sparse classifier in Rust](features.md#train-directly-on-sparse-rows).

## Choose on June

The **training prior** gives every headline the training topic frequencies.
Its first choice is always entertainment. Logistic regression adds scores
for the words present. The **ReLU 32** network mixes the words in a hidden
layer of 32 units. XGBoost builds trees, taking the missing branch when
a word is absent.

**Log loss ↓** penalizes low probability on the actual topic. Lower is
better. Accuracy counts correct first choices. Macro F1 weights each
desk equally. [Higher is better for both ↑](metrics.md#class-labels-and-probabilities).

{{#include ../design/news-validation.md}}

The main score is mean **headline log loss** in nats. Logistic regression
won all three seeds at pass one. Its seed 42 training loss kept falling,
but its validation loss rose from **0.423** to **0.447** by pass eight.
More training did not help here.

## Check July and August

We kept every design in the [predeclared comparison](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/news-protocol.md).
Each model used the pass or round chosen on June. No training on June,
no averaging predictions across seeds. These are means of three scores.

<div class="tr-figures">
<img src="assets/benchmark-news-loss.svg" alt="Log loss ↓. Logistic leads in June at 0.422 and on test at 0.444. Full numbers in the tables.">
<img src="assets/benchmark-news-accuracy.svg" alt="Accuracy ↑. Logistic drops from 85.20% in June to 83.78% on test and still leads.">
</div>

{{#include ../design/news-test.md}}

All three fitted models lost accuracy on later headlines. The gap between
logistic regression and ReLU was **3.17 percentage points**. The order
also holds when every story counts equally. This comparison covers one
time split and one set of settings per model.

<details>
<summary>Every fit · seeds 42, 7 and 123</summary>

{{#include ../design/news-seeds.md}}

**Best / ran** counts passes for the Rust models and boosting rounds
for XGBoost. The tree predictions were identical across seeds. The
first seed, 42, supplies the single-model examples.

</details>

### How often did the network win?

ReLU gave the correct topic lower average loss than logistic regression
on **402 of 1,383 stories**. Logistic won the other **981**. A positive
difference below means the first model had **higher** loss, so it did
worse on average.

{{#include ../design/news-paired.md}}

Each interval comes from 20,000 paired resamples. We draw whole stories
with replacement and keep their headlines, models and seeds together.
This describes variation among these stories. It cannot measure what
another year’s news will look like.

## Time and peak RAM

**Logistic** had the shortest median fit (**0.91 s**) and lowest
median peak (**36.41 MiB**). ReLU took **3.10 s** and **45.34 MiB**.
XGBoost reached its 300-round limit: **69.51 s** and **224.48 MiB**.

<div class="tr-figures">
<img src="assets/benchmark-news-fit.svg" alt="Median fit seconds ↓. Logistic 0.91, ReLU 3.10 and XGBoost 69.51.">
<img src="assets/benchmark-news-export.svg" alt="Median test export milliseconds ↓. Logistic 38.36, ReLU 61.70 and XGBoost 1752.69.">
</div>

<div class="tr-figures">
<img src="assets/benchmark-news-ram.svg" alt="Median peak RAM ↓. Test export used 14.38 MiB for logistic, 17.95 for ReLU and 35.08 for XGBoost.">
</div>

{{#include ../design/news-costs.md}}

Wall time includes process startup. **Fit** reads the prepared matrices,
trains, selects and saves. **Test** reloads the model, reads the test
matrix and writes four probabilities per row to CSV. The Rust workers
stream output one row at a time. XGBoost returns a full prediction array.
The Rust files include the word dictionary; XGBoost needs it separately.

Starting with **raw text** instead? [Time encoding and CSV export](latency.md#how-much-does-word-lookup-cost)
on the same 67,257 June titles before and after indexing the dictionary.

<details>
<summary>Preparation, encoding and training budgets</summary>

{{#include ../design/news-prep.md}}

The second preparation rechecks the earlier windows before adding test.
Training encoding also fits the dictionary. The two Rust training budgets
are **3,136,792** and **10,901,912 bytes** respectively. These include
weights, AdaGrad accumulators, the best checkpoint, row order, history
and scratch, with input matrices and labels counted separately.

</details>

One CPU thread, fresh release processes, Apple M5 Pro, macOS 26.4.1,
Rust 1.100.1. Peaks are process RSS, 1 MiB = 1,048,576 bytes. Download
and compilation are separate. Other work ran on this machine.

## Reproduce the comparison

```sh
cargo xtask topics --archive
```

Recompute scores offline from labels, anonymous story numbers and
probabilities. For a fresh Rust fit through June, run `cargo xtask topics`.
For the full study, see the [settings, XGBoost command and audit trail](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/tree/main/benchmarks#news-aggregator).

Source: Fabio Gasparetti, [News Aggregator](https://archive.ics.uci.edu/dataset/359/news+aggregator),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We reordered,
filtered and encoded the records. Original titles and story IDs stay local.
