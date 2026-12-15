# What changed in the later calls?

The model gets **88.93%** of validation calls right without predicting
a single subscription. The probabilities tell a different story. Add
them up and the model expects **495 subscriptions**. There were **912**.

<img class="tr-cover" src="assets/bank.webp" width="1200" height="400" alt="A phone cord runs through calendar pages to a bank beside a tram.">

To serve predictions in Rust, [score two contacts](ensemble-inputs.md#score-two-bank-contacts)
with a separate recipe that averages three fits.

## Follow the calls

```sh
cargo notebooks bank
```

Start in the **middle third of validation**. Compare the expected and
observed counts, then choose **Later →** to cross into test. Switch from
thirds to halves. Which gap disappears when you combine periods?

<div class="tr-response" data-calls-view role="group" aria-label="Compare expected and recorded subscriptions in consecutive groups of calls" hidden>
<template><!--
{{#include ../design/bank-timeline.json}}
--></template>
</div>

**Expected** is the sum of class-1 probabilities: ten 10% chances add
up to one expected subscription. **Observed** counts actual subscriptions.
The gap is the absolute difference in rates, in percentage points ↓.
Each third contains **2,746 consecutive contacts**. **Earlier campaign**
counts rows with `previous > 0`. **Days known** counts rows with a
recorded interval since an earlier contact.

{{#include ../design/bank-periods.md}}

Seed 42 expected about 164 subscriptions in the middle third of
validation. There were **482**. In the last third of test it expected
**148** and there were **1,402**. Even the highest estimate for that
period, seed 7’s 238, missed most of the increase.

In [lesson 26](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/bank.ipynb),
change `parts = 3` to `parts = 2` in step 3. Rerun the cell without
refitting. `predictions.csv` preserves validation order. The lesson
uses only training and validation; the viewer also shows the later test.

## What was known before the call?

[UCI Bank Marketing](https://doi.org/10.24432/C5K306) records **41,188
contacts** from May 2008 to November 2010. The question is whether a term
deposit subscription was recorded (`subscribed = 1`). The data cannot
tell us whether the call caused it.

| Split | Source rows | Contacts | Subscriptions | Share | Earlier campaign | Days known |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Training | 1–24,712 | 24,712 | 1,188 | 4.81% | 130 | 6 |
| Validation | 24,713–32,950 | 8,238 | 912 | 11.07% | 2,145 | 168 |
| Test | 32,951–41,188 | 8,238 | 2,540 | 30.83% | 3,350 | 1,341 |

Keep the file’s date order. A boundary can split a day. There is no
client ID, so later contacts may include the same people.

- **Leave out future information.** Drop call duration and five economic
  indicators without publication times. Subtract the current call from
  `campaign` to get `prior_calls`.
- **Distinguish unknown from zero.** `pdays = 999` means days unavailable.
  Of those records, 4,110 still report previous contacts. A separate
  `pdays_known` flag preserves all 15 genuine zero-day gaps.
- **Keep `unknown` as a category.** The [prepared files](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/README.md#bank-marketing)
  have no blank model inputs. The selected recipe skips both recency
  columns and the calendar.

## Choose a recipe on validation

```sh
cargo xtask review-grid --archive
```

The [core model](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/bank/classifier.yaml)
uses `age`, `prior_calls`, `previous` and eight categories: job, marital
status, education, credit default, housing loan, personal loan, contact
method and previous campaign outcome. **Calendar** adds month and weekday.
**Flag** alone adds a category. **Flag and days** adds two numbers.

{{#include ../design/bank-selection.md}}

We selected the lowest **mean validation log loss ↓** across seeds
42, 7 and 123. The core model won on probability quality. Keeping the
flag and days without the calendar gave better **average precision
(AP) ↑**, which rewards ranking subscribers first. The choice of metric
matters even when **accuracy ↑** barely changes.

One block of width 32 reads 60 fitted channels. Training uses learning
rate 0.003, batches of 128, 16 batches per shuffle block and a 40-epoch
limit. Seed 42 reached its best loss at epoch 13. Six more epochs
produced no improvement.

## Compare the frozen models

The training subscription rate, 4.81%, gives validation loss **0.37981**.
Seed 42 improves it to **0.36827**. Both methods guess “no” on all
8,238 validation contacts. Even a 20% chance of subscribing gives the
same class guess as a 2% chance.

<div class="tr-figures">
<img src="assets/benchmark-bank-loss.svg" alt="All networks beat the tree on validation loss. On test only seed 7 did, 0.85610 versus 0.94191.">
<img src="assets/benchmark-bank-ap.svg" alt="Test AP ranged from 0.29895 to 0.42705 for networks. XGBoost scored 0.29298.">
</div>

{{#include ../design/bank-paired.md}}

The paired fits use identical training-fitted inputs. All three XGBoost
3.4.1 runs returned identical predictions. Giving all test contacts one
score yields **0.3083 AP**, the test subscription share. Only seed 7
beats that reference. We kept seed 42 as the example throughout;
choosing seed 7 after seeing test would overstate performance.

## Review one contact in ten

Set `percent = 10` in step 4. Instead of counting “yes” guesses, sort
by the score for “yes”. Among the **823** highest validation scores,
**107** subscribed, versus about **91** expected at random. That gives
**13.00% precision ↑** among the reviewed contacts and **11.73% recall ↑**
among all 912 subscribers.

What if each weekday had its own 10% budget?
[Compare one list with five weekday lists](groups.md#one-queue-or-five)
on the same 8,238 validation contacts.

<div class="tr-response" data-review-view role="group" aria-label="Compare subscriptions found at different review budgets" hidden>
<template><!--
{{#include ../design/bank-review.json}}
--></template>
</div>

Switch to **Test · Seed 42 · 10%**. A tie crosses the last place.
Depending on the draw, the queue contains **276 or 277** subscriptions.
The average is **276.67**. At **50%**, seed 42 finds 1,167, fewer than
the 1,270 expected at random. Lift falls below 1.

<div class="tr-figures">
<img src="assets/benchmark-bank-recall.svg" alt="At a 50% budget seed 42 finds 54.39% of validation subscriptions and 45.94% of test subscriptions.">
<img src="assets/benchmark-bank-periods.svg" alt="The rate gap peaks in the middle validation third and in the last test third. Lower is better.">
</div>

<details>
<summary>Six review budgets · tie ranges, precision and recall</summary>

{{#include ../design/bank-budgets.md}}

{{#include ../design/review-notes.md:queue}}

</details>

## Freeze the score cutoff

What if you need to decide before the rest of the calls arrive? Freeze
each model’s **823rd highest validation probability**. Include every
score at or above that value on both splits. The table rounds the
cutoff for display only.

{{#include ../design/bank-cutoff.md}}

For the tree, 818 validation scores are higher than the cutoff and 19
equal it. Including all 19 takes **837 places**. Seed 7’s cutoff fits
the validation budget exactly but sends **2,042** later calls to review.
Compare that with a fixed 823 places before crediting it for 900 hits.
On [Spambase](spam.md#keep-a-cutoff-instead-of-a-queue), the workload
changed much less.

## Time and peak RAM

[Lesson 26](notebooks.md#time-and-memory) took **0.76 s** with **7.34 MiB**
peak RAM including the baseline, fit, validation predictions and four
SVGs. The separate paired run below used one CPU thread.

{{#include ../design/bank-costs.md}}

{{#include ../design/review-notes.md:cost}}

```sh
cargo xtask review --archive
cargo xtask review --dataset bank
```

Replay the saved comparison, then fit three fresh networks and score
validation. See the [atlas](atlas-classes.md#bank-marketing) for
evaluation time and [classification reports](classification.md#how-many-rows-can-you-review)
for the Rust API.
