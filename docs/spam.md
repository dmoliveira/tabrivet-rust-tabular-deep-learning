# Which messages should we check first?

You have time to read **87 of 875 messages**. The classifier puts 86
spam messages in those places. That sounds good until you count the
**247 spam messages** still in the inbox.

<img class="tr-cover" src="assets/spam.webp" width="1200" height="400" alt="Envelopes pass under a magnifier. A sorter sends a few to a separate tray.">

## Choose a review budget

```sh
cargo notebooks spam
```

Start with **Validation · Seed 42**. Raise the budget from **10%** to
**20%**. How many more spam messages do you find? Choose **Find half**
to see the smallest whole percentage that catches at least half the spam
on average. The bars count messages, not percentages.

<div class="tr-response" data-review-view role="group" aria-label="Compare spam found at different review budgets" hidden>
<template><!--
{{#include ../design/spam-review.json}}
--></template>
</div>

| Budget | Read | Spam found ↑ | Other mail read ↓ | Precision ↑ | Recall ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 10% | 87 | 86 | 1 | 98.85% | 25.83% |
| 20% | 175 | 173 | 2 | 98.86% | 51.95% |
| 50% | 437 | 328 | 109 | 75.06% | 98.50% |

**Precision** divides by the number you read. **Recall** divides by all
333 spam messages. Going from 10% to 20% adds **87 spam messages and one
other message**. Going from 20% to 50% adds 155 spam messages and 107
others. **Lift** compares precision with the spam share in the file.

In [lesson 25](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/spam.ipynb),
change `review_percent` to `20` in step 4 and rerun just that cell.
Open `budgets.svg` to see all six presets. For the same chart from a
saved model, use [the review command](classification.md#how-many-rows-can-you-review).

[Average three fits](ensemble-review.md) and check the last message that
gets a place. At 10%, the mean and seed 42 each find 86 spam messages,
but they choose only **82 of the same 87 messages**.

## What counts as a message?

[UCI Spambase](https://doi.org/10.24432/C53G6X) contains **4,601 messages**
from a 1999 collection. The 57 numbers describe word frequencies (48),
punctuation frequencies (6) and capital letters (3). `0.5` in a frequency
column means half a percent. There are no missing values. Class 1 is spam.

| Split | Messages | Distinct inputs | Spam | Other mail |
| --- | ---: | ---: | ---: | ---: |
| Training | 2,871 | 2,560 | 1,126 | 1,745 |
| Validation | 875 | 829 | 333 | 542 |
| Test | 855 | 818 | 354 | 501 |

There are **4,207 distinct input vectors**. The [Rust preparer](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/README.md#spambase)
hashes the 57 float32 inputs together, keeping identical vectors in one
split. Three training pairs have opposite labels despite identical inputs.
We keep both rows: each takes a place in the queue. Similar messages and
mail from the same sender can still appear in different splits.

## Which settings earned their place?

```sh
cargo xtask review-grid --archive
```

Each row averages **three validation fits**, seeds 42, 7 and 123. We
chose the lowest **log loss ↓**: a confident wrong answer costs more
than an uncertain one. **Average precision (AP) ↑** rewards putting spam
first across the ranking. **Accuracy ↑** counts correct class guesses.
Lower loss is better; higher AP and accuracy are better.

{{#include ../design/spam-selection.md}}

The [chosen YAML](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/spam/classifier.yaml)
uses one block of width 48 with 10% dropout during training. The 57
numbers and their missing-value indicators give 114 input channels.
Batches contain 64 messages, with 64 batches per shuffle block. At
learning rate 0.003, seed 42 reached its lowest loss at epoch 11.
Training stopped after five more epochs, before the limit of 30.

**What if the model recognizes the collection?** The last design
removes 13 word frequencies without dropout. Compare it with width 48
without dropout: validation loss rose from **0.158585 to 0.217764**.
The cues help on this collection. A new inbox could be different.

## Compare the frozen models

Both methods see the same training-fitted inputs. Seed 42 was the
example seed before test scoring. The three XGBoost 3.4.1 fits gave
identical predictions, so they share one score row.

<div class="tr-figures">
<img src="assets/benchmark-spam-loss.svg" alt="Test log loss ↓: XGBoost 0.15514, networks 0.20207 to 0.23542.">
<img src="assets/benchmark-spam-ap.svg" alt="Test average precision ↑: XGBoost 0.98024, networks 0.96640 to 0.96921.">
</div>

{{#include ../design/spam-paired.md}}

Trees won both measures on both splits. Yet **every fit found 85 spam
messages in the first 85 test places**. That is 100% precision and only
24.01% recall. At 171 places the tree found 170, seed 42 found 168.
The winner on a whole-file metric need not find more at your budget.

## Where did the mistakes happen?

Split the same messages two ways. **With cue** means at least one of
`hp`, `hpl`, `george`, `650`, `lab`, `labs`, `telnet`, `857`, `415`,
`85`, `1999`, `cs`, `edu` has positive frequency. **Outside** means at
least one measurement fell outside its training minimum or maximum.
Each row counts once in each comparison. Mistakes use seed 42’s default
class guess, before applying a review budget.

<div class="tr-figures">
<img src="assets/benchmark-spam-slices.svg" alt="Seed 42 loss was lower with a collection cue on both splits. Loss outside the training range rose from 0.057 on validation to 0.492 on test.">
<img src="assets/benchmark-spam-recall.svg" alt="Reviewing half the messages found 98.50% of validation spam and 97.46% of test spam.">
</div>

{{#include ../design/spam-slices.md}}

Only **23 test messages** fell outside the training range. Three wrong
guesses there produced much higher average loss than the 59 mistakes
among 832 in-range messages. With so few examples, check the counts
before treating the difference as a pattern.

<details>
<summary>Six review budgets · seed 42, trees and random selection</summary>

{{#include ../design/spam-budgets.md}}

{{#include ../design/review-notes.md:queue}}

</details>

## Keep a cutoff instead of a queue

Can you decide as each message arrives? Save the 87th highest validation
score for each model. Review any message at or above that cutoff,
including ties. Here are the results using full precision.

{{#include ../design/spam-cutoff.md}}

The seed 7 cutoff sends **99** test messages to review. A fixed 10%
budget permits **85**. A cutoff can be used immediately; the top tenth
requires seeing the whole batch. [Try the same rule on later calls](bank.md#freeze-the-score-cutoff).

## Time and peak RAM

[Lesson 25](notebooks.md#time-and-memory) took **0.45 s** and peaked at
**9.33 MiB** including the vector check, fit, validation predictions
and three SVGs. The separate paired run below used one CPU thread.

{{#include ../design/spam-costs.md}}

{{#include ../design/review-notes.md:cost}}

```sh
cargo xtask review --archive
cargo xtask review --dataset spam
```

Replay the saved comparison, then fit three fresh networks and score
validation. The [atlas](atlas-classes.md#spambase) also times evaluation.
