# A robot joins the band. Who gets the story?

The entertainment desk wants the concert story. The technology desk
wants the robot. Can one word change who gets the assignment?

<img class="tr-cover" src="assets/headlines.webp" width="1200" height="400" alt="A robot plays guitar under a spotlight. Its notes flow into a printing press.">

## Rewrite the headline

Start with **Robot joins band on stage**. Turn off **stage** to get
**Robot joins band**. The reader ignores *joins* and *on*, so only one
input changes. Which desk leads now? Switch readers and try it again.

<div class="tr-response" data-headlines hidden role="region" aria-label="Change known words and compare topic probabilities">
<template><!--
{{#include ../design/headlines.json}}
--></template>
</div>

**What changed?** Both readers switch desks. The network’s lead after
the edit is just **1.12 percentage points**. These are the two highest
probabilities; business and health share the rest.

| Reader | Known words | Entertainment | Technology |
| --- | --- | ---: | ---: |
| ReLU 32 | robot, band, stage | **80.88%** | 15.88% |
| ReLU 32 | robot, band | 46.31% | **47.43%** |
| Logistic | robot, band, stage | **62.84%** | 21.99% |
| Logistic | robot, band | 36.73% | **37.37%** |

**Clear the words.** Even an unknown word like `Zoodle` gets a prediction.
With no word inputs, the network’s learned starting values put
entertainment at 27.28% and health at 27.21%. A first choice can be a
very close call.

## Run the lesson

```sh
cargo notebooks headlines
```

[Open lesson 29](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/headlines.ipynb)
or [run it cell by cell](notebooks.md#run-cell-by-cell). All **16 headlines
are invented**. The lesson runs offline and uses 12 for training and four
for validation, equally divided among the desks.

1. **Build a dictionary.** Lowercase the text, then split it into runs of
   letters and digits. Keep words from at least two training headlines.
   The dictionary has 12 words. A word is present or absent, so
   `ROBOT, robot! Zoodle` gives exactly the same input as `Robot`.
2. **Skip the zeros.** The edited headline has two active columns:
   `band` at 1 and `robot` at 8, counting from zero. Store just those
   column numbers and their ones in a [sparse row](features.md#train-directly-on-sparse-rows).
3. **Compare readers.** Logistic regression adds the active word scores.
   The network first mixes them into 32 values, setting negative results
   to zero. These values form its **embedding**. Remove *stage* and the
   first two values change from `0.000, 1.301` to `0.391, 0.514`. They
   are inputs to the last layer, not probabilities.

In **step 5** of the notebook, edit `headline` and rerun that cell.
Try `Robot joins band on stage`, then `Band joins robot`. Why does the
second one give exactly the same answer as `Robot joins band`?

## Read the validation chart

`validation.svg` shows how much probability each reader gave to the
assigned desk. **Higher ↑ is better** for that probability. For **log
loss ↓**, lower is better: a confident mistake costs more.

| Assigned desk | Equal guess | Logistic | ReLU 32 |
| --- | ---: | ---: | ---: |
| Business | 25% | 88.40% | 96.16% |
| Entertainment | 25% | 62.84% | 80.88% |
| Health | 25% | 88.95% | 95.10% |
| Technology | 25% | 88.86% | 95.83% |
| Mean log loss ↓ | 1.386 | 0.206 | 0.086 |

Both readers used seed 42 and eight passes of online AdaGrad. Learning
rates were 0.10 and 0.03 respectively. Both kept pass eight. We used
these four validation examples to choose the pass, so the scores tell
us little about performance on new stories.

The editor uses predictions from both saved Rust models for all 64
combinations of six words. `cargo notebooks headlines --check` reloads
the models and checks every combination. See [lesson time and peak RAM](notebooks.md#time-and-memory).

**What happens on real news?** The [News Aggregator study](news.md)
uses 253,441 training titles and 23,104 word columns. Find out whether
the same reader wins when the stories come from later months.
