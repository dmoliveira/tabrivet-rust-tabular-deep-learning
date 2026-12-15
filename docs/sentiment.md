# When better accuracy costs more

We trained on product and movie reviews, then asked the models to judge
**999 Yelp sentences**. Adding three-character pieces of words helped
logistic regression get more labels right: **74.34% → 75.91%**. Yet its
log loss got worse: **0.51425 → 0.62148**. How can both be true?

<img class="tr-cover" src="assets/sentiment.webp" width="1200" height="400" alt="Review bubbles connect boxed headphones and a movie camera to a plate of pasta.">

## Where the loss comes from

Start with **Yelp test · Logistic · Seed 42**. Change **Bar length** from
log loss to share of rows. Look at the last bar for each model. How much
of the loss comes from a small number of very confident mistakes?

<div class="tr-response" data-sentiment hidden role="region" aria-label="Compare the cost of correct and incorrect predictions by review split, model and seed">
<template><!--
{{#include ../design/sentiment.json}}
--></template>
</div>

| Prediction · seed 42 | Words: rows | Loss contribution ↓ | Words + triples: rows | Loss contribution ↓ |
| --- | ---: | ---: | ---: | ---: |
| Correct | 742 | 0.21408 | 767 | 0.12686 |
| Wrong, below 90% confidence | 248 | 0.27260 | 171 | 0.22511 |
| Wrong, at least 90% confident | 9 | 0.02572 | 61 | 0.23054 |
| **All** | **999** | **0.51240** | **999** | **0.58250** |

For each sentence, take the negative natural log of the probability of
its **true** label. If the model gives that label 40%, the cost is
**0.92**. At 1%, it is **4.61**. Both count as one mistake for accuracy.

Each line adds those costs and divides by **all 999 sentences**.
The three lines sum to log loss, apart from rounding. The richer model
got 25 more right, but 61 confident mistakes account for **39.58%** of
its loss. The 90% cutoff helps us explore the predictions after the run.
It played no part in choosing a model.

Try **ReLU 32** with the same seed. Its confident mistakes fall from
**44 to 19**. A different model can put the same spelling clues to
different use. [Try a single word edit](reviews.md#try-a-review).

## Separate the sites

[UCI Sentiment Labelled Sentences](https://doi.org/10.24432/C57604)
has 3,000 sentences. Each site contributes 500 positive and 500 negative
examples. The authors avoided neutral sentences. These proportions tell
us little about how often real customers leave positive reviews.

1. Group sentences by their **bag**: lowercase the text, keep runs of
   letters and numbers, then sort and deduplicate the words. “Good, very
   good” and “very good” stay together.
2. Use a hash of the bag to split Amazon and IMDb into **1,227 training**,
   **412 validation** and **361 familiar test** sentences.
3. Reserve Yelp as a new site. One negative sentence matched a source
   bag, leaving **999**. Keep repeated sentences inside each split.

{{#include ../design/sentiment-classes.md}}

The Amazon and IMDb rows break down the **Both** totals. A bag can
appear on both sites, so their distinct counts need not add up.
The classifier sees only text. Grouping prevents exact bag overlap;
it cannot catch every paraphrase or identify reviewers.

## What the model can read

Keep a word if it appears in at least two **training** documents.
One model input is a switch for each known word. The other includes
the same switches plus [three-character windows](features.md#recognize-part-of-a-new-word).
A window can qualify even when its whole word is rare.

{{#include ../design/sentiment-coverage.md}}

Coverage counts every occurrence of a word, including repeats.
The matrix records each matching column once per sentence. Triples
gave all eight previously empty rows a match. That does not guarantee
a useful clue about sentiment.

{{#include ../design/sentiment-storage.md}}

**CSR** stores just the active entries and row offsets. The dense
comparison allows four bytes per cell, including zeros. These are
logical matrix sizes. [Process memory](#time-and-peak-ram) also includes
the program, model and working buffers.

## Choose on validation

We [fixed the protocol](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/sentiment-protocol.md)
before fitting. We saved the [validation results](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/commit/b709792)
before reading the familiar test labels or opening the Yelp file.

- **Training prior** always gives positive a probability of 614 / 1,227.
- **Logistic** and **ReLU 32** train directly on sparse rows. The second
  model has one hidden layer with 32 units. Both use 12 shuffled passes
  of AdaGrad, at rates 0.10 and 0.03 respectively.
- **XGBoost 3.4.1** fits trees of depth up to six with CPU `hist`, rate
  0.2, at most 200 rounds and patience 25. Missing entries in the shared
  matrix count as absent for trees and zero for the Rust classifiers.

Each run keeps the earliest validation loss minimum. We reload the
saved models and average **scores** across seeds 42, 7 and 123.
**Log loss ↓** gives each sentence one vote. **Equal-bag loss ↓**
averages within bags first. **Accuracy ↑** counts correct labels.
**Macro F1 ↑** gives both classes equal weight.

{{#include ../design/sentiment-validation.md}}

The lowest mean validation loss wins. **0.48099** for XGBoost with
triples narrowly beats **0.48250** for logistic with words. The bold
row stays fixed in both tests. For a single model, use the first seed:

{{#include ../design/sentiment-selection.md}}

## Check both tests

We scored the saved models on new sentences without further training.
The tables show three-seed means. The explorer above shows one seed.

<div class="tr-figures">
<img src="assets/benchmark-sentiment-loss.svg" alt="Log loss ↓. Words-only logistic leads on familiar sites at 0.47823. XGBoost with triples leads on Yelp at 0.49100.">
<img src="assets/benchmark-sentiment-accuracy.svg" alt="Accuracy ↑. Adding triples raises Yelp accuracy for all three models. Logistic with triples leads at 75.91%.">
</div>

### Amazon and IMDb · 361 sentences

{{#include ../design/sentiment-familiar.md}}

### Yelp · 999 sentences

{{#include ../design/sentiment-yelp.md}}

### Did triples help?

Subtract words-only loss from loss with triples. **Negative favors
triples**. On Yelp, logistic improved on **665 bags** and got worse on
**329**, but the setbacks outweighed the gains. ReLU improved on average.
For XGBoost, the estimated gain is small and the interval includes zero.

{{#include ../design/sentiment-paired.md}}

For each interval, draw whole bags with replacement 20,000 times.
Keep the same sentences, seeds and model pairs together within each
draw. The central 95% describes variation across these bags. It does
not estimate variation across new sites.

## Time and peak RAM

<div class="tr-figures">
<img src="assets/benchmark-sentiment-fit.svg" alt="Median fit time ↓. With triples: 12.53 ms logistic, 41.20 ms ReLU and 150.23 ms XGBoost.">
<img src="assets/benchmark-sentiment-export.svg" alt="Median Yelp export time ↓. Words-only logistic took 2.10 ms and XGBoost with triples took 5.93 ms.">
<img src="assets/benchmark-sentiment-ram.svg" alt="Median peak RSS ↓. With triples: fitting peaked at 3.84 MiB for logistic, 6.17 for ReLU and 18.64 for XGBoost.">
<img src="assets/benchmark-sentiment-size.svg" alt="Saved model size ↓. Words-only logistic used 21.79 KiB. ReLU with triples used 467.96 KiB.">
</div>

{{#include ../design/sentiment-costs.md}}

On an Apple M5 Pro, each fit and export ran in a fresh process with
one CPU thread. Each column shows the median of three runs. Fit time
includes reading the matrices, training, selecting and saving. Yelp
time includes reloading, reading 999 **encoded** rows, scoring and
writing probabilities. MiB reports peak resident memory. Native files
include the vocabulary; tree model bytes cover the UBJ file alone.

Preparation and encoding ran separately, once per step. The first
training encode took **123.69 ms**. A single launch includes startup
and file costs, so the ordering here cannot tell us which encoder is
faster on repeat calls.

For a paired comparison, [time the same 412 validation reviews](latency.md#how-much-does-word-lookup-cost)
with and without an index for the saved terms. Both Rust builds produced
the same word and triple columns.

{{#include ../design/sentiment-prep.md}}

## Replay the comparison

```sh
cargo xtask sentiment --archive
```

This checks 54 prediction exports and rebuilds the scores and intervals
from anonymous probabilities offline. For a fresh Rust validation run,
omit `--archive`. See [the full settings, XGBoost command and records](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/tree/main/benchmarks#sentiment-transfer).

Source: Dimitrios Kotzias (2015), [UCI Sentiment Labelled Sentences](https://doi.org/10.24432/C57604),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We mapped
labels, grouped and split sentences, removed one overlap, encoded text
and replaced bags with local numbers in the prediction trace.
