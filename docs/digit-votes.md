# Is that a 1 or an 8?

The network gives **8** a 63% chance. But two of the three closest
training examples are **1**s. Should we let them change the answer?

<img class="tr-cover" src="assets/digit-votes.webp" width="1200" height="400" alt="A penciled eight becomes a grid. One path follows a network, the other three handwritten examples.">

```sh
cargo notebooks digits
```

[Lesson 20](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/digits.ipynb)
trains a classifier and draws four figures. [One CPU run](notebooks.md#time-and-memory)
took **0.46 s** and peaked at **11.88 MiB** after compilation.

## Follow a digit

Start at **validation row 205**. Move the vote weight from 0% to 50%.
Watch the bars for 1 and 8. Then try **row 337**. The same rule now
turns a right answer into a wrong one.

<div class="tr-response" data-digit-votes hidden>
<template><!--
{{#include ../design/digit-votes.json}}
--></template>
</div>

Each square in an 8 × 8 grid counts ink pixels in a 4 × 4 block of the
original handwriting. A stronger mark means more ink, from 0 to 16.
The network turns those 64 counts into 96 learned features. Find the
three closest training rows by [cosine similarity ↑](embeddings.md#find-neighbors-for-many-rows),
then give each of their labels one vote.

| Validation row | Truth | Network | Three votes, nearest first | Half vote, half network |
| ---: | ---: | ---: | --- | --- |
| 205 | 1 | 8 | 1, 8, 1 | 1 · fixed |
| 337 | 2 | 2 | 1, 1, 8 | 1 · lost |
| 34 | 8 | 2 | 6, 6, 8 | 6 · both wrong |
| 357 | 9 | 8 | 9, 8, 9 | 9 · fixed |
| 418 | 9 | 3 | 1, 9, 9 | 9 · fixed |

For row 205, work out the two leading probabilities:

- **1:** half of 36.48% plus half of 2/3 gives **51.57%**.
- **8:** half of 63.44% plus half of 1/3 gives **48.38%**.

The other eight digits share the small remainder. The viewer uses
all ten probabilities before rounding. The five examples above are
**every changed answer** on 769 validation rows at 50% weight with
seed 42. Row numbers start at 1 after the header.

## When is a search worth it?

Try looking up neighbors **only below 95% confidence**. At 95% or above,
keep all the network probabilities. On validation this searched just
**48 of 769** rows. Both voting rules got 760 right, but searching every
row gave lower log loss: **0.04123 vs 0.04265**.

```sh
cargo notebooks digits --output runs/my-digits
cargo tabrivet classify-neighbors runs/my-digits/digits/best.safetensors examples/digits/validation.csv \
  --reference examples/digits/train.csv --neighbors 3 --weight 0.5 \
  --search-below 0.95 --threads 4 --compare
```

Remove `--search-below 0.95` to ask on every row. Replace `--compare`
with `-o runs/my-digits/answers.csv` to save probabilities. For repeated
requests, [keep the index in memory](classification.md#save-predictions-or-reuse-the-index).
To fit a smaller memory budget, [compare float32 with int8](compact-index.md)
on these 769 validation digits.

## Does it work on new writers?

We explored voting on **Letters** validation data. Before testing on
**Digits**, we [fixed the rules and seeds](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/ee2cbcd/benchmarks/neighbor-votes.md).
All 1,797 test digits came from **13 writers** outside the group of
30 who supplied the training and validation rows. Only the 3,054
training rows could vote.

The full blend cut mean **log loss ↓** from **0.15505 to 0.13913**
and made **10 fewer mistakes** per fit on average. It beat the network
on all three seeds. **XGBoost** gave the lowest log loss, **0.13318**.
The blend made fewer mistakes and had a lower Brier score.

<div class="tr-figures">
<img src="assets/benchmark-votes-loss.svg" alt="Mean log loss, lower is better. XGBoost leads on held-out digits at 0.13318. Full voting leads on validation letters at 0.09556.">
<img src="assets/benchmark-votes-errors.svg" alt="Mean errors, lower is better. Full voting reduces mistakes from 73.67 to 63.67 on digits and from 76.33 to 51.67 on letters.">
</div>

{{#include ../design/votes-scores.md}}

**Accuracy ↑** counts correct answers. **Log loss ↓** penalizes putting
very little probability on the true digit. **Brier ↓** checks squared
errors across all ten probabilities. Compare methods within one split.
The means use seeds 42, 7 and 123 on the same rows, so the number of
errors can be fractional.

In a [separate experiment](ensemble.md#compare-the-three-tasks), we
averaged the three networks’ probability vectors instead of scoring
the three fits separately. That gave **0.12423 log loss and 64 mistakes**
on Digits. It requires three networks at prediction time.

<details>
<summary>Which answers changed? See each seed and the searches it made.</summary>

**Digits · 1,797 test rows**

{{#include ../design/votes-digits.md}}

**Letters · 1,891 validation rows**

{{#include ../design/votes-letters.md}}

Each row compares that method to the network for the same seed.
**Fixed** and **lost** count changes in correctness. **Both wrong¹**
counts only switches between two different wrong labels. Sum the three
to get all changed answers. **Searched** counts queries sent to the
training index. The tree fits gave identical predictions across seeds
within each dataset.

</details>

## Time and peak RAM

On the seed-42 test digits, selective voting made **146 searches**
instead of 1,797. It took **14.04 ms** to predict the file instead of
**27.54 ms**, at the cost of **two correct answers**. The training
index still occupied **1,200,222 bytes**. Both processes peaked at a
median **5.19 MiB**.

<div class="tr-figures">
<img src="assets/benchmark-votes-predict.svg" alt="Median CSV prediction time, lower is better. Searching only below 95% reduced 27.54 to 14.04 ms for digits and 78.34 to 26.37 ms for letters.">
<img src="assets/benchmark-votes-ram.svg" alt="Peak RAM in MiB, lower is better. Network only used 3.49 MiB for digits, compared with 5.19 MiB for either voting rule.">
</div>

{{#include ../design/votes-times.md}}

**Predict** includes reading the queries and writing every probability
with the model and index ready. **Wall** includes starting a fresh
process and preparing both. **Peak** covers the whole process. Each
column is a separate median over six runs on an Apple M5 Pro, with four
CPU threads and 512-row batches. Selective voting was faster than full
voting in **all 12 paired prediction runs** across the two datasets.

<details>
<summary>How long did fitting take?</summary>

{{#include ../design/votes-fits.md}}

Epoch and round are the validation choices. These are individual process
times and peak resident memory readings, with different work per engine.
The neural trainer uses two threads and saves checkpoints. The tree
worker uses one thread, reads precomputed inputs and also exports scores.

</details>

```sh
cargo xtask neighbor-votes --archive
```

Replay the scores offline. See the [benchmark commands and raw records](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#neighbor-votes)
to repeat the fits and timings, or [rebuild the UCI splits](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/README.md#handwritten-digits).

The grids visualize counts from E. Alpaydin and C. Kaynak’s
[Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49)
(1998), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
