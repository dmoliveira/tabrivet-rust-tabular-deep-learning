# Split by person or by row?

Will a phone recognize someone **it has never seen** walking upstairs?
If you shuffle the rows, the model can practice on other steps by the
same person. In this example, the split even changes which model assigns
better probabilities.

<img class="tr-cover" src="assets/folds.webp" width="1200" height="400" alt="Five trays keep matching motion cards together beside a phone.">

## Follow one person

Person 21 recorded **408 windows** of motion. With shuffled rows, fold 1
holds out **79** of them. That leaves **329** from this same person in
training. Group by `subject` instead and fold 1 holds out all **408**.

<div class="tr-response" data-folds role="group" aria-label="Compare held-out motion windows and scores for one person" hidden>
<template><!--
{{#include ../design/folds-view.json}}
--></template>
</div>

For person 21, XGBoost’s mean log loss **rose from 0.09755 to 1.09016**.
Lower loss ↓ is better. Now choose **TabRivet** and try **person 26**:
loss fell from **0.36576 to 0.28495**. A new person can be easier to
predict, too.

<details>
<summary>See all 17 people, including the four whose network loss fell</summary>

{{#include ../design/folds-people.md}}

Fold is the one that holds out this whole person. Each pair compares
mean log loss ↓ across three training seeds. Δ is whole people minus
shuffled rows, calculated before rounding. A positive difference means
higher loss when all of this participant’s windows are held out.

</details>

## Compare the same windows

To run all five fits yourself and see how the score changes when each
fold gets one vote, try [grouped cross-validation](cross-validation.md#count-windows-or-folds).

Each [phone window](motion.md#from-1152-readings-to-36-inputs) lasts
2.56 seconds. Adjacent windows can share **64 of 128 readings**. Holding
out people prevents those signals from crossing the split. It also changes
the number and mix of training examples, so the score difference cannot
tell us how much came from overlapping readings alone.

<div class="tr-figures">
<img src="assets/benchmark-folds-loss.svg" alt="XGBoost had lower log loss on shuffled rows. TabRivet had lower log loss on whole people.">
<img src="assets/benchmark-folds-accuracy.svg" alt="XGBoost led on accuracy under both splits. Its lead narrowed from over 12 points to under two.">
</div>

{{#include ../design/folds-scores.md}}

**Log loss ↓** penalizes giving the right activity very little probability.
**Accuracy ↑** counts correct first guesses. On new people, XGBoost
got more first guesses right, while TabRivet had lower log loss on all
three seeds. **Macro F1 ↑** weights all six activities equally.

Each window gets one vote in the first two scores. The last column
averages the loss within each person first, giving someone with 281
windows as much say as someone with 409. The conclusion here stays the same.

<details>
<summary>Read the scores for seeds 42, 7 and 123</summary>

{{#include ../design/folds-seeds.md}}

Each line combines the predictions from five fits in original row order
before scoring. We average the three scores, keeping each model’s
probabilities separate. The fits reuse many training rows. Treat the
three seeds as a check on variation, not as three new populations.

</details>

## Try it in Rust

From the repository root, preview the fold sizes or replay the comparison
offline. Neither command trains a model.

```sh
cargo tabrivet group-folds examples/motion/classifier.yaml --group subject
cargo xtask folds --archive
```

`group-folds` needs only `data.train` because the held-out group
supplies validation. For **all five fits** with a separate checkpoint
selection set, `cross-validate` needs **both** `data.train` and
`data.validation`:

```sh
cargo tabrivet cross-validate examples/motion/classifier.yaml --group subject --run runs/new-people
```

[Read `pooled`, `equal_fold` and each fold’s selection score](tuning.md#read-a-cross-validation-report).
Add `--equal-groups` to [give each participant one vote](cross-validation.md#give-each-person-one-vote)
using the same predictions.

To [write a checked YAML recipe or reuse the split in Rust](tuning.md#keep-each-person-together),
choose `--holdout 0` through `4`. That recipe uses the held-out fold
for validation. The comparison on this page takes one more step to keep
the final score separate from early stopping:

1. **Split** only the original 5,962 training windows. In turn, set
   aside each of the five folds and train on the other four.
2. **Fit** the scales of 36 signal summaries on the training rows for
   that turn. Append 36 missing-value flags. Both models use the same
   72 inputs. The participant ID stays out of the model.
3. **Choose** the epoch or tree round by log loss on the same four
   separate validation participants (1,390 windows) every time.
4. **Predict** the fold set aside in step 1. After five turns every
   window has one prediction. The nine official test participants
   play no part in this study.

## Check the overlap

The same rule works for [ranking queries](ranking.md). A row shuffle
put all 32 car queries, 55–63 diners and all 17 phone participants on
both sides. Grouping put **zero** on both sides in all 15 splits.
Holding out a diner still lets restaurants appear in both files.

```sh
cargo tabrivet group-folds examples/restaurants/ranking.yaml
cargo tabrivet group-folds examples/cars/ranking.yaml
```

<details>
<summary>Check training sizes, held-out IDs and overlap for all 15 folds</summary>

{{#include ../design/folds-counts.md}}

Training rows, held rows and held IDs describe whole-group splits. The
last two columns count distinct IDs that appear in both files under
each policy. The row shuffle is a diagnostic for ranking: it can break
a query in two, so we never fit a ranker on those fragments.

</details>

## Time and peak RAM

Each split starts a fresh process, scans the source, writes two CSVs
and a recipe, then checks the files. These are medians over five folds
after one preview per dataset.

{{#include ../design/folds-splits.md}}

The fits below used one CPU thread on an Apple M5 Pro, macOS 26.4.1.
Each cell is a median over 15 fits. RAM is peak resident memory through
saving the model, before exporting predictions. TabRivet time includes
reading CSVs and saving checkpoints. XGBoost time starts with prepared
matrices and includes exporting predictions. Compare **splits within
each model** for timing.

{{#include ../design/folds-fits.md}}

[Data sources and licenses](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/README.md)
· [Plan recorded before training](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/2d017e9/benchmarks/folds-protocol.md)
· [Settings, raw results and rerun commands](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/tree/main/benchmarks#five-fold-validation)
