# Should every news section count equally?

Imagine you have room for three links. A visitor has just opened the
fifth page of a news site. Would giving quieter sections more weight
help you suggest the next one?

**It lowered log loss in four of 17 sections for each model.** Across all 17,
both TabRivet and XGBoost made better predictions with one vote per
visitor. That held even when we scored every section equally.

<img class="tr-cover" src="assets/sections.webp" width="1200" height="400" alt="Footprints follow busy and quiet routes to a newsstand on an unfolded newspaper.">

## Follow one section

In the training data, **29,826** visitors were on `frontpage` at click
five. Just **401** were on `bbs`, the bulletin board. Each `bbs` visitor
would have to count about **74 times** as much as a `frontpage` visitor
for the two sections to carry equal weight.

We trained each model twice per seed:

- **Visitor** gives every training row weight **1**.
- **Section** divides the same total weight equally among 17 sections.
  That gives a `bbs` row weight **25.309** and a `frontpage` row **0.340**.

Switch from **bbs** to **frontpage** below. The bars compare the same
visitors under both training rules. **Log loss ↓** rewards assigning
more probability to the right section. **Top three ↑** counts how often
that section made the shortlist.

<div class="tr-response" data-sections role="group" aria-label="Check sixth-click predictions for one current section" hidden>
<template><!--
{{#include ../design/sections-view.json}}
--></template>
</div>

For the **99** test visitors on `bbs`, TabRivet’s mean loss fell from
**0.55468 to 0.54454**. Yet top-three accuracy fell by **1.35 percentage
points**. A model can assign more probability to a correct answer
without moving it into the first three places.

For the **6,355** visitors on `frontpage`, TabRivet’s loss rose by
**0.02725**. Try **XGBoost** on `bbs`: its loss rose by **0.10493**.
Giving these rows more weight didn’t add any new examples.

<details>
<summary>Compare all 17 sections, their sizes and the change in test log loss</summary>

{{#include ../design/sections-groups.md}}

Each Δ is the mean over three seeds: Section minus Visitor, before
rounding. **Negative** means that section’s loss fell. The test counts
show how many people the comparison rests on.

</details>

## Two ways to score the same predictions

**Section loss ↓** gives each section one vote. Calculate the average
log loss within each section, add those 17 numbers and divide by **17**.
This was the main question we chose before training.

**Visitor loss ↓** gives each visitor one vote. Add the individual
losses and divide by **37,276**. Busy sections now count more. Top-three
accuracy also gives every visitor one vote.
For `bbs`, the difference is **5.88%** of the first score’s weight
versus **0.27%** of the second.
You can [calculate both losses in one pass](groups.md#follow-one-visitor)
with `evaluate --group-by lag1`.

<div class="tr-figures">
<img src="assets/benchmark-sections-macro.svg" alt="Equal-section test loss rose with section weights: TabRivet 1.17117 to 1.17973, XGBoost 1.15388 to 1.17578.">
<img src="assets/benchmark-sections-visitors.svg" alt="Equal-visitor test loss also rose: TabRivet 1.10617 to 1.12094, XGBoost 1.09302 to 1.09727.">
</div>

{{#include ../design/sections-scores.md}}

**XGBoost trained by visitor** scored best on all three measures.
Giving each section equal training weight raised the average section
loss by **0.00856** for TabRivet and **0.02190** for XGBoost. It also
reduced top-three accuracy on every seed. If you care most about a
particular section, check its row before deciding.

<details>
<summary>Check the paired test differences and validation scores</summary>

{{#include ../design/sections-pairs.md}}

Selected steps go from Visitor → Section. A step here means one
TabRivet epoch or one XGBoost boosting round. For both losses a
negative change favors Section. For top three a positive change
favors Section. **pp** means percentage points.

We chose the earliest step with the lowest **visitor loss** on
**37,053 validation visitors** for each fit. These are the means of
the selected validation scores:

{{#include ../design/sections-validation.md}}

Seeds **42, 7 and 123** reuse the same people. We average scores,
keeping each model’s predictions separate. XGBoost produced identical
predictions across seeds for a given rule. At seed 42, an extra fit
using a column of ones matched Visitor’s validation history, selected
model and predictions for both learners.

</details>

## Try it in Rust

From the repository root, check the saved predictions offline:

```sh
cargo xtask sections --archive --by-section
```

Find the two `bbs` lines under **test**. The last column shows the
change in top-three accuracy. Omit `--by-section` for just the totals.

To train the seven TabRivet models yourself, run `cargo xtask sections`.
It uses validation only. Look in the printed directory for
`Visitor-42.yaml`, `Section-42.yaml` and `Unit-42.yaml`. The only
training setting that changes between those three recipes is
[`weight_column`](row-weights.md). In `Section-42.yaml` it looks like this:

```yaml
training: {weight_column: section_weight, batch_size: 512, epochs: 16, patience: 3, threads: 1, seed: 42}
```

To prepare the weights, count how often each section occurs at click
five **in the training file**. For example, `172530 / (17 × 401)` gives
the weight for `bbs`. We never use the answer at click six to set a weight.
Both models see [the same 103 inputs](sparse-inputs.md#follow-one-visitor):
five section IDs, four counts and the reserved channels for missing or
rare values. The weights stay out of the inputs.

Giving more weight to a few visitors concentrates the training signal.
The [effective row count](row-weights.md#use-your-own-csv) drops from
**172,530 to about 47,275**. We still train on all 172,530 rows. TabRivet
divides by the weight sum within each batch. XGBoost weights its tree
updates across the training set. The same weights can affect these
learners differently.

## Time and peak RAM

{{#include ../design/sections-costs.md}}

Medians across three seeds, one CPU thread, Apple M5 Pro. **Fit** includes
training and saving. **Test** includes loading, reading, scoring and
writing all 17 probabilities per visitor. Each peak is the most resident
memory used by that process. Lower is better for time and RAM.

TabRivet reads CSVs, fits the input scales and saves recovery checkpoints.
XGBoost 3.4.1 reads prepared matrices and saves the selected trees.
Compare the two training rules **within each learner** for costs.

The [MSNBC data](https://doi.org/10.24432/C5390X) cover one historical
day. This is a [reused test split](clicks.md#compare-the-same-visitors).
We know what visitors clicked, but not what they would have clicked
if we had shown them a different set of links.

[Data and license](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/README.md#predict-the-next-news-section)
· [Plan recorded before training](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/db611d7/benchmarks/sections-protocol.md)
· [Settings, results and rerun commands](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/tree/main/benchmarks#balancing-news-sections)
