# Which pairs does RankNet compare?

One diner gave two restaurants different ratings. The network sees
**exactly the same inputs** for both. Can a longer training run fix that?

<img class="tr-cover" src="assets/rank-pairs.webp" width="1200" height="400" alt="Two neighboring restaurants with striped awnings, one serving pizza and the other noodles.">

## Follow one update

Start at **epoch 1, update 1**. Diner **U1010** rated eight venues.
RankNet tries to give a higher score to the better-rated venue in
each pair. The ratings tell it which should win. The eight input
columns are all it can use to predict the winner.

<div class="tr-response" data-rank-pairs hidden role="region" aria-label="Restaurant preferences in RankNet training order">
<template><!--
{{#include ../design/rank-pairs.json}}
--></template>
</div>

**Pair 1.** Venue **135047** (row 71, grade 1) beats **135064**
(row 74, grade 0). Same diner, same budget, company and preferred
dress. Both venues are expensive, familiar, informal, independent
and indoors. The model never sees venue IDs. More epochs cannot
tell these two apart.

**Pair 5.** Venue **135058** (row 73, grade 1) also beats 135064.
Now two inputs differ: it has a medium price and belongs to a
franchise. The model can learn from those differences. One rating
cannot tell us which attribute the diner cared about.

{{#include ../design/rank-pairs-matches.md}}

Before making the network bigger, look for an informative feature
available **before** a visit. A post-visit service rating would leak
the outcome. The [dataset atlas](atlas-ranking.md#restaurants) explains
how we keep diners in separate splits. In the [next experiment](dining.md),
add distance and cuisine and see what happens to those ties.

## Count the comparisons

Eight venues make **28** possible pairs. Eleven tie on rating:
ten pairs among the five venues rated 1, and one between the two
venues rated 0. That leaves **17** preferences for **one** update.

| Higher grade | Lower grade | Comparisons |
| ---: | ---: | ---: |
| 1 | 0 | 5 × 2 = 10 |
| 2 | 0 | 1 × 2 = 2 |
| 2 | 1 | 1 × 5 = 5 |

Tied **ratings** give no preference and are skipped. Matching
**inputs** with different ratings still count in the loss. The first
ten comparisons include eight of those. By default, RankNet averages the loss
over the selected pairs, then updates the network once for this diner.

## Inspect the weights

Suppose all eight scores tie, so the venues keep their CSV positions.
The first row, **70**, has grade 2. Exchanging it with the last row,
**77**, puts a grade 0 at the top. That matters more to NDCG@10 than
exchanging the last two rows.

```sh
cargo run --example rank_weights
```

| Preferred row → other row | Positions | Uniform | NDCG@10 weighting |
| --- | --- | ---: | ---: |
| 70 → 77 | 1 and 8 | 5.88% | 19.47% |
| 71 → 74 | 2 and 5 | 5.88% | 2.31% |
| 76 → 77 | 7 and 8 | 5.88% | 0.17% |

These percentages are the **weights** in a weighted mean, not predicted
probabilities. The example supplies zeros to show the tie rule. In
training the weights change as scores move. In `examples/rank_weights.rs`
change `let scores` to `let mut scores`, add `scores[7] = 1.;` and
compare the same rows again.

Does that help on new lists? [Move a lunch bag between ranks 2, 5 and 7](rank-weighting.md#follow-a-lunch-bag)
and compare the three models on complete queries.

<details>
<summary>How to calculate a weight</summary>

For grade `y`, gain is `2^y − 1`. At position `r`, discount is
`1/log2(r+1)` through ten, then zero. Multiply the **gain gap** by
the **absolute discount gap**. For rows 70 and 77 this gives
`3 × (1 − 1/log2(9)) ≈ 2.054`. Divide by the sum of all 17 such
values to get 19.47%. Dividing each value by ideal DCG first would
give the same weights because the ideal is shared by every pair.
See [how to enable this rule](ranking.md#weight-the-first-ten-results).

</details>

## Preview your own query

```sh
{{#include ../design/start.txt:preferences}}
```

`check` reads the training and validation files without fitting.
`ranking_pairs` counts only training comparisons. `--preview-query`
adds one more pass over the training CSV to recover the chosen query
and check the file still matches. The preview keeps one query and
the order of its block, even when the file has millions of rows.

```rust
use tabrivet::{Config, data};
let config = Config::load("examples/restaurants/ranking.yaml".as_ref())?;
let scan = data::inspect(&config)?;
let view = scan.preview_query(&config, 1, 1)?;
assert_eq!(view.pairs[0], [71, 74]);
assert_eq!(view.input_differences[0], 0);
assert_eq!(view.input_differences[4], 2);

use tabrivet::{RankWeighting, ranking::ranknet_pairs};
let scores = vec![0.; view.grades.len()];
let q = ranknet_pairs(&view.grades, &scores, view.pair_seed, RankWeighting::NdcgAt10)?;
assert_eq!(q.pairs.len(), view.pairs.len());
assert_eq!(view.first_row + q.pairs[0].higher as u64, 71);
assert!((q.pairs[0].weight - 0.0231).abs() < 0.00005);
```

- **Epoch and update start at 1.** Update 1 means the first shuffled
  query in that epoch. **CSV row IDs start at 0** after the header.
- `pairs[i]` is `[higher_grade_row, lower_grade_row]`. Subtract
  `first_row` to look up either rating in `grades`.
- `input_differences[i]` counts input columns that differ **after**
  preprocessing. A number and its missing flag count together. Two rare
  values mapped to the same category count as a match.
- `ranknet_pairs` takes one score per row in the original query order.
  Its indices start at zero **within the query**. `uniform_fallback`
  tells you if every selected pair missed the first ten in weighted mode.
  The helper works with `--no-default-features` too.

**Try it.** In [lesson 05](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/ranking.ipynb)
set `update` to 72. The recipe shuffles 16 diners at a time. After four
full blocks only eight diners remain. Change `epoch` to 2. The order
can change, but each diner’s venues stay together. The viewer covers
the six epochs actually run. The API can preview any configured epoch,
even if early stopping would end training sooner.

## How many pairs fit?

`batch_size` must fit the longest training list. Each query gets its
**own** budget of 4,096 comparisons. At or below the limit, RankNet
uses every unequal pair. Above it, the trainer draws 4,096 distinct
pairs uniformly without replacement. It stores an ordering of the
rows and sampled positions instead of building every possible pair.

{{#include ../design/rank-pairs-work.md}}

- **[Cars](atlas-ranking.md#car-options)** has 36 options in every search.
  Which options tie depends on the search.
- **[Restaurants](atlas-ranking.md#restaurants)** has 610 ratings from
  72 training diners. The longest list has just 16 venues.
- **[Retail](atlas-ranking.md#online-retail)** has 128 products per list.
  Even a perfect 64 / 64 split between bought and unbought products gives
  exactly 4,096 pairs. None of the lists need sampling.
- **[Microsoft Web](atlas-ranking.md#microsoft-web)** has one hidden visit
  and 31 alternatives per training query. That makes 31 comparisons each.
- **Synthetic** uses eight lists of 65,536 candidates with 32 equally
  frequent grades. All eight lists need sampling. This tests memory and
  replay at the maximum list length.

## Did the predictions change?

**No.** Both speed comparisons below used uniform weights. Every trainer produced the same
ordered validation scores, epoch metrics, selected model and final
checkpoint for each dataset. We also paused the earlier trainer after
three updates and finished with the new one.

{{#include ../design/rank-pairs-scores.md}}

**NDCG@10 ↑** rewards highly rated items near the top. **MRR@10 ↑**
rewards finding the first positive early. Higher is better for both.
Queries without a positive grade contribute to neither score. The
synthetic network put no positive item in the first ten on either
list. Identical predictions can still be poor predictions.

## Training time and peak RAM

With uniform weights the Rust CPU trainer walks small lists in grade order and
calculates the scalar loss only when it needs to log it. It still
computes every update’s gradient. The biggest time saving was on
**Retail**: all six fits were faster, by a median of **99.97 ms**.
On **Restaurants**, three fits were faster and three slower.

<div class="tr-figures">
<img src="assets/benchmark-rank-pairs-wall.svg" alt="Median process time before and after both changes. Retail fell from 2,011 to 1,926 ms. Restaurants rose from 110.60 to 111.51 ms. Lower is better.">
<img src="assets/benchmark-rank-pairs-ram.svg" alt="Median process peak RAM before and after both changes. The synthetic workload fell from 28.95 to 28.42 MiB; Cars rose from 9.80 to 9.90 MiB. Lower is better.">
</div>

**Before → after** shows each version’s median. **Δ** is the median of
six within-round differences, after minus before. Negative means faster
or smaller. The two calculations can even disagree on direction, as
they do for Restaurants.

{{#include ../design/rank-pairs-costs.md}}

**Fit** times training, validation and saves. **Wall** also includes
startup, input checks and shutdown. **Peak MiB** is the maximum resident
memory of the whole process, read at exit. Lower is better for all three.
The timing runs exclude candidate generation and prediction export.

<details>
<summary>First experiment: change only the pair traversal</summary>

Changing how the trainer visits pairs gave mixed results. Cars took
longer in five of six fits, while Retail ran faster in four. The largest
RAM drop was on the synthetic lists. Each experiment has its own
control timings; subtracting across experiments cannot isolate the
cost of computing the loss.

{{#include ../design/rank-order-costs.md}}

</details>

```sh
cargo xtask rank-pairs --archive
```

Both sessions used native release builds, seed 42, Rust 1.100.1,
Apple M5 Pro and macOS 26.4.1. One CPU thread per fit, two for the
synthetic lists. One excluded warm-up per version, then six rounds in
alternating order on a shared machine.
[Reproduce the measurements](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#ranknet-pairs).
