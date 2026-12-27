# Metrics at a glance

Compare models on the **same task and rows**. Use validation to make
choices, then score the test split after those choices are fixed.

<div class="tr-key">
<span><b>↓</b> Lower is better</span>
<span><b>↑</b> Higher is better</span>
<span><b>◎</b> Check the target</span>
</div>

## Numbers and counts

| Metric | What it tells you |
| --- | --- |
| **RMSE ↓** | Root mean squared error. In the target’s units, with extra weight on large misses. Zero is perfect. |
| **MAE ↓** | Mean absolute error. How far off is a prediction on average, ignoring the sign? |
| **R² ↑** | 1 is perfect. 0 matches predicting the evaluated rows’ mean. Negative is worse. `null` means the target was constant. |
| **Mean Poisson deviance ↓** | How well expected counts fit observed counts. Zero is perfect. Use MAE to see the error in counts. |
| **Pinball loss ↓** | Error for a chosen percentile. At the 90th percentile, being one unit too low costs nine times as much as being one unit too high. |

**Example:** Miss two cars by 1 and 7 mpg. MAE is **4 mpg**.
RMSE is **5 mpg** because the larger miss counts more.
[Try Auto MPG](recipes.md#predict-a-number) or [find two models that
swap places when you change the metric](robust.md#compare-the-same-validation-rows).

## Class labels and probabilities

| Metric | What it tells you |
| --- | --- |
| **Accuracy ↑** | Fraction of rows with the right label. At top-k, the right answer can be anywhere in the first k guesses. |
| **Log loss ↓** | Average penalty for assigning low probability to the true label. A confident mistake costs more than a near tie. |
| **Precision ↑** | What fraction of alerts were real? |
| **Recall ↑** | What fraction of real events did we catch? |
| **Macro F1 ↑** | Average of each class’s F1, the harmonic mean of precision and recall. Each class counts equally. |
| **Balanced accuracy ↑** | Average recall across the classes present in the data. |
| **ROC AUC ↑** | How often a positive outranks a negative. Ties count half. Random ordering averages 0.5. |
| **Average precision ↑** | Precision weighted by gains in recall as the cutoff falls. Compare with the fraction of positives. |
| **Lift at a review budget ↑** | [Precision in the top-scored rows](classification.md#how-many-rows-can-you-review) divided by the overall positive rate. At 2× you expect twice as many positives as in a random sample of the same size. |
| **Brier score ↓** | Mean squared error for the class 1 probability in binary tasks. Multiclass scores sum over classes before averaging. |
| **Calibration error ↓** | Mean absolute gap between confidence and accuracy, weighted by the number of rows in each [confidence band](confidence.md#does-85-confidence-mean-85-correct). |
| **Total cost ↓** | False alarms × their price, plus misses × their price. Compare at the same prices and row count. |

**Example:** Of 32 alerts, 19 were real. Of 24 failures, those same
19 were caught. That’s **59.4% precision** and **79.2% recall**.
[Compare the two rules](decisions.md) or [read a confusion matrix](classification.md).

**Why can a probability of 1 still have a cost?** For a positive example
with a logit of 40, the displayed probability rounds to 1. Scoring the
logit directly preserves a log loss of about 4.25 × 10⁻¹⁸. At 50, the
loss falls to about 1.93 × 10⁻²². A rounded probability alone cannot
recover that difference.

**Try it:** [Follow the health desk](news.md#follow-one-desk) in June.
Switch from actual topics to predictions. The number correct stays
at 4,578. Why does the denominator change?

**Whose errors count?** To give each news section equal say, first
average log loss over the visitors in each section. Then average the
17 results. [Compare that with one vote per visitor](sections.md#two-ways-to-score-the-same-predictions).
Here the group is the current section, and the label is the next one.
Use [`--group-by`](groups.md#read-the-report) to get both averages.

To give each true class one vote, weight each row by the reciprocal
of its class count. Accuracy then equals balanced accuracy. [Try the
same 875 messages](weighted-evaluation.md#which-seed-wins) both ways.
Use `--weight-column` to apply your own weights to summary metrics.

**When metrics disagree:** On [handwritten digits from new writers](digit-votes.md#does-it-work-on-new-writers),
three votes mixed with the network made fewer mistakes than the tree
reference. The trees had lower log loss. Check both the winning label
and how much probability went to the true one.
Even with identical guesses, [log loss can rise as calibration error falls](shared-temperature.md#does-the-gain-carry-over).
Try Digits, seed 42, on the test split.

## Rankings and uncertainty

| Metric | What it tells you |
| --- | --- |
| **NDCG@10 ↑** | How close the first ten results are to the ideal ordering, with more credit for high grades near the top. Best: 1. |
| **MRR@10 ↑** | Mean reciprocal rank of the first positive result. First place scores 1, second ½, no hit in ten scores 0. |
| **[MAP@k ↑](rank-map.md)** | Mean average precision. For each query, sum precision at every hit in the first k, then divide by the smaller of k and the total number of positives. |
| **Hit rate@k ↑** | Share of eligible queries with at least one relevant item in the first k results. |
| **Precision@k ↑** | Average share of each returned list that was relevant. |
| **Recall@k ↑** | Average share of each query’s relevant items found in the first k. |
| **[Catalog coverage@k](ranking.md#how-much-of-the-catalog-appeared)** | Fraction of products shown at least once across **all** top-k lists. Higher means wider exposure. Check relevance alongside it. |
| **Cosine similarity ↑** | How closely two embedding vectors point in the same direction. A score of 1 means the same direction, not necessarily the same item. |
| **[Top-k agreement ↑](compact-index.md#how-often-does-this-happen)** | Share of exact matches also present in the approximate top k, regardless of order. Checks row IDs. Precision@k checks relevance instead. |
| **[Within-list overlap ↓](ranking.md#spread-similar-items-apart)** | Average positive part of cosine across pairs on the same list. Lower means more variety under the chosen features. Pairs with a zero vector are counted separately. |
| **Quantile coverage ◎** | Fraction at or below the predicted percentile. For a 90th percentile, look for about 90%. |
| **Interval or set coverage ◎** | Fraction of true answers inside the predicted region. Check against the chosen coverage level. |
| **Mean width or set size ↓** | How much uncertainty remains. Prefer smaller regions **at comparable coverage**. |

[Ranking](ranking.md#compare-shortlist-lengths) averages over eligible
queries, not rows. In [Online Retail](retail.md#three-slots-or-ten), 1,521 of 3,351 test
shoppers bought something from the catalog. Only those 1,521 contribute to
the six ranking scores. The tuning score is **1 − NDCG@10 ↓** so all searches
minimize a loss. [Coverage](calibration.md#check-coverage-and-size-together)
alone can be misleading: returning every label covers every answer.

With [one hidden visit per query](msweb.md#compare-six-methods), recall
equals hit rate and MAP equals MRR. A match at rank two earns 1 for a hit,
0.631 for NDCG and 0.5 for both reciprocal rank and AP. Try changing the list length.
Or [move a purchase from fifth to seventh](rank-weighting.md#follow-a-lunch-bag):
the hit rate stays the same while NDCG and reciprocal rank fall.

For [two-stage recommendations](candidates.md), measure recall on the
**retrieved pool** and again on the **displayed list**. Keep the same
shoppers and all purchases in both denominators. An item lost during
retrieval cannot be rescued by reranking. For a concrete example of
**more purchases found but fewer buyers reached**, [compare the two
retail searches](hybrid.md#what-counts-as-a-win). Even if two methods
reach the same number of buyers, [do they reach the same people?](buyer-bm25.md#who-gets-a-match)

Try [shopper 2738](buyer-bm25.md#follow-shopper-2738). Both methods
miss the second card game. Does that change recall’s denominator?
In [three small sparse rows](sparse-reports.md#try-three-shoppers),
compare the shopper who bought nothing with the one who got no results.

[Filling empty places](dense-filter.md#how-deep-is-the-gain) gives
another trade-off. Recall can rise as precision falls. One hit in 19
suggestions gives 5.26% precision. Two hits in 50 give 4.00%. If this
shopper bought 29 products, recall rose from 1/29 to 2/29.

## Input distributions

[Total variation](analysis.md#plot-category-shift) measures a change in
category shares. **0%** means the same proportions; **100%** means no
overlap. Compare raw and encoded values to see how much change rare-level
pooling hides. A seasonal holdout can have high TV by design. Use the
task metric to judge prediction quality.

## Speed and memory

| Metric | What it tells you |
| --- | --- |
| **p50 / p95 / p99 latency ↓** | Time for 50%, 95% or 99% of calls to finish. p50 describes a typical call; p99 describes the slow end. |
| **On time ↑** | Share of complete calls finishing at or before a chosen deadline. Compare equal deadlines and batch sizes. |
| **Throughput ↑** | Rows processed per second. One 512-row batch counts as 512 rows but just one request. |
| **Wall time ↓** | Elapsed time for the whole job at a fixed workload. |
| **Peak RAM (RSS) ↓** | Most physical memory the process occupied at once, including libraries and buffers. Compare the same workload on the same OS. |
| **Model size ↓** | Bytes on disk. Loading and running the model can take more memory. |

**Units:** 1,000 microseconds (µs) = 1 millisecond. 1 MiB = 1,048,576
bytes. A **median** is the middle result. A **range** shows the smallest
and largest observations, not a confidence interval.

**Do I count setup?** If you build an index for one batch, time both
steps together. For an existing index, measure each search on its own.
[Try both timers on the same recommendations](indexing.md#compare-nine-rounds).

### Is p99 the slowest call?

Sort 20,000 calls from fastest to slowest. **p99** is the time at
position **19,800**. The last 200 calls can take longer. Some may tie.

<figure class="tr-window" data-percentiles>
<template><!--
{{#include ../benchmarks/results/native-response-2026-12-13.csv:1:1}}
{{#include ../benchmarks/results/native-response-2026-12-13.csv:14:14}}
--></template>
<figcaption>Bike Sharing · 20,000 single-row calls · latency ↓</figcaption>
<div class="tr-cutoffs" role="group" aria-label="Choose a latency percentile"></div>
<div class="tr-tiles" aria-hidden="true"></div>
<p aria-live="polite" aria-atomic="true">p99 was 0.917 µs. The slowest call took 21.958 µs.</p>
</figure>

This is [one recorded Rust CPU run](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/results/native-response-2026-12-13.csv#L14)
(seed 7, trial 1). Its p99 differs from the **1.042 µs** median across
[nine processes](latency.md#native-rust-and-xgboost). Use the same number
of rows per call and the same timing boundaries when comparing runs.

### Did we meet the deadline?

For the [four-shopper parallel search](requests.md#try-a-deadline),
99,428 of 100,416 calls finished within 100 µs. That’s **99.02% on time**
and **988 late calls**. Only six of eight rounds reached 99% on their
own. A median p99 cannot tell you how many calls missed a deadline;
count those calls directly.

### How much RAM should I budget?

The saved Bike Sharing model was about 52 KiB. The process scoring one
row at a time peaked at **4.23 MiB** (median of nine runs). Budget for
the running process, including [timing buffers](predict.md#how-exact-percentiles-fit-in-memory).

For a product search, the index is shared. Each caller also needs
space to score a query and keep the best results. [Change the number
of nonzero cells and the list length](csr-cosine.md#when-does-csr-save-space)
to see which cost changes. If you start with a shopper ID, you can
[reserve the history and profile buffers](live-profiles.md#where-did-the-bytes-go)
once per caller. The total bytes allocated over a pass can exceed
the process peak when each call releases its buffers.

TabRivet reports peak resident set size (RSS) on Linux and macOS and peak
working set on Windows. This measures host RAM, not GPU memory. `null` or
a blank CSV field means the counter was unavailable.
[Compare peak RAM](evaluation.md#peak-ram) · [Explore CPU timings](latency.md) · [Compare training runs](scale.md).
