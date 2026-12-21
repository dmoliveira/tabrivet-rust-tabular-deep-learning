# Benchmarks and results

[Explore six benchmark passes →](benchmarks/) Compare TabRivet
with XGBoost, scikit-learn or another pass. [What we learned](benchmark-progress.md)
walks through three memory savings and a slowdown that didn’t repeat.

On the original Bike split below, TabRivet had lower error than XGBoost.
On the [Bench Atlas calendar-only split](bench-atlas.md), XGBoost beat
the original network. The test windows and features differ. On Iris,
both models got **28 of 30** flowers right, but assigned different probabilities.

**[Compare three engines on Bench Atlas](bench-atlas.md)** by test score,
fit time, warm request latency and peak RAM. Check where a different
representation helped and which prediction paths agreed across versions.

**↓ Lower is better** · **↑ Higher is better** · [Metric definitions](metrics.md)

**Looking for one dataset?** Open the [benchmark atlas](atlas.md) for
rows, targets, missing data, settings, scores, runtime and RAM per fit.
Jump to [classification](atlas-classes.md), [forecasts and counts](atlas-numbers.md)
or [ranking and recommendations](atlas-ranking.md). The atlas runs each
listed recipe once; the comparisons below use repeated seeds or timings.

**[Grouped cross-validation](cross-validation.md#compare-three-training-seeds).**
On Motion, giving each fold equal weight changed mean log loss ↓ from
**0.462930 to 0.454819**. The same rule lowered Cars NDCG@10 ↑ slightly
and raised it on Restaurants. [Inspect all 45 fits](cross-validation.md#count-windows-or-folds)
and the [time, memory and disk costs](cross-validation.md#time-and-peak-ram).

**[Rescore saved predictions](score-folds.md).** Trace a forecast back
to the reading it predicts, or change the length of a recommendation
list. [Try all 15 exports](score-folds.md#try-it-without-training) without
training. Checking and scoring 5,040 Expanding forecasts took a median
5.33 ms through exit and 4.34 MiB peak RAM.

**[When should training stop?](stopping.md)** Requiring a gain above 0.01
saved 137 of 570 epochs. Held-out NDCG@10 ↑ improved on Restaurants and
fell on Cars. To check which epoch you would keep, [replay a saved run](stopping.md#replay-a-saved-run).
On the example log, comparing four rules in one command reduced median wall
time from **34.40 to 8.83 ms**. Peak RAM was about **8.5 MiB** either way.

**[What did four trials miss?](tuning.md#what-did-four-trials-miss)**
Sampling four of twelve restaurant settings reduced median search time
from **6.76 to 2.09 seconds** and peak RAM from **11.94 to 11.61 MiB**.
All three draws fell short of the best mean validation NDCG@10 ↑, by
**0.00584 to 0.02308**. [Change the trial budget](tuning.md#try-another-budget)
and see which model you would serve.

**[Resume or start over?](tuning.md#how-much-work-does-recovery-save)**
With six restaurant fits already saved, resuming reduced median time
from **8.15 to 5.22 seconds** and raised peak RAM from **11.54 to 11.64 MiB**.
Every pair selected the same model. When we included the first session,
splitting the work took longer than one uninterrupted run in four of six pairs.

**[Add two more settings](tuning.md#is-it-faster-to-extend-the-search).**
With four restaurant settings finished, trying six took **1.72 s** by
extension versus **4.19 s** from scratch. Peak RAM rose by **0.03 MiB**.
The new winner scored higher on average but lower for the first seed.
[Compare the models you would serve](tuning.md#does-a-better-mean-give-you-a-better-model).

**[Who gets a vote?](weighted-evaluation.md#which-seed-wins)** On 875
Spambase messages, seed 42 beat 123 on validation log loss ↓ by message
(**0.155052 vs 0.156316**). With one vote per class, seed 123 won
(**0.161220 vs 0.162409**). [Compare the same predictions](weighted-evaluation.md#compare-the-same-predictions)
on Spambase, Airfoil and Digits, including XGBoost and the cost in time and RAM.

**Ranking · [What goes on the first page?](rank-weighting.md)** On
1,521 eligible Retail shoppers, Uniform RankNet reached **0.45724**
mean test NDCG@10 ↑, Swap **0.45666** and XGBoost **0.44389**.
On Microsoft Web, XGBoost led at **0.57141**. Its median serving peak
was **14.66 MiB** versus **7.88 MiB** for Uniform.
[Compare whole-query timings](rank-weighting.md#time-one-query).
On Restaurants, [which model leads depends on the metric](rank-map.md#compare-the-same-predictions).
XGBoost found the first match earlier, but Uniform led on MAP@10 ↑
across **all** matches, **0.86504 vs 0.85751**.

**Serving · [Reuse a ranking session](rank-session.md#compare-one-round).**
On dense Retail queries, session time rose **0.28%** and peak RAM
fell **0.086 MiB** by the paired measures. With hidden vectors already
cached, time fell **36.03%**. All candidate scores matched.
In a [follow-up with the API held fixed](rank-projection.md#compare-the-same-call),
the new CPU loop cut dense Retail session time **42.86%**. Paired
p99 fell **6.979 µs** and peak RAM rose **16 KiB**.
On Web with area IDs, [skipping inactive categories](rank-inputs.md)
cut warm time **43.63%**. Buffers shrank **1,184 bytes** per session,
while paired process peak RAM rose **400 KiB**.

**Default width · [Score one row or a batch](row-projection.md).**
On a single dense Abalone row, warm scoring time fell **10.31%**,
p99 fell **42 ns** and the paired peak RAM change was zero. Across
all 24 dense and sparse workloads, [six had a p99 increase above 5%](row-projection.md#check-the-slow-calls)
despite faster throughput.

**Three models · [Share one input](ensemble-inputs.md).** On Bank
Marketing batches of up to 64 rows, sharing the conversion cut warm
time **21.59%** and p99 **21.38%**. Peak RAM fell **88 KiB**. On
Abalone Scalar, average time improved but p99 rose **12.24%**.

**Three classifiers · [Reuse CSV buffers](ensemble-review.md#did-fewer-allocations-make-scoring-faster).**
Summarizing 24,608 Digits rows took **74,516 → 549 heap requests ↓**.
The same three networks returned identical predictions. Median paired
peak RAM ↓ fell **160 KiB**, while scoring time ↓ changed only **−0.16%**.
None of the 16 workloads met the speedup rule.

**Class suggestions · [Borrow one list](class-speed.md#time-the-same-list).**
For a single MSNBC reader, serving three suggestions took **3.4213 →
2.6588 µs** per warm call ↓. Paired p99 ↓ fell **23.16%** and peak
RAM ↓ fell **450 KiB**. Only 27 of 80 requests met the speed rule.
[Check the Spambase batch](class-speed.md#check-all-80-decisions)
where p99 increased **13.12%**.

**Repeated inputs · [Keep one list per history](row-groups.md#compare-the-batches).**
The three networks scored **8,002** different histories for **37,053**
MSNBC readers in one CSR batch. Retained answer bytes ↓ fell from
**2,667,816 to 936,584**. At 32 readers per batch the largest answer
grew **18.75%**. Top-three hits ↑ stayed at **32,322**.

**Three members · [Share hidden weights](shared-ensemble.md).** On
Digits, replacing three independent fits with one shared network reduced
deployed bytes ↓ from **398,880 to 142,680** and mistakes ↓ from **64
to 60**. Test log loss ↓ rose **8.70%**. On 24,608 validation rows,
median peak RAM ↓ fell **10.141 → 9.805 MiB**. Prediction time fell in
three of six rounds.

**Shared predictions · [Time a call or a batch](shared-speed.md).**
For one calibrated Spambase message in a fitted dense matrix, the
paired warm time fell **8.53%**, short of the 10% target. Median
p99 ↓ went from **3.657 to 3.344 µs**, peak RAM ↓ from **17.260 to
17.223 MiB**. Nine of 55 requests met the speed rule. [Inspect the
three regressions](shared-speed.md#inspect-the-slow-rounds).

**Shared categorical inputs · [Follow a shopper key](shared-categories.md#compare-the-input-buffers).**
Across 30,946 validation pairs, 256-bucket Direct calls allocated
**32,926,544 → 495,136 bytes ↓**. Both builds got **25,679** pairs
right. Peak process RAM ↓ was **10.156 → 10.031 MiB** in one run each.

**Fixed width · [Check a close call](residual-speed.md#compare-the-two-builds).**
Both builds classified **404 of 425** selection messages correctly.
For batches of up to 32, Fixed won six warm rounds but saved **9.90%**,
just under the 10% target. With one sparse message, p99 rose **24.26%**.
Five of 24 affected requests qualified. We kept Generic.

**New review site · [Sentiment Labelled Sentences](sentiment.md#check-both-tests).**
Train on 1,227 Amazon and IMDb sentences. On 999 Yelp sentences,
words-only logistic regression averaged **0.51425 log loss ↓**. Adding
character triples raised its loss to **0.62148**, but lowered ReLU’s
from **0.62982** to **0.57817**. XGBoost with triples led at **0.49100**.
Median fit peaks with triples were **3.84, 6.17 and 18.64 MiB** respectively.
[Compare confident mistakes](sentiment.md#where-the-loss-comes-from).

**Sparse text · [News Aggregator](news.md#check-july-and-august).** Of
422,937 headlines, 253,441 were used to fit each model and 80,508 later
ones to test it. Mean test log loss ↓ over three seeds was **0.444**
for logistic regression, **0.556** for ReLU and **0.614** for XGBoost.
Median training peaks were **36.41, 45.34 and 224.48 MiB** respectively.
[Follow the predictions for one topic](news.md#follow-one-desk).

**[Find another headline about the same event](story-search.md#follow-one-query).**
On a catalog of 64,407 titles, BM25 placed a related title first for
**66.83%** of the 16,100 eligible queries, compared with **65.88%** for
TF-IDF. NDCG@10 ↑ rose from **0.5871 to 0.5958**. The full export took
**766.85 vs 801.92 ms ↓**, at **21.953 vs 22.133 MiB ↓** peak RAM.
For a separate batch of 64 queries, [reopening a saved BM25 index](story-search.md#when-does-saving-pay-off)
cut wall time from **83.16 to 18.58 ms ↓** and peak RAM from **21.891
to 10.789 MiB ↓** compared with rebuilding from the same catalog.

**[Do three Rust BM25 engines agree?](story-engines.md#follow-one-title)**
All three averaged **0.596 NDCG@10 ↑** to three decimals. TabRivet and
`bm25` differed in the order of seven lists; TabRivet and Tantivy
differed on 1,774. Building the full index and exporting 256 queries
took **75.38, 107.97 and 946.41 ms ↓** for TabRivet, Tantivy and `bm25`,
respectively. [Peak RAM ↓](story-engines.md#compare-time-and-memory)
was **25.836, 23.914 and 37.898 MiB**.

**[How much memory does a search index need?](story-build.md#choose-a-limit)**
The 64,407-title BM25 index needs a 6 MiB logical budget. Keeping each
word’s first count inline cut heap requests ↓ from **156,196 to 132,785**.
Peak RAM ↓ went from **22.398 to 22.258 MiB**. No case met both
[speed criteria](story-build.md#compare-time-and-peak-ram).

**[What if only 252 titles are available?](story-filter.md#fill-the-empty-places)**
Dropping unavailable titles from the top ten left **15,468** lists
empty. Ranking available titles first left **157**. On 5,516 queries
with a possible match, NDCG@10 ↑ rose from **0.0668 to 0.6486**.
For the same exact results on all 16,101 queries, supplying available
IDs instead of excluded IDs cut warm time ↓ from **86.23 to 9.39 µs/query**
and peak RAM ↓ from **10.539 to 9.836 MiB**. See the [other list sizes
and precision losses](story-filter.md#how-many-stories-did-we-find).

**[Probabilities and embeddings together](text-pair.md#compare-one-message).**
On 67,257 June headlines, one ReLU 32 call instead of two reduced warm
time from **680.3 to 429.7 ns/message ↓** and p99 from **1,166 to 750 ns ↓**.
Median peak RAM rose from **13.156 to 13.164 MiB ↓**. Both paths
returned identical values on all six text models.

**New settings, same wind tunnel.** On [Airfoil Self-Noise](airfoil.md#what-changed-on-test),
logged inputs reduced mean neural test RMSE ↓ from **2.46 to 2.27 dB**
over 309 readings. One of three seeds drove the improvement. XGBoost
did better with the raw inputs: **3.19 vs 4.11 dB**.

Use [a no-feature baseline](analysis.md#set-a-baseline-before-fitting)
to check the score a constant prediction or a random ranking can reach
on your own split.

## Prediction quality on held-out rows

Native Rust CPU vs XGBoost 3.4.1 trees. Both saw the same features and
splits. Validation picked the best epoch or tree round. The bars show
the **median test score across three seeds** for each metric.

<div class="tr-figures">
<img src="assets/benchmark-bike.svg" alt="Bike test error in rentals per hour, TabRivet vs XGBoost: RMSE 71.03 vs 83.63; MAE 49.03 vs 58.24. Lower is better.">
<img src="assets/benchmark-iris.svg" alt="Iris test log loss, TabRivet vs XGBoost: binary 0.1440 vs 0.2154; multiclass 0.1400 vs 0.2634. Lower is better.">
</div>

### Native regression results

**RMSE ↓** gives large misses more weight. **MAE ↓** is the average
absolute miss. Both use rentals per hour. On the final 2,168 hours,
TabRivet missed by **49 rentals per hour** on average, XGBoost by **58**.
TabRivet’s test RMSE ranged from 69.90 to 74.56; XGBoost scored 83.63
in all three fits.

The earlier 2,208 **validation** hours were easier for both models:
RMSE was 61.29 vs 74.13. We used observed weather for the hour.
This measures estimation given the weather, not advance forecasting.

### Offline classification example

**Accuracy ↑** counts correct labels. **Log loss ↓** penalizes low
probability on the correct answer, especially confident mistakes.
The two models tied on accuracy in every Iris fit. TabRivet’s lower
log loss reflects the probabilities, not extra correct labels. With
30 test flowers, one changed answer moves accuracy by 3.3 percentage points.

<details>
<summary>Test scores by seed, including macro F1</summary>

| Task · metric | TabRivet · seed 7 | Seed 41 | Seed 42 or 2026 | XGBoost · all seeds |
| --- | ---: | ---: | ---: | ---: |
| Bike · RMSE ↓ | 69.90 | 74.56 | 71.03 | 83.63 |
| Bike · MAE ↓ | 47.90 | 49.73 | 49.03 | 58.24 |
| Iris binary · log loss ↓ | 0.1436 | 0.1440 | 0.1553 | 0.2154 |
| Iris binary · macro F1 ↑ | 0.9282 | 0.9282 | 0.9282 | 0.9282 |
| Iris multiclass · log loss ↓ | 0.1493 | 0.1400 | 0.1335 | 0.2634 |
| Iris multiclass · macro F1 ↑ | 0.9327 | 0.9327 | 0.9327 | 0.9327 |

The third seed is 42 for Iris and 2026 for Bike. The tree scores were
identical across seeds. [Macro F1](metrics.md#class-labels-and-probabilities)
gives each class equal weight.

</details>

### One-hour appliance forecasts

[One home, 18,717 targets](energy.md#what-goes-into-one-row). On the
final 3,024 readings, test RMSE ↓ ranged from **80.70 to 83.02 Wh**
for three networks, compared with **105.49 Wh** for XGBoost. But
the average of the last six readings beat every fitted model on
MAE ↓ (**42.41 Wh**). [Step through a spike](energy.md#follow-a-reading)
or [compare all three weeks](energy.md#what-changed-between-weeks).

### Phone motion on new people

[Thirty people, 10,299 windows](motion.md#keep-each-person-in-one-split).
On 2,947 windows from nine test people, all three networks gave lower
log loss ↓ than XGBoost (**0.464–0.522 vs 0.581**). The networks won
two of three on accuracy ↑. [How can more correct guesses cost more?](motion.md#how-can-more-correct-guesses-cost-more)

```sh
cargo xtask signals --archive
```

These two studies use seeds 42, 7 and 123 and the same training-fitted
inputs for each pair. Replay the frozen predictions offline or inspect
[forecast costs](energy.md#time-and-peak-ram) and
[classifier costs](motion.md#time-and-peak-ram) separately.

### What if the same people appear on both sides?

In a [five-fold comparison](folds.md) on the 5,962 training windows,
XGBoost’s accuracy ↑ went from **97.94%** with shuffled rows to
**83.83%** with whole people held out. TabRivet went from **85.50%**
to **82.35%**. The lowest log loss ↓ changed hands. Replay all 60 fits
from their saved probabilities with `cargo xtask folds --archive`.

### Messages and later calls

Compare probabilities with **log loss ↓** and the ordering of positives
with **average precision (AP) ↑**. These are medians across seeds
42, 7 and 123 on the held-out rows.

| Dataset | Test rows | TabRivet loss ↓ | XGBoost loss ↓ | TabRivet AP ↑ | XGBoost AP ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Spambase](spam.md#compare-the-frozen-models) | 855 | 0.22208 | 0.15514 | 0.96864 | 0.98024 |
| [Bank Marketing](bank.md#compare-the-frozen-models) | 8,238 | 0.96205 | 0.94191 | 0.30538 | 0.29298 |

On mail, trees scored better on both measures. Both models still found
**85 spam messages in 85 places** at a [10% review budget](classification.md#how-many-rows-can-you-review)
in every fit. On calls, the ordering varied: the network’s test AP ranged
from **0.299 to 0.427**. Compare with the test subscription share
(**0.308**), the AP obtained by giving everyone one score.

```sh
cargo xtask review-grid --archive
cargo xtask review --archive
```

The first command replays the validation search. The second checks every
prediction against the labels and prints the paired scores, review counts,
time and RAM. [Inputs, seeds and measurement scopes](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#messages-and-later-calls).

### Calibrating a frozen classifier

On 3,010 held-out letters, [temperature scaling](confidence.md) lowered
mean log loss across three seeds by **2.31%** (0.14286 → 0.13957).
Every class rank stayed the same. Brier score worsened slightly on
two seeds. The [single-row measurements](confidence.md#scoring-a-new-row)
show about 0.10 MiB more peak RAM with scaling.

For three members sharing one network, [calibrating the mean](shared-temperature.md)
lowered three-seed test log loss ↓ **4.93% on Digits** and **1.38% on
Spambase**. On Digits, seed 42 got worse. On individual messages,
[paired p99 latency](shared-temperature.md#time-a-prediction) rose
**1.214 µs** with peak RAM near **17 MiB**.

### Neighbor voting and search memory

On [1,797 digits from new writers](digit-votes.md#does-it-work-on-new-writers),
mixing the network and three nearest labels lowered mean log loss ↓ from
**0.15505 to 0.13913**. The tree reference reached **0.13318**.

On a separate [validation comparison](compact-index.md), packing a
96-coordinate search index into signed bytes saved **73% of index
storage**. Of 7,980 predictions over two datasets and three seeds,
one changed class. Check search agreement, probability quality and
whole-process peak RAM on your own data.

### Product recommendations

**Will a shopper buy the same product again?** On 37,060 earlier
pairs, adding [256 hash buckets](hash-buckets.md#compare-the-same-pairs)
lowered TabRivet’s mean test log loss ↓ from **0.451841 to 0.429211**.
Median training peak RAM rose from **10.48 to 12.89 MiB**. Compare
[XGBoost and the cost of each width](hash-buckets.md#time-and-peak-ram).

On [UCI Online Retail](retail.md), the six-input neural ranker improved
held-out **NDCG@10 ↑** from **0.4295** for repeat frequency to **0.4558**.
Higher means purchases appeared nearer the top. All methods ranked the
same 128 products per shopper. Of 3,351 shoppers, 1,521 had a purchase in
that catalog during the test window. This separate study compares three
shopping rules with one validation-selected RankNet model.

**Hit rate ↑** counts shoppers with a match. **Recall ↑** measures the
share of each shopper’s purchases the list found. At three slots, repeats
reached 24 more shoppers, while RankNet had higher mean recall. At ten,
RankNet led on both. The bars span 0–100%.

<div class="tr-figures">
<img src="assets/benchmark-retail-hit-rate.svg" alt="Test hit rate, repeats vs RankNet: 1 slot 42.47% vs 44.84%; 3 slots 66.34% vs 64.76%; 5 slots 74.03% vs 73.37%; 10 slots 81.13% vs 83.37%.">
<img src="assets/benchmark-retail-recall.svg" alt="Test recall, repeats vs RankNet: 1 slot 9.40% vs 10.11%; 3 slots 22.20% vs 22.75%; 5 slots 30.40% vs 31.62%; 10 slots 42.20% vs 45.65%.">
</div>

[Switch methods, list lengths and metrics](retail.md#three-slots-or-ten)
· [Compare runtime and peak RAM](retail.md#cost-of-the-shortlist-report)

### Ask similar shoppers

Add one feature to that same recipe: the share of neighbor weight behind
each product. In a [three-seed comparison](shoppers.md#test-on-later-purchases)
on the **428,928 test candidates**, mean NDCG@10 ↑ rose from **0.45724 to
0.46429**. In a separate timing study, [changing how we find the same
neighbors](shoppers.md#same-votes-less-time) cut median reranking time
for 2,920 validation lists from **118.38 to 76.40 ms** with all products
and **84.38 to 42.64 ms** with up to 50 text matches.

### Search a larger catalog

On **2,877 products**, sparse top-10 search took **30.60 ms** for all
3,138 prior shoppers, versus **106.88 ms** for a dense score matrix.
Median process peak RAM was **10.53 vs 64.83 MiB**. Both returned the
same 31,350 item IDs and scores. On the 128-product catalog, all three
methods took about 2 ms.

<div class="tr-figures">
<img src="assets/benchmark-candidates-time.svg" alt="Search milliseconds for 2,877 products, top 10: dense 106.88, streamed dense 103.40, sparse 30.60. Top 50: 106.24, 96.02, 31.25. Lower is better.">
<img src="assets/benchmark-candidates-ram.svg" alt="Process peak RAM in MiB for 2,877 products, top 10: dense 64.83, streamed dense 30.42, sparse 10.53. Top 50: 64.89, 30.50, 10.55. Lower is better.">
</div>

These are **retrieval** measurements, before the neural ranker. Search
includes dense conversion where needed. Each value is the median of
three fresh processes on an Apple M5 Pro. [Change the catalog, list
length and timer](candidates.md#compare-speed-and-ram) and check what
the list captured on validation.

### Build a product graph

Find products with [shared buyers](related.md). With ten links per
product, **dense was faster on 128 products**. At 2,877 products, sparse
construction took **25.61 vs 34.29 ms** and used **63% less peak RAM**.
The graphs and all 147,435 candidate scores matched.

<div class="tr-figures">
<img src="assets/benchmark-related-time.svg" alt="Graph time in ms for ten links, dense vs sparse: 128 items 0.21 vs 0.58; 2,877 items 34.29 vs 25.61. With 50 links: 0.24 vs 0.63 and 34.41 vs 26.36. Lower is better.">
<img src="assets/benchmark-related-ram.svg" alt="Peak process RAM in MiB for ten links, dense vs sparse: 128 items 7.20 vs 7.20; 2,877 items 49.77 vs 18.19. With 50 links: 7.38 vs 7.42 and 50.83 vs 20.31. Lower is better.">
</div>

These five-run medians time **building the graph**. Peak RAM covers
the full process, including retrieval and validation. [Inspect the
individual runs](related.md#time-the-graph-and-measure-ram) or see
[how to skip the graph entirely](related.md#when-you-only-need-history).

[Weighting shared buyers with BM25](buyer-bm25.md) raised October–November
NDCG@10 ↑ from **0.22279 to 0.22835** on 2,877 products. In the top ten,
81 buyers gained a first-time match and 83 lost their last one. We kept
cosine. [Compare graph time and peak RAM](buyer-bm25.md#time-and-ram)
for these two rules on the same inputs.

### Combine two searches

On **2,877 products**, [hybrid retrieval](hybrid.md) raised validation
recall@50 from **31.58% for text to 35.96%** even after matching each
shopper’s list length. Recall ↑ averages the fraction of purchases
found per buyer. Hybrid reached 1,170 buyers with up to 50 slots. The
buyer graph alone reached 1,147 but found 129 more individual purchases.

<div class="tr-figures">
<img src="assets/benchmark-hybrid-time.svg" alt="Median retrieval milliseconds for text, buyers and hybrid. 128 products: 11.25, 8.27, 28.25. 2,877 products: 111.84, 157.50, 320.81. Lower is better.">
<img src="assets/benchmark-hybrid-ram.svg" alt="Peak process RAM in MiB for text, buyers and hybrid. 128 products: 7.97, 7.20, 10.44. 2,877 products: 21.27, 19.67, 24.22. Lower is better.">
</div>

These three-run medians cover retrieval for **all shoppers** before
RankNet, including both searches for the hybrid. Use the text baseline
from the same study. [Compare the three windows, individual runs and
catalog coverage](hybrid.md#what-counts-as-a-win).

### Share scores across searches

When a product came from several searches for the same shopper, we
computed one RankNet score and used it in each list. On the 128-product
catalog, ranking time ↓ fell from **55.84 to 25.78 ms**. Process peak
RAM ↓ was **10.79 vs 10.77 MiB**. With no overlap, median wall times
were within 0.02 ms. [Compare the three controls](candidates.md#rerank-several-pools-together)
or [try the lists yourself](repeats.md#let-ranknet-fill-the-shelf).

### When purchases get older

On 2,877 products in October–November, a [60-day half-life](decay.md)
raised the number of buyers with a first-time hit@10 from **34 to 71**.
Mean NDCG@10 ↑ fell from **0.35468 to 0.34266**. The paired 95% interval
for the difference was −0.01739 to −0.00670. Peak process RAM ↓ rose by
a paired median of **3.54 MiB**. Try `cargo xtask decay --archive`.

In a separate [hybrid search](hybrid-age.md), weighting recent days
only in the text query raised recall@50 ↑ by **0.88 percentage points**
on 2,877 products but lowered it by **0.72 points** on 128 products.
Weighting both searches missed the planned NDCG@10 improvement. Check
the two catalogs with `cargo xtask hybrid-age --archive`.

### When only some products are available

On 2,877 products, [restricting both searches before the vote](hybrid-stock.md)
raised recall@50 ↑ from **1.90% to 4.15%**. The average list grew
from 12.5 to 49.4 products. With [equal space for each buyer](hybrid-stock.md#give-both-lists-the-same-space),
recall was **1.90% vs 1.98%**. The paired 95% interval for the change
in NDCG@10 ↑ included zero. Warm time ↓ increased **33.74%** and
peak RAM ↓ changed by **−0.016 MiB** at the paired median.

With [one dense cosine search](dense-filter.md#how-deep-is-the-gain)
and a different rule (sold last week, never bought by this shopper),
every surviving product kept its rank in the filtered list. Filling the
remaining places found **1,134** more purchases with Float32. Only **four**
were in the first ten places. Run `cargo xtask dense-filter --archive`.

For the same rankings, [keeping ready-made profiles in CSR](csr-cosine.md#compare-two-serving-paths)
cut peak RAM ↓ from 54.22 to 16.67 MiB on the large Float32 catalog.
In a separate comparison, [building the query on demand](live-profiles.md#does-reusing-the-buffers-help)
with reusable buffers eliminated request-time allocations. Warm time ↓
fell 3.11% in pairs, below the 10% target. Replay the two studies
with `cargo xtask csr-cosine --archive` and `cargo xtask live-profiles --archive`.

On another host with ready-made profiles, [looking up products by word](inverted-cosine.md#when-does-the-switch-pay-off)
cut paired warm time ↓ by **24.93%** on 2,877 products at Float32.
The paired peak RAM change was **+0.146 MiB**. Check the four workloads
with `cargo xtask inverted-cosine --archive`.

### Variety within a list

All 128 products appeared somewhere across the 2,920 validation lists.
[Penalizing similar descriptions](diversity.md#move-the-red-clock) by
up to eight ranks lowered mean text overlap ↓ **0.11951 → 0.10117**,
but validation NDCG@10 ↑ fell **0.51305 → 0.50712**. Caching the text
cosines and using four threads cut median time for six reranks from
46.91 to 4.78 ms. Peak process RAM rose from 8.30 to 8.78 MiB.

### Reuse the catalog across batches

Keep the recommendations fixed. How much does it cost to run the same
search again? All three methods build the text lookup and buyer graph
once. **Matrices** stores both sets of lists before combining them.
The **1-thread** and **4-thread** indexes combine them per shopper.

<div class="tr-figures">
<img src="assets/benchmark-index-reuse.svg" alt="Repeat search in ms, matrices, one and four threads. 128 products: 17.55, 14.34, 4.82. 2,877 products: 152.35, 199.78, 63.19. Lower is better.">
<img src="assets/benchmark-index-ram.svg" alt="Peak process RAM in MiB, matrices, one and four threads. 128 products: 11.02, 7.25, 8.20. 2,877 products: 26.52, 18.33, 20.20. Lower is better.">
</div>

Four threads had the fastest repeat in **7 of 9 rounds** for 2,877
products. The one-thread index used the least RAM in all nine but was
slower than separate matrices at the median. These are full batches of
3,138 shoppers. [Compare build, first search, repeats and wall time](indexing.md#compare-nine-rounds)
or run `cargo xtask index` on the bundled catalog.

### Time incoming requests

We kept half the shoppers out of the buyer graph and used their
earlier purchases as queries. A **session** reuses one caller’s
temporary buffers. For a single shopper it reduced p50 on both
catalogs with nearly identical peak RAM. Every product and score matched.

<div class="tr-figures">
<img src="assets/benchmark-requests-p50.svg" alt="Single shopper p50 in microseconds, serial vs session: 128 products 2.83 vs 2.27; 2,877 products 14.85 vs 13.65. Lower is better.">
<img src="assets/benchmark-requests-p99.svg" alt="Single shopper p99 in microseconds, serial vs session: 128 products 6.54 vs 5.75; 2,877 products 40.67 vs 38.40. Lower is better.">
</div>

For four shoppers, four threads beat the session on 2,877 products
but lost on 128. [Count late requests across eight rounds](requests.md#try-a-deadline)
or run `cargo xtask requests --archive 128 --deadline-us 20`.
For the [paired index comparison](shelves.md#compare-a-pair), use
`cargo xtask request-speed --archive`. Each round times both versions
on identical histories; peak RAM covers the whole process.

### Rank without intermediate files

For the **128-product** catalog, all three paths returned the same
RankNet scores and item order within each pool. CSV writes features
and reads ranked results back. Direct passes dense product features
in memory. Sparse also keeps the descriptions in compressed sparse rows.

<div class="tr-figures">
<img src="assets/benchmark-rerank-time.svg" alt="Ranking time in ms for CSV, direct and sparse: pool 10, 41.22, 7.10, 5.51; pool 50, 93.95, 25.25, 17.77; all 128, 230.31, 71.77, 48.11. Lower is better.">
<img src="assets/benchmark-rerank-ram.svg" alt="Peak RAM in MiB for CSV, direct and sparse: pool 10, 8.03, 7.70, 7.73; pool 50, 9.02, 8.61, 8.50; all 128, 7.34, 6.92, 7.12. Lower is better.">
</div>

Ranking time starts after retrieval and includes collecting the scored
lists for **2,920 shoppers**. Peak RAM covers the entire process.
With 50 candidates the sparse path also cut **end-to-end** time from
106.61 to 30.43 ms vs CSV. These are three-run medians on an Apple M5 Pro.
[Compare individual runs, validation quality and temporary storage](candidates.md#time-the-ranking-step).

### Next-section recommendations

On [MSNBC click paths](clicks.md), top-three accuracy rose from **85.62%**
for a two-section rule to **87.27%** for the neural model. That’s **614 more
matches** across the same 37,276 test visitors. The network gained 628
matches when readers changed sections but lost 14 on repeats.
[Compare one slot with three](clicks.md#who-benefits-from-three-slots)
or [check inference time and peak RAM](clicks.md#runtime-and-peak-ram).

On **validation**, a [blend with click-history counts](suffix.md)
lowered mean log loss ↓ from **1.10117 to 1.09395** across three network
seeds. The blend got more first choices right overall on every seed,
but fewer on switches for two of the three. The same validation visitors
guided the choice of history length, smoothing strength and weight.

[Giving each current section equal training weight](sections.md) raised
mean **test log loss per section ↓** from **1.17117 to 1.17973** for
TabRivet and **1.15388 to 1.17578** for XGBoost. Both improved in four
sections, with only `msn-sports` in common. [Compare all 17 sections](sections.md#follow-one-section)
or [see fit and prediction costs](sections.md#time-and-peak-ram).

### Recover an unordered visit

On [Microsoft Web](msweb.md), RankNet found **2,665 of 3,453** hidden
areas in ten slots. Co-visit cosine found **2,614**, but confidence
ranked matches earlier on average. **NDCG@10 ↑** rewards early hits.
**Hit rate@10 ↑** counts a hit in any of the ten positions.

<div class="tr-figures">
<img src="assets/benchmark-web-ndcg.svg" alt="Test NDCG@10: popularity 0.4066, text 0.0764, co-visits 0.5181, confidence 0.5298, hybrid 0.3970, RankNet 0.5575.">
<img src="assets/benchmark-web-hit.svg" alt="Test hit rate@10: popularity 63.39%, text 14.28%, co-visits 75.70%, confidence 74.83%, hybrid 67.54%, RankNet 77.18%.">
</div>

These are the same visitors and unseen areas for all six methods. We
[selected eight inputs on validation](msweb.md#which-features-helped)
and evaluated the first declared seed. [Check who gained or lost](msweb.md#who-gained-and-who-lost)
or [compare batch sizes and peak RAM](msweb.md#time-and-peak-ram).

With [one vote per visitor](peer-votes.md), the new ranker found **2,737**
hidden areas on the same test queries. NDCG@10 ↑ rose from 0.5575 to
0.5710. In six paired runs, median time to rank and write the lists
rose from 375.51 to 382.56 ms and peak RAM from 7.96 to 7.97 MiB.
Run `cargo xtask votes --archive --slots 3` to compare shorter lists offline.

## What happens when training labels are wrong?

In a [validation-only stress test](robust.md), we multiplied every
twentieth training target by ten. We kept the validation labels and
all input columns fixed. Each value is **mean validation RMSE ↓**
across the same three seeds. Lower is better within each row.

| Altered training table | MSE | Huber δ 0.25 | Huber δ 0.5 | Huber δ 1 | XGBoost |
| --- | ---: | ---: | ---: | ---: | ---: |
| Abalone · rings | 4.3234 | **2.0863** | 2.1327 | 2.2977 | 5.3371 |
| Auto MPG · mpg | 9.2909 | 4.5552 | **4.0921** | 4.1823 | 8.1389 |

Squared error won on both original tables. [Compare individual seeds](robust.md#compare-the-same-validation-rows)
or [check request latency and peak RAM](robust.md#time-and-peak-ram).
Run `cargo xtask robust --archive` to verify all 60 sets of predictions.

The table uses the standard deviation of the training labels. In the
[paired scaling study](scaling.md), using the median and interquartile
range lowered mean RMSE on altered shells at δ 0.25 but raised it on
altered cars at δ 0.5. Check both the scale and the loss.
To hold the error size fixed, compare the models at [one ring or one
mpg](scaling.md#hold-the-cutoff-at-one-ring). The direction still differed
between datasets, with all three seeds in agreement on each.

## Inference speed

**p99 latency ↓** is the time within which 99% of warm calls finish.
**Throughput ↑** counts rows processed per second. A 512-row batch
is one call. Compare bars within the same panel.

<div class="tr-figures">
<img src="assets/benchmark-latency.svg" alt="Warm single-row p99 in microseconds, TabRivet vs XGBoost: binary Iris 0.292 vs 6.291, multiclass 0.334 vs 10.541, Bike Sharing 1.042 vs 64.875.">
<img src="assets/benchmark-throughput.svg" alt="At 512 rows per call, million rows per second, TabRivet vs XGBoost: binary Iris 4.473 vs 4.850, multiclass 3.874 vs 1.685, Bike Sharing 1.149 vs 0.129.">
</div>

TabRivet had lower single-row p99 on all three tasks. At 512 rows per
call, **XGBoost processed more binary Iris rows per second**. TabRivet
processed more on the other two tasks.

These are separate timings on repeated **validation** rows. Each value
is the median of nine processes on one Apple M5 Pro thread. Timers
exclude CSV parsing, startup and networking. [Change batch sizes and
inspect the p99 ranges](latency.md#native-rust-and-xgboost).

For text, [compare encoding with a complete CSV export](latency.md#how-much-does-word-lookup-cost).
On 67,257 headlines, median encoding time fell from **69.96 to 19.56 ms**
and CSV export from **112.45 to 60.94 ms**. On six invented examples
the words-only file took longer to export.

## Peak RAM

[Saving and loading a sparse model](bundles.md#measure-save-and-load)
used less peak RAM on three of four synthetic models. With 100,000
words and 256 hidden units, loading fell from **205.83 to 107.45 MiB**.
Checking the same file without keeping its weights needed **11.01 MiB**.

[RankNet training on five datasets](rank-pairs.md#training-time-and-peak-ram)
compares two changes to the same CPU trainer. Retail’s median paired
fit time fell by **99.97 ms**. Peak RSS fell by **0.52 MiB** on lists of
65,536 candidates but rose by **0.05 MiB** on Cars.

For a [fixed-order training comparison](packing.md#process-time-and-peak-ram),
compare the packed and dense shuffle buffers on five workloads. The
tables distinguish configured bytes, process peaks and elapsed time.

**Peak RSS ↓** is the most RAM the whole process occupied at once.
It includes libraries, data buffers and the model. Each panel has its own
scale. Training and inference ran in separate processes on one Apple M5 Pro
thread.

<div class="tr-figures">
<img src="assets/benchmark-fit-ram.svg" alt="Peak training RAM in MiB, TabRivet vs XGBoost: binary Iris 4.52 vs 7.09, multiclass 4.55 vs 8.31, Bike Sharing 13.33 vs 66.30.">
<img src="assets/benchmark-inference-ram.svg" alt="Peak single-row inference RAM in MiB, TabRivet vs XGBoost: binary Iris 2.45 vs 5.69, multiclass 2.47 vs 6.44, Bike Sharing 4.23 vs 28.72.">
</div>

- **Training:** Median of three fresh fits per model, one per seed.
  Measured through validation and saving, before exporting predictions.
  TabRivet streamed CSV; XGBoost built dense matrices from prepared inputs.
- **Inference:** Median of nine fresh processes per model from the timing
  run above. On Bike Sharing, increasing the batch from one row to 512
  raised TabRivet’s peak from **4.23 to 4.92 MiB**.
  [Compare all batch sizes](latency.md#peak-ram-by-batch-size).

### What changed on Bike Sharing?

Reusing the shuffle buffer across epochs reduced TabRivet’s median peak
from **195.20 to 13.33 MiB** (93% lower). Before and after, each seed
produced the same validation predictions, best model and checkpoint
contents. The smaller Iris fits stayed near 4.5 MiB.

| Bike seed | Epochs run | Before ↓ | After ↓ |
| ---: | ---: | ---: | ---: |
| 7 | 31 | 195.20 MiB | 12.77 MiB |
| 41 | 36 | 225.50 MiB | 13.33 MiB |
| 2026 | 23 | 146.56 MiB | 13.59 MiB |

These are process peaks on one Mac. The epoch counts include the ten
epochs of patience after the best checkpoint. Measure your own
[training](training.md#reading-logs) and [scoring](predict.md#in-process-latency)
commands to size a deployment.

The benchmark itself can use RAM. On MSNBC, [counting common response
times](latency.md#timing-millions-of-calls) lowered the CLI peak from
**17.61 to 8.11 MiB** at 969,176 calls. The model and predictions matched.

## Training at scale

On four CPU threads, going from 1 million to 100 million generated rows
raised peak process memory from **19.45 to 20.34 MiB**. The largest run
took 86.93 seconds. A second run paused halfway and finished with
identical model and checkpoint digests. [See the throughput and memory
charts](scale.md#native-rust-replay).

On the same 100M-row file, [summarizing the inputs](analysis.md#speed-and-peak-ram)
on one thread took **18.05 s** and peaked at **7.80 MiB** (three-run medians).
The scan reads both CSVs without fitting the model.

## What changes in other tasks?

These native CPU examples use the [bundled recipes](recipes.md).
Compare each result with its own baseline or target.

| Example | Result | How to read it |
| --- | --- | --- |
| [Fuel economy](recipes.md#predict-a-number) · validation | RMSE ↓ 11.86 → 4.17 mpg | Predicting the training mean missed by more on 58 newer cars. |
| [Letter Recognition](classification.md#shortlist-three-letters) · test | Top-1 ↑ 95.85% · top-3 ↑ 99.50% | Three guesses included the answer for 110 more letters out of 3,010. |
| [Failure alerts](decisions.md) · synthetic test | Cost ↓ 183 → 63 | With a miss priced at ten false alarms, the new rule caught 13 more failures and raised 10 more false alarms. |
| [Restaurants](ranking.md#does-re-ranking-help) · test | NDCG@10 ↑ 0.8479 → 0.8481 | RankNet barely improved on venue ID order across 26 eligible diners. |
| [Abalone](calibration.md#check-coverage-and-size-together) · test | Mean width ↓ 6.70 → 5.77 rings | Both intervals covered at least 90% of the 664 shells. The narrower method missed three more. |

## Reproduce the comparison

```sh
cargo xtask verify
cargo xtask compare --task binary
```

The second command generates an offline `report.html` in a new
`runs/compare.*/` folder. It times Rust locally and labels the archived
XGBoost validation reference. To refit **both** models and measure test
quality, replace `PATH` with the official XGBoost 3.4.1 shared library:

```sh
cargo xtask compare --xgboost PATH --quality-only --include-test
```

| Data | Train / validation / test | Seeds | TabRivet budget |
| --- | --- | --- | --- |
| Iris · 4 measurements | 90 / 30 / 30 | 7, 41, 42 | 50 epochs, patience 8 |
| Bike Sharing · 61 inputs | 13,003 / 2,208 / 2,168 | 7, 41, 2026 | 80 epochs, patience 10 |

Bike validation covers July–September 2012 and test covers October–December.
The target is `cnt`. We excluded `casual` and `registered` because their
sum gives the answer.
XGBoost used histogram trees, learning rate 0.05, up to 2,000 rounds and
patience 50. The training budgets differ. Three seeds measure variation
on one split, not across populations.

- [Quality records](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/results/native-quality-2026-12-14.json) · Rust `c58dc89`, 14 December 2026. Per seed, `quality` is validation and `test` is the holdout.
- Training RAM [before](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/results/native-fit-ram-75510fc.csv) and [after](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/results/native-fit-ram-5199d9a.csv) · Rust `75510fc` and `5199d9a`, 14 December 2026. Refit with `--quality-only` and omit `--include-test`.
- [Timing records](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/results/native-response-2026-12-13-summary.csv) · Rust `25b1691`, 13 December 2026. XGBoost used its direct dense API. New local timing runs construct a `DMatrix` per request.
- [Full protocol and software requirements](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md) · The paired runs used an Apple M5 Pro, macOS, Rust 1.100.1 and one compute thread.

## Earlier LibTorch results

The **13 December LibTorch trainer** comparison below also included
CatBoost and LightGBM. These are separate fits. Some rounded values
match the native Rust results above. Errors are rentals per hour.

| Model | Validation RMSE ↓ | Test RMSE ↓ | Test MAE ↓ | Test RMSE range |
| --- | ---: | ---: | ---: | ---: |
| TabRivet | 61.29 | 71.03 | 49.03 | 69.90–74.56 |
| CatBoost | 67.89 | 72.39 | 49.41 | 71.55–75.39 |
| LightGBM | 79.72 | 82.59 | 58.75 | 82.59 |
| XGBoost | 74.13 | 83.63 | 58.24 | 83.63 |

The gap between TabRivet and CatBoost narrowed on test data. Their ranges
overlap, and CatBoost scored better for seed 41. There is no basis here for a
general speed or accuracy claim. Each model had its own budget. All selected
a checkpoint by validation RMSE. All saw the same 61 columns. TabRivet also
standardized its inputs and added a missingness indicator per column.

The [Bike Sharing CSV](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/results/bike-2026-12-13.csv) includes every seed and selected iteration.
A second run in a clean pinned environment reproduced all 24 records exactly.
The CLI used 64 hidden units, one residual block, at most 80 epochs and
patience 10. The tree models used a learning rate of 0.05, at most 2,000
rounds and patience 50. Keep this historical test window out of further tuning.

The [earlier Iris CSV](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/results/iris-2026-12-13.csv) records log loss, accuracy, macro F1 and selected iterations.
Both models again classified 28 of 30 test rows correctly per task and seed.

The examples use [UCI Iris](https://archive.ics.uci.edu/dataset/53/iris)
by R. A. Fisher, under CC BY 4.0. See the split and attribution in the source
directory `examples/iris/`.

## Device and recovery checks

The [native CLI workflow](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/actions/runs/49088728421) passed on Ubuntu 24.04 x86-64,
macOS 15 arm64 and Windows Server 2025 x64. Each runner exercised both
the standalone Rust build and the LibTorch training CLI, including exact
checkpoint recovery and evaluation with a fixed CPU thread count. Windows
ran the full suite in release mode and passed the CPU gradient check. The
Linux job also verified the saved benchmark records and the Lean proofs.

The local CLI checks used the standalone LibTorch 2.15.0 runtime,
Rust 1.100.1 and the locked dependencies. Local Linux transfer tests
ran in an emulated x86-64 Debian container on an Apple M5 Pro. Those
measurements do not establish native x86-64 throughput.

| Check | Result |
| --- | --- |
| CPU on macOS and Linux, MPS on macOS | Stopping at update 7 and resuming to update 20 matched each backend's uninterrupted regression run. Both saved bundles matched in metadata and tensor bytes. |
| macOS process signals | Both SIGINT and SIGTERM produced a resumable checkpoint on a million-row fixture. After restart, the model and optimizer digests matched the uninterrupted run. Cancelling preflight left no run directory. |
| CPU versus MPS, trained separately on Iris | No different predicted labels among the 30 test rows of either task. Maximum absolute probability differences were 4.1 × 10⁻⁸ for binary and 1.7 × 10⁻⁷ for multiclass. |
| Resume on another device | A multiclass run paused after seven MPS updates, continued on CPU and classified 28 of 30 test flowers correctly. |
| macOS training, Linux CPU scoring | The multiclass model scored 28/30 on both. The seed-7 Bike Sharing validation RMSE differed by less than 0.000001 rentals per hour. |
| Linux CPU training, macOS scoring | The Linux Iris model scored 28/30 on both platforms. |

Reproduce the process-level checks with `cargo xtask check` and the
[device tests](contributing.md#work-locally). To test transfer, train with `--device mps
--max-steps 7` and resume with `--device cpu`. Expect floating-point
differences between backends. For warm prediction timing, see
[in-process latency](predict.md#in-process-latency).

<details>
<summary>Preliminary Bike Sharing reference models and preprocessing</summary>

## Preliminary reference models on Bike Sharing

**Question.** How difficult is it for a small feed-forward network to compete
with the tree libraries on a mixed table? Predict the hourly number of rentals,
given the calendar and the observed weather for that hour. This is conditional
regression. A forecast made in advance would need weather forecasts or
features already known at prediction time.

| Reference estimator | Validation RMSE ↓ | Validation MAE ↓ | RMSE range over seeds |
| --- | ---: | ---: | ---: |
| Training mean | 260.65 | 197.83 | 260.65 |
| Ridge | 145.90 | 111.30 | 145.90 |
| scikit-learn MLP, cap 150 epochs | 83.60 | 58.29 | 79.20–84.97 |
| scikit-learn MLP, cap 500 epochs | 79.10 | 53.97 | 71.70–79.39 |
| XGBoost | 77.39 | 53.68 | 77.39 |
| LightGBM | 88.48 | 65.67 | 88.48 |
| CatBoost | 70.27 | 48.52 | 68.52–70.40 |

Values are medians in rentals per hour. A single value in the last column means
all three runs agreed to the precision shown. The second MLP experiment followed
three training-limit warnings. With the higher cap, the fits stopped at 203, 189
and 182 epochs. **Keep the best validation checkpoint and report several seeds.**
An unusually favorable run would have made the gap to CatBoost look much smaller.

The comparison used common one-hot inputs, different default compute budgets
and one validation window. It does not test native categorical support,
establish a general ordering or measure the Rust model. During this
preliminary experiment the final holdout stayed sealed. It was scored
only after fixing the separate comparison protocol above.

### Reproduction record

1. Use H. Fanaee-T, [Bike Sharing](https://archive.ics.uci.edu/dataset/275/bike-sharing-dataset)
   (UCI, 2013, [DOI](https://doi.org/10.24432/C5W894), CC BY 4.0). See also
   Fanaee-T and Gama, [Event labeling combining ensemble detectors and background knowledge](https://doi.org/10.1007/s13748-013-0040-3).
   Read only `hour.csv` from the [original archive](https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip).
   Count the file records directly. The measured file contains **17,379** rows.
2. Preserve file order. Use dates before 2012-07-01 for training (13,003),
   July through September 2012 for validation (2,208) and October through
   December 2012 for the reserved test (2,168). Never split randomly by hour.
3. Predict `cnt`. Exclude `casual` and `registered` because their sum gives
   the answer. Exclude `instant` and use `dteday` only for splitting.
4. On training rows fit a dense `OneHotEncoder(handle_unknown="ignore")` to
   `season, yr, mnth, hr, holiday, weekday, workingday, weathersit`, in that
   order. Append `StandardScaler` outputs for `temp, atemp, hum, windspeed`.
   The combined array has 61 float64 features. Reuse both fitted transforms.
5. Use seeds 7, 41 and 2026, one CPU thread per estimator and the library
   defaults except as described here. Compare `DummyRegressor(strategy="mean")`,
   `Ridge(alpha=1)`, `XGBRegressor`, `LGBMRegressor` and `CatBoostRegressor`.
   Set their supported random seeds. Disable CatBoost file writing and verbose
   output. For `MLPRegressor` use widths (64, 32), `n_iter_no_change=15`
   and the two iteration caps. Wrap it in `TransformedTargetRegressor` with a
   training-only `StandardScaler`. Score predictions in original units without
   clipping. Take separate medians of RMSE and MAE.

| Input | SHA-256 of the original bytes |
| --- | --- |
| Archive | `b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401` |
| hour.csv | `e03de4ee4ef4dc376ac6e04bf829673c6269e8eba5c60fa121640fa2f829504f` |

Measured on 13 December 2026 on Apple Silicon, macOS arm64, Python 3.12.16,
NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2, scikit-learn 1.10.0,
XGBoost 3.4.1, LightGBM 4.7.0 and CatBoost 1.2.10.

</details>

<details>
<summary>Early LibTorch runtime checks</summary>

<a id="native-runtime-checks"></a>

## Early LibTorch runtime checks

These preliminary checks preceded CLI development. They used the published
[tch 0.27.0 crate](https://crates.io/crates/tch/0.27.0) and the LibTorch
shipped with PyTorch 2.15.0 on one Mac. The later CLI tests above use the
standalone native runtime.

| Check | Observed result | Consequence |
| --- | --- | --- |
| Upstream CPU tests | 51 passed across data, neural networks, serialization and variable storage, including two SafeTensors round trips. | The binding is viable for an initial trial. Full-state recovery still needs its own test. |
| Unmodified upstream `basics` example | It detected MPS, then panicked when querying the cuDNN version on a host without CUDA. | Guard device-specific queries. An unavailable accelerator must yield an actionable error. |
| Isolated native probe | A temporary copy of the example skipped the CUDA version calls, put a float32 scalar on MPS and evaluated the derivative of `x² + x + 36` at 2. Value 42, derivative 5. The process loaded LibTorch without loading libpython. | Allow an optional Python wheel as a development source of native libraries. Verify a standalone runtime separately on a clean machine. |
| Python PyTorch operator comparison | CPU and MPS matched within absolute tolerance 1e-5 and relative tolerance 1e-4 on a tiny embedding, layer norm, matrix multiply, binary loss and backward pass. | Test the actual model and optimizer on every target. This probe establishes neither speed nor full operator coverage. |

To repeat the upstream tests, unpack the crate, use its lockfile and point the
build and dynamic linker at matching LibTorch libraries. From that crate's root
run the following command.

```sh
cargo test --locked --test data_tests --test nn_tests \
  --test serialization_tests --test var_store -- --test-threads=1
```

</details>

<details>
<summary>Proposed workloads and comparison rules</summary>

## Proposed benchmark suite

| Workload | Data and split | Primary and diagnostic metrics |
| --- | --- | --- |
| Offline CI | Generated nonlinear numeric data, missing values, categories and grouped relevance. Pin inputs and expected cases. | Finite gradients, loss improvement, reload parity, restart and negative tests. |
| Binary and multiclass | [Digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html), even vs odd and all ten classes. Fixed stratified train, validation and test IDs. | Log loss, ROC-AUC for binary, accuracy, macro F1 and confusion matrix. |
| Mixed regression | Bike Sharing, split above. Include a separate run with each model's native preprocessing. | RMSE, MAE, R² and errors by hour and working day. |
| Larger binary classification | [HIGGS](https://archive.ics.uci.edu/dataset/280/higgs), 11 million rows. Keep the official final 500,000 for test and carve validation from the earlier rows. | Log loss, ROC-AUC, time to a fixed quality, peak resident memory and rows/s. |
| Learning to rank | [MSLR-WEB10K](https://www.microsoft.com/en-us/research/project/mslr/), official Fold 1 initially, all folds for public comparisons. Use the author's access terms. | Macro NDCG@10 per query, MAP@10 with explicit relevance cutoff, excluded query counts and queries/s. |
| Scale only | Reproducible generated Parquet shards at 1M, 10M, 100M and 1B rows. Include skew, nulls, long category tails and a greater-than-32-bit logical row-count test. | I/O, sustained training rows/s, peak host and device memory, checkpoint pause, recovery time and cost per million examples. |

Data downloads should be explicit. Record source, revision, license, hash,
column meanings and split IDs with every recipe. Make all required pull-request
checks work offline once dependencies have been fetched. Keep large files,
raw records and private data outside Git.

### Fair comparison protocol

- Always include [XGBoost's decision-tree booster](https://xgboost.readthedocs.io/en/stable/parameter.html)
  (`booster="gbtree"`) in model comparisons. Report its scores alongside
  TabRivet on the same features, splits, seeds and metrics. Use identical
  query groups for ranking. Disclose differences in training budgets.
- Freeze test sets before feature selection. Split by entity or time when the
  task requires it. Fit all transforms inside each training fold. Compare
  default recipes and separately compare equal wall-clock tuning budgets.
- Publish the same data, splits and resource limits for every model. Record
  CPU threads, hardware, device libraries, precision, commits, data fingerprints,
  configuration, trial failures and seeds. Report median and spread across at
  least three seeds. Include preprocessing in end-to-end time.
- Report scan-only, one training epoch and full convergence separately. A
  billion-row scan is evidence about I/O. A billion-row training claim also
  needs an optimizer run, scored validation, checkpoint and tested recovery.
- Measure single-row and batch inference separately. Report warm and cold
  latency, concurrency, duration, payload width, throughput, p50/p95/p99,
  memory and failures. Include parsing and feature transforms in service tests.
- Calculate streaming reductions over all samples. For large exact AUC use a
  spillable sort. Label a histogram estimate with its bin count and compare
  error against exact scores on small data. Never average per-batch AUC.

</details>
