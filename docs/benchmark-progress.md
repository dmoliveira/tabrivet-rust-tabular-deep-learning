# What six benchmark passes taught us

We trained the same recipes six times. All **1,362 fits** reproduced the
original predictions. So why did one run take 82 minutes of work and
another just 61? Start with one dataset, then check the stage that changed.

**[Explore the interactive charts →](benchmarks/)** Pick a pass,
choose a comparison and select a point on the chart. **Copy link** keeps
the split, measure, reference and pass.

## Why did the running time change?

In pass 004 the 58 successful jobs took **82.4 minutes**. In 006 they
took **61.2**. The 34 main jobs accounted for about 12½ minutes of the
difference, the 23 companion jobs for another 8½ minutes and the
follow-ups for just four seconds. The [job breakdown](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/bench_atlas/cycles/durations.md)
includes preparation, exports and the other engines. The machine also
ran other work. We can locate the difference in the logs, but we can’t
attribute it to a faster Rust release.

For a narrower question, [compare Forest Cover training in 005 and 006](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/benchmarks/?pass=006&vs=005&split=cover&metric=fit#compare).
Switch **Fit clock** from **Elapsed** to **CPU**. Elapsed time measures
the wait for a finished model. CPU time counts the work charged to the
training process. We began recording both clocks in pass 004.

## Where did the memory go?

![Median peak resident memory fell from 3,332 to 677 MiB for M5, 2,267 to 601 for Fashion-MNIST and 2,412 to 1,338 for HIGGS.](assets/atlas-memory.svg)

Each pair ran the old and new implementations on the same input. We
alternated which one went first. The bars show the median for each
implementation. The three experiments measured different processes.

* **M5: score a few groups at a time.** The forecast repeats the last
  week. Scoring it across 42,840 series needed much more memory than
  making it. In [three pairs](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/atlas_temporal/README.md#lower-memory-m5-evaluation),
  the Python evaluation went from 33.98 to 4.74 seconds. All 12 level
  scores matched.
* **Fashion-MNIST: keep pixels as bytes.** Reading images in blocks saved
  memory in [all four pairs](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/bench_atlas/cycles/fashion-scores.md).
  The exported files matched byte for byte. Median preparation time
  rose from 4.73 to 4.94 seconds.
* **HIGGS: skip the column indices on dense data.** Across
  [four pairs](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/atlas_higgs/layout-scores.md),
  [dense rows](features.md#train-directly-on-dense-rows) cut Rust worker
  memory by **44.5%**. All 500,000 test probabilities matched. Fit time
  barely changed.

[Compare HIGGS in 005 and 006](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/benchmarks/?topic=higgs&pass=006).
The green bar measures the Rust worker. The orange one samples the entire
job, including data preparation and two other engines. It went **up**
from 3,315 to 3,544 MiB. Use the first number to size the classifier and
the second to plan a benchmark run, leaving room for peaks between samples.

### Can we avoid a second copy of the text features?

The IMDb and 20 Newsgroups classifiers read only the nonzero values in
each document. The original reader loaded the column numbers and values
separately, then copied them into pairs for training. The new reader
builds those pairs directly in the training buffer.

In [six pairs of fits per dataset](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/bench_atlas/sparse/scores.md),
peak memory fell by **61.7% on IMDb** and **30.3% on 20 Newsgroups**.
All 16-epoch models and predictions matched. The median paired fit time
fell by 41 ms on IMDb and rose by 136 ms on 20 Newsgroups. Extending the
budget to 64 epochs lowered test accuracy on IMDb and macro-F1 on
20 Newsgroups on all three seeds. We kept the 16-epoch budget.
[Compare text training memory across passes](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/benchmarks/?topic=text&metric=train&split=imdb).

## How often should training save a checkpoint?

On Breast Cancer, writing checkpoints and exporting the best model took
0.46 seconds of a typical 0.54-second fit. Over [12 matched pairs](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/bench_atlas/cycles/checkpoints-scores.md),
saving every fifth epoch cut fit time by 70.7%. All 48 pairs across four
splits selected the same models and produced the same predictions.
The [default](config.md#set-the-checkpoint-interval) still saves every epoch. With
`checkpoint_epochs: 5`, an abrupt stop can cost up to four extra epochs
of work. A graceful pause saves immediately.

## Is one engine the best choice?

On the 34 main splits, TabRivet’s mean test score beat XGBoost on **14**,
scikit-learn on **25**, and both on **9**. Those counts held across all
six passes. Repeating the same tests gives us a check on reproducibility,
not six independent samples of model quality.

Try these two cases:

1. [Forest Cover](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/benchmarks/?pass=006&metric=score&split=cover#compare).
   TabRivet beat XGBoost on accuracy on three of three seeds. Switch
   to **Fit RAM**. The median peak was 13.36 MiB versus 919.22 MiB.
   Switch the reference to **scikit-learn**. Ridge fit faster, but its
   accuracy was about 70% versus 86% for the network.
2. [Fashion-MNIST](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/benchmarks/?pass=006&metric=score&split=fashion#compare).
   TabRivet led XGBoost by 0.02 percentage points on average, but won
   only one seed. Resampling the test rows gave
   [a range that included zero](bench-atlas.md#how-much-does-the-test-sample-matter).
   A near tie is a good reason to compare costs.

**Check the mistakes, too.** In a [separate ridge study](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/bench_atlas/ridge/classification-scores.md),
Rust and scikit-learn chose the same class on all 16,604 test rows.
Both missed all 22 ECG5000 examples of a class that appeared just once
in training.

## Can we trust a timing change?

[Follow ECG5000 batches](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/benchmarks/?pass=004&metric=batch&split=ecg&view=bars#compare).
Pass 004 looks alarming: TabRivet took **781 µs** at p95 for 64 rows,
compared with **495 µs** for XGBoost. Yet the median TabRivet call got
faster than in the original study. A few slow calls can move the tail
without moving the middle in the same direction.

We [replayed the same models in alternating order](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/bench_atlas/cycles/native-004-scores.md).
None of the three apparent reversals against XGBoost held up. We kept
the original observations. The replay could not identify what caused them.

**Choose the request size you’ll serve.** In pass 006, TabRivet had
lower warm p95 than both other engines on all 34 splits for a single
row. For [batches of 64 against scikit-learn](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/benchmarks/?pass=006&vs=linear&metric=batch&split=cover#compare)
that fell to **4 of 34**. XGBoost’s main path builds a DMatrix on every
request. Its [in-place interface](bench-atlas.md#does-the-serving-interface-matter)
changed which engine led on some batches in the original comparison.

**For throughput, time all rows.** Dividing a batch p95 by 64 does not
give the average cost per row. In [passes 003–006](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/bench_atlas/cycles/batch/006.md)
batching cost less per row on every seed in every pass for 24 of the
34 native splits. In 006 alone it helped 33 at the median seed. The
exception was IMDb, where each row cost 6.5% more. The measurements
exclude waiting to fill the batch.

## What about recommendations?

**Reuse work that gives the same answer.** On 12.9 million OTTO sessions,
clicks, carts and orders shared the start of each recommendation list.
[Building that part once](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/atlas_temporal/shared-scores.md)
cut generation time by 31.2% across four pairs. Every list position matched.

**Test the cases that actually use a fallback.** Only 36 of 20,000 MovieLens
test ratings involved a new movie. Holding out entire movies revealed
that a viewer’s genre history reduced RMSE from 1.08158 to 1.04890.
Depending on the seed, 120–124 of 459 viewers had higher mean squared
error. That’s why [the genre fallback](ranking.md#rate-a-movie-with-no-history)
is optional.

## Read the original runs

Each pass covered 50 catalogue entries: 44 full-data evaluations, five
parser checks and one unavailable archive. These reports identify the
source revision tested. Times sum successful jobs on a shared host,
excluding setup, failed attempts and gaps. A flag means a cost rose past
[both review thresholds](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/bench_atlas/cycles/README.md#cost-screen)
relative to the original study.

| Pass | Successful minutes | TabRivet flags | Other flags | What to look for |
|---|---:|---:|---:|---|
| [001](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/bench_atlas/cycles/001.md) | 69.0 | 2 | 10 | Two HIGGS retries |
| [002](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/bench_atlas/cycles/002.md) | 65.8 | 2 | 38 | Smaller M5 groups |
| [003](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/bench_atlas/cycles/003.md) | 73.5 | 4 | 45 | Fashion-MNIST byte reader |
| [004](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/bench_atlas/cycles/004.md) | 82.4 | 5 | 41 | First fit CPU clocks |
| [005](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/bench_atlas/cycles/005.md) | 69.9 | 3 | 38 | Energy cooling batch tail |
| [006](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/bench_atlas/cycles/006.md) | 61.2 | 0 | 7 | Dense HIGGS worker |

[Open the charts](benchmarks/) · [Compare the original recipes](bench-atlas.md) ·
[All benchmark studies](evaluation.md) · [Rebuild the charts offline](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/bench_atlas/cycles/README.md#rebuild-the-interactive-charts)
