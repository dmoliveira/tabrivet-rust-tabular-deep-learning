# Three predictions from one file

On 1,797 handwritten digits, a smaller model made **four fewer mistakes**
than three separate networks. It took **142,680 bytes** instead of
**398,880**. Why would we keep the larger set of files?

<img class="tr-cover" src="assets/shared-ensemble.webp" width="1200" height="400" alt="A kingfisher looks at three different irises growing from a single stem.">

**We needed good probabilities.** The smaller model sometimes gave
the right digit almost no chance. Test log loss (↓ lower is better)
rose **8.70%**. We had agreed to accept at most a **1%** rise for a
smaller file.

If you already use Shared, can you improve its probabilities?
In a [separate experiment](shared-temperature.md#does-the-gain-carry-over)
we reserved calibration rows and fitted one temperature per model.
The mean test loss improved, but seed 42 got worse.

Compare three ways to predict the same row:

- **Single (S)** trains one network with seed 42.
- **Separate (I)** trains three [independent networks](ensemble.md) with
  seeds 42, 7 and 123. The first is Single. Keep all three files.
- **Shared (H)** trains [three members together](ensemble.md#what-is-shared)
  at seed 42. Each learns its own input scales and output layer. Store
  the common hidden layers once.

Both ensembles average **probabilities**, one class at a time. For sound
readings they average predictions in dB. Both still make three predictions
per row. [Skip to prediction time and peak RAM](#time-a-prediction).

## Try two flowers

Run [lesson 38 · Petals](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/petals.ipynb)
from the [checkout](install.md) with the native CPU build:

```sh
cargo notebooks petals
```

Open **`flower.svg`** in the printed folder. Every guess for flower 1
was right. In step 5 of the [Rust notebook](notebooks.md#run-cell-by-cell),
change `row` from `1` to `13`. Both are virginica. Look at the probability
each member gives that species.

**Shared:** the three members gave virginica **22.64%, 39.34% and
19.41%**. Their mean was **27.13%**. All three preferred versicolor.
When every member favors the same wrong species over the right one,
averaging cannot reverse that preference.

**Separate:** the probabilities were **51.58%, 71.31% and 62.56%**.
Their mean was **61.82%**, enough for the correct guess. Single was
the least confident of the three.

Now open **`loss.svg`** and **`bytes.svg`**. On 30 validation flowers,
Single and Separate each got **29 right**, with log loss ↓ **0.100757**
and **0.097194**. Shared got **28 right** at **0.138859**. If you could
keep only one file, Single was also smaller: **6,876 vs 8,172 bytes**.

[Find both of Shared’s mistakes by petal width](groups.md#two-missed-flowers).
How many correct answers did it put second?

These [Iris flowers](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/iris/README.md)
illustrate the calculation. All four fits use 90 training flowers and
the same 30 validation flowers for stopping. The lesson leaves the
30 test flowers aside. [Inspect a member from Rust or the CLI](ensemble.md#train-three-members-together).

## Check the quality limits

We wrote down [two rules before training](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/1506410/benchmarks/shared-ensemble-protocol.md#choices-before-test).
For **Airfoil**, the first loss is RMSE and the second is MAE, both in dB.
For **Spambase** and **Digits**, use log loss and Brier score.
[Lower is better ↓ for all four losses](metrics.md).

1. **Can Shared replace Separate for storage?** Save at least **40%**
   of the bytes. Neither loss may rise by more than **1%**.
2. **Is either ensemble worth choosing over Single for quality?**
   Reduce the first loss by at least **1%**. The second cannot rise.

Choose on validation, then require the same checks on test. We saved
all nine validation decisions before exporting any test predictions.

**Try Airfoil with Separate → Shared.** Compare the first loss on validation
and test. Would you make a different decision if you saw only test?
Switch to **Spambase → Test** and try both losses.

<div class="tr-response" data-shared-choices role="group" aria-label="Check file size and both loss limits for three model choices on validation and test" hidden>
<template><!--
{{#include ../design/shared-choices.json}}
--></template>
</div>

The two bars use the same scale across splits for each comparison and
measure. The row counts refer to absolute error or true-class log loss,
even when you select file size.

**No dataset passed the storage rule.** Each failed for a different
reason. Relative to Single, Separate passed on Spambase and Digits.
Shared passed on Digits alone.

### Sound readings

We kept each wind-tunnel setting in one split: **887 / 307 / 309**
readings for training, validation and test. Shared reduced validation
MAE versus Separate and was closer on **168 of 307** readings. But
RMSE, which gives big misses more weight, rose **2.00%**. Both test
losses fell. The validation decision stands.

<div class="tr-figures">
<img src="assets/benchmark-shared-airfoil.svg" loading="lazy" alt="Airfoil RMSE ↓ in dB. Separate to Shared: validation 2.37521 to 2.42274, test 2.08142 to 2.02841.">
<img src="assets/benchmark-shared-mae.svg" loading="lazy" alt="Airfoil MAE ↓ in dB. Single had the lowest validation error, 1.66598. Shared had the lowest test error, 1.52203.">
</div>

### Spam and digits

**Spambase** uses 57 measurements per message. Identical inputs stayed
together across the **2,871 / 875 / 855** split. Shared lowered test
log loss **0.54%** versus Separate. Brier score, the average squared
error of the spam probability, rose **3.45%**. It also rose **1.42%**
versus Single. [Try ranking messages for a review queue](spam.md).

**Digits** uses 64 ink counts per image. We split the original training
file into **3,054 / 769** images. The **1,797** test images came from
13 other writers. Shared reduced validation log loss **27.77%** versus
Separate. On the new writers, the change went the other way.

<div class="tr-figures">
<img src="assets/benchmark-shared-spam.svg" loading="lazy" alt="Spambase log loss ↓. Shared had the lowest test loss, 0.19731 versus 0.19839 for Separate and 0.20207 for Single.">
<img src="assets/benchmark-shared-digits.svg" loading="lazy" alt="Digits log loss ↓. Shared led on validation at 0.03273, Separate on test at 0.12423.">
</div>

### How can four fewer mistakes cost more?

Test image **1,663** is a **9**. Both ensembles said **5**. Separate
gave the 9 about **0.03736%** probability. Shared gave it **0.000205%**.
Both get one mistake, but the second pays about **5.21 extra nats**
of log loss: `ln(0.0003736 / 0.00000205)`. This was the largest rise
on one image. Count from one after the CSV header.

Across all images, Shared cut log loss on **1,348** by a total of
**51.36 nats**. On the other **449**, it added **70.79 nats**. The
net increase was **0.01081 nats per image**, or **8.70%**. Accuracy ↑
improved from **96.44% to 96.66%**. The two scores answer different
questions.

The [earlier XGBoost comparison](ensemble.md#compare-the-three-tasks)
used the same inputs. XGBoost scored **0.13318** on Digits test log
loss, between Separate (**0.12423**) and Shared (**0.13504**). All 24
native prediction files from that comparison matched this run exactly.

<details>
<summary>All nine decisions · relative changes and row counts</summary>

Read **I → H** as Separate to Shared. **S → H** and **S → I** start
with Single. Negative changes mean fewer bytes or lower losses.
Only I → H has a size requirement. We applied every limit before rounding.

{{#include ../design/shared-choices.md}}

Count each row once, by absolute error for sound and true-class log
loss for the two classifiers. **Lower** favors the model on the right.

{{#include ../design/shared-rows.md}}

</details>

<details>
<summary>Mean of losses or loss of the mean?</summary>

For Digits on test, scoring the three Shared members separately and
averaging their log losses gives **0.186270**. Averaging probabilities
first and scoring once gives **0.135040**. That is what we serve.
For Airfoil the two columns compare RMSE in dB.

{{#include ../design/shared-means.md}}

</details>

<details>
<summary>Airfoil · every member and both means</summary>

**Sweep RMSE ↓** gives each wind-tunnel setting one vote. Average the
squared errors within each setting, average those means and take the
square root. [Compare row and sweep weights](weighted-evaluation.md).

{{#include ../design/shared-airfoil.md}}

</details>

<details>
<summary>Spambase · every member and both means</summary>

AP is average precision. Accuracy and AP are fractions. Higher is better ↑.

{{#include ../design/shared-spam.md}}

</details>

<details>
<summary>Digits · every member and both means</summary>

Brier sums the ten squared probability errors per image before averaging
over images. Macro F1 gives each digit the same weight.

{{#include ../design/shared-digits.md}}

</details>

## Compare file size and RAM

For **Digits**, Separate stores **95,934** parameters across three
files. Shared stores **34,302** in one. Each file also carries the
fitted input transformations and a header. That brings the total
from **398,880 to 142,680 bytes**, a **64.23%** saving.

Training used **more** peak RAM for Shared on all three tasks. For
Digits, the highest of the three separate peaks was **19.062 MiB**.
The joint fit peaked at **19.672 MiB**. The process also needs space
for batches, intermediate values and the optimizer.

<div class="tr-figures">
<img src="assets/benchmark-shared-bytes.svg" loading="lazy" alt="Best model bytes ↓. Shared saved 64.32%, 64.71% and 64.23% versus Separate. Single was smallest each time.">
<img src="assets/benchmark-shared-fit.svg" loading="lazy" alt="Peak training RAM ↓. Shared used 11.547, 12.828 and 19.672 MiB for Airfoil, Spambase and Digits.">
</div>

<details>
<summary>Model bytes, fit times, epochs, updates and peak RAM</summary>

Each fit ran **once**. For Separate, add the three wall times and
file sizes and take the highest process peak. Single reuses seed 42.
One MiB is 1,048,576 bytes.

{{#include ../design/shared-models.md}}

**Best / ran** shows which epoch we kept and how many we trained,
including the wait for another improvement. For Digits the independent
fits kept epochs **8, 14 and 9**. The shared members kept **18** together.

{{#include ../design/shared-fits.md}}

</details>

## Time a prediction

Choose **Digits · 24,608 rows**. In round 1, Shared took **233.255 ms**
to predict and write the CSV, versus **222.211 ms** for Separate.
Try round 3. Then switch to **Peak RAM** and **Median**.

<div class="tr-response" data-shared-costs role="group" aria-label="Compare load, prediction, wall time and peak RAM for three models in six paired rounds" hidden>
<template><!--
{{#include ../design/shared-serving.json}}
--></template>
</div>

For that file, median process peak fell from **10.141 to 9.805 MiB**.
Shared loaded in less time in all six rounds. Prediction time fell in
only three. Across the six rounds the median paired change was
**−0.12%**. We required a reduction of **at least 5%** and **five
strict wins**. None of the six workloads cleared both limits.

<div class="tr-figures">
<img src="assets/benchmark-shared-predict.svg" loading="lazy" alt="Prediction and CSV time ↓ on repeated validation files. For Digits, Separate took 238.583 ms and Shared 234.421 ms.">
<img src="assets/benchmark-shared-ram.svg" loading="lazy" alt="Peak RAM ↓ on repeated validation files. Shared used 9.156, 9.492 and 9.805 MiB for Airfoil, Spambase and Digits.">
</div>

<details>
<summary>All process medians, paired changes and strict wins</summary>

We used an Apple M5 Pro, one CPU thread, 512 rows per batch and a
fresh process per export. Separate kept all three networks in memory.
The larger file repeats the validation rows 32 times with one header.
It measures throughput without adding examples to the quality comparison.

**Load** includes verification. **Predict** includes reading, scoring and
writing the CSV. **Wall** includes startup and exit. **Peak** is the
highest resident memory through exit. All four are lower-is-better ↓.

{{#include ../design/shared-serving.md}}

For each round, subtract the left model’s cost from the right model’s.
The table shows the median of those differences and how often the right
model used less. **Paired %** divides the prediction difference by that
round’s left time before taking the median. Subtracting two medians can
give a different value, even a different sign.

{{#include ../design/shared-differences.md}}

</details>

## Replay the comparison

```sh
cargo xtask shared-ensemble --archive
cargo xtask shared-ensemble --archive --json > shared.json
```

Both commands check the measured run offline. Omit `--archive` to fit
and compare on validation. Add `--include-test` to a fresh run to
export test predictions after locking all validation decisions.

The [data and extraction recipes](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/README.md)
use three UCI datasets under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
These are previously studied splits and fixed recipes. The design borrows
the MiniEnsemble idea from [TabM](https://arxiv.org/abs/2410.24210);
we measured TabRivet’s own residual network.

[Protocol, settings and audit](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/shared-ensemble.md)
· [12 fits and process records](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/results/native-shared-ensemble.json)
· [48 CSVs](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/results/shared-ensemble.csv.gz)
