# Can a phone tell sitting from standing?

The same person is standing in two windows. The classifier gets the
first right and the second wrong. What can we learn from the six
probabilities that we lose by keeping only the top guess?

<img class="tr-cover" src="assets/motion.webp" width="1200" height="400" alt="A phone in a waist pouch traces a wave as its wearer climbs stairs.">

## Follow a window

```sh
cargo notebooks motion
```

[Lesson 24](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/motion.ipynb)
classifies **2.56 seconds** of motion at a time. Start at validation
row **173**. Try **Row 0**, then select the **96** where standing was
mistaken for sitting. Browse those mistakes, or choose one person.
Rows start at zero.

<div class="tr-response" data-motion-view role="group" aria-label="Explore six activities and the probability of each guess" hidden>
<template><!--
{{#include ../design/motion-view.json}}
--></template>
</div>
<div class="tr-motion-static">
{{#include ../design/motion-confusion.html}}
</div>

Both windows show person 7 standing. On row 173, the network favors
sitting (**60.66%**) over standing (**39.25%**). On row 0 it gives
standing **74.90%**. In the notebook, inspect `total_acc_z_mean`.
It changes from +0.110 to −0.207 g. Even when the label stays the
same, the phone can tilt.

## From 1,152 readings to 36 inputs

The [UCI smartphone study](https://doi.org/10.24432/C54S4K) records
three axes each of body acceleration, rotation rate and total
acceleration at **50 Hz**. For each of nine channels, we summarize
128 samples with the mean, population standard deviation, minimum and
maximum. We use those **36 numbers** from the signals throughout.

```rust
use tabrivet::features::SignalStats;

let burst = SignalStats::from_samples(&[1., 1., 0., 0.])?;
let pulses = SignalStats::from_samples(&[1., 0., 1., 0.])?;
assert_eq!(burst.mean, pulses.mean); // both 0.5
assert_eq!(burst.std, pulses.std);   // both 0.5
```

Both sequences also have the same minimum and maximum. The summaries
lose sample order. Change `stride` from `1` to `4` in the first
exercise to see this with a full window. [How SignalStats works](features.md#summarize-a-signal-window).

## Build windows across chunks

The UCI inputs above already contain complete windows. For a different
ordered event stream split across files, a gap-aware window can preserve
real neighbors at a file boundary without joining across a missing tick,
missing value or session change. This synthetic example counts two
training transitions; the gap and missing value create no extra pair.

```rust
use tabrivet::features::{GapWindows, Transitions};

let mut windows = GapWindows::new(2, size_of::<usize>())?;
let mut counts = Transitions::new(3)?;
let chunks: [&[(u64, u64, Option<usize>)]; 2] = [
    &[(1, 1, Some(0)), (1, 2, Some(1))],
    &[(1, 3, Some(0)), (1, 5, Some(2)), (1, 6, None), (1, 7, Some(1))],
];
for chunk in chunks {
    windows.extend(chunk.iter().copied(), |mut pair| {
        let first = *pair.next().expect("a complete pair");
        let second = *pair.next().expect("a complete pair");
        counts.observe(first, second)
    })?;
}
assert_eq!(counts.counts(0)?, [0, 1, 0]);
assert_eq!(counts.counts(1)?, [1, 0, 0]);
windows.reset(); // Before a different split or unrelated stream.
# Ok::<(), anyhow::Error>(())
```

Session IDs must be in nondecreasing order, with strictly increasing `u64` ticks
within each session. Empty chunks do nothing; a window of width one emits
each valid row. The byte limit covers `width − 1` carried values, excluding
input, inline state, allocator overhead, spare capacity and any heap owned
by session keys or values. A callback receives a borrowed iterator and need
not copy the window. Ordering errors and callback failures require an explicit reset.
For a borrowed slice, `gap_window_ends` yields end indices without a carry
buffer; consume it fully to validate the entire slice.

Reset at every fold or train/validation boundary, even if the session and
tick keys repeat. Keep the validation consumer separate: do not add its
events to training counts. Map a missing or invalid measurement to `None`
before building windows; a present NaN is not implicitly treated as missing.

## Keep each person in one split

Consecutive windows overlap by **64 of 128 samples**. A random split
could put the same footsteps in training and validation. Instead,
hold out four whole people for validation and keep UCI’s original
nine test participants separate.

| Split | People | Windows | Walk | Up | Down | Sit | Stand | Lie |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Training | 17 | 5,962 | 1,006 | 871 | 790 | 1,041 | 1,110 | 1,144 |
| Validation | 4 | 1,390 | 220 | 202 | 196 | 245 | 264 | 263 |
| Test | 9 | 2,947 | 496 | 471 | 420 | 491 | 532 | 537 |

All **10,299 windows** have complete inputs. The [YAML recipe](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/motion/classifier.yaml)
excludes `subject` and gives each number a missing-value flag, for
**72 fitted channels**. It trains one block of width 64 in batches
of 128 at learning rate 0.003, with seed 42.

[What if we had shuffled the rows?](folds.md) Follow one participant
through five folds and see why the answer changes which model has
lower log loss.

## Who accounts for the mistakes?

Guessing the most common training activity, lying down, gets **263 of
1,390** validation windows right (18.92%). The network gets **1,132**
right (81.44%). **Accuracy ↑** gives each window one vote. **Recall ↑**
looks only at windows with a particular true activity.

<div class="tr-figures">
<img src="assets/benchmark-motion-people.svg" alt="Validation accuracy ranges from 69.13% for person 16 to 88.44% for person 23.">
<img src="assets/benchmark-motion-recall.svg" alt="Upstairs has the lowest recall, 112 of 202. All 263 lying windows were correct.">
</div>

- Person 16 accounts for **113 of 258** errors. Compare that person’s
  row counts with person 23 in the viewer.
- Upstairs has the lowest recall: **68** windows were called walking
  and **22** downstairs. Standing has the most misses: all **96** were
  called sitting.
- The reverse error occurred **32** times. Together, those two cells
  explain **128 of 258** mistakes.

## Why stop at epoch one?

**Log loss ↓** charges more when the model gives the true activity
very little probability. Lower is better. The seed 42 classifier got
**11 more** validation windows right at epoch 7 than at epoch 1. But
log loss rose from **0.44708** to **0.57240**. We chose the checkpoint
by log loss and stopped after ten epochs without improvement.

<details>
<summary>All 11 validation checks · 47 updates per epoch</summary>

{{#include ../design/motion-epochs.md}}

Macro F1 gives every activity equal weight. [Read the metric definitions](metrics.md#class-labels-and-probabilities).

</details>

## Compare three seeds with trees

XGBoost 3.4.1 saw exactly the same training-fitted inputs. Validation
log loss chose the epoch or tree round. The tree predictions matched
across all three seeds.

<div class="tr-figures">
<img src="assets/benchmark-motion-accuracy.svg" alt="XGBoost had higher accuracy on validation in all three pairs. The networks won two of three on test.">
<img src="assets/benchmark-motion-loss.svg" alt="All three networks had lower log loss than XGBoost on validation and on test.">
</div>

{{#include ../design/motion-paired.md}}

The networks averaged **80.32% test accuracy** and **0.49622 test log
loss**. The lesson’s seed 42 alone scored **77.71%** and **0.50209**.
These are three fits on the same nine test people.

## How can more correct guesses cost more?

On validation, the trees got **56 more** windows right than the seed 42
network. Try **Row 520**. Both guess sitting for a person who is
standing. Accuracy penalizes each once. Log loss charges
`−ln(probability of standing)`.

{{#include ../design/motion-example.md}}

The trees assigned the true class less than 1% probability on **52**
validation windows, all from person 16. The network did so on **zero**.
On test those counts were **45 vs 9**.

<details>
<summary>Match the guesses window by window</summary>

{{#include ../design/motion-misses.md}}

Δ is the **sum** of tree losses minus network losses, in natural log
units. Positive favors the network. On the 124 validation windows
both missed, the trees paid 239.07 extra. That outweighed the saving
on the 1,054 both got right. Each window appears in exactly one row.

</details>

<details>
<summary>Compare accuracy and log loss for all 13 held-out people · seed 42</summary>

{{#include ../design/motion-people.md}}

</details>

## Does confidence travel to a new wearer?

On test, the network’s average top probability (**77.61%**) was close
to its accuracy (**77.71%**). For person 10, confidence was **82.00%**
and accuracy just **55.78%**. Check the people separately before
interpreting an overall average as evidence of calibration.

<details>
<summary>Confidence and accuracy for each test person · seed 42</summary>

{{#include ../design/motion-confidence.md}}

The last column counts windows where the **true** activity received
less than 1% probability. The remaining probability can be spread
over five other activities. [Check confidence by probability band](classification.md#plot-reliability).

</details>

## Time and peak RAM

{{#include ../design/lesson-costs.md:motion}}

The validation lesson includes the confusion counts, four charts and `predictions.csv`.

<details>
<summary>Separate three-seed study · Apple M5 Pro · one CPU thread</summary>

{{#include ../design/motion-costs.md}}

{{#include ../design/signals-cost.md}}

</details>

```sh
cargo xtask signals --archive
cargo xtask signals --dataset motion
```

First replay both studies offline, then fit three fresh networks on
these windows and score validation. See the [atlas entry](atlas-classes.md#phone-activities)
for evaluation time, or compare [a split by time](energy.md#what-goes-into-one-row).
