# What will the meter read in an hour?

At 16:50 the meter reads **120 Wh**. Should we expect the same at 17:50?
Compare the last reading, the average of the last six and a neural
forecast. The answer depends on how much a large miss costs you.

<img class="tr-cover" src="assets/energy.webp" width="1200" height="400" alt="A kettle beside a kitchen window connects to a clock through a line with two peaks.">

## Follow a reading

```sh
cargo notebooks energy
```

[Lesson 23](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/energy.ipynb)
predicts **one ten-minute reading**, in watt-hours (Wh), six readings
ahead. Start at validation row **1011**. Which forecast would you pick?
Choose **Reveal reading**, then **+1 hour**. Watch the reading you just
uncovered become the last bar of the next forecast.

<div class="tr-response" data-energy-view role="group" aria-label="Forecast one appliance reading an hour ahead" hidden>
<template><!--
{{#include ../design/energy-view.json}}
--></template>
</div>
<div class="tr-energy-example">
<p><strong>22 April 2016 · row 1011.</strong> From 16:00 through 16:50 the meter read 570, 370, 270, 270, 150 and 120 Wh. For 17:50, persistence predicts 120 Wh, the trailing hour 291.7 Wh and the network 242.1 Wh.</p>
<p><strong>Row 1017.</strong> The 17:50 reading is now available. For 18:50, persistence predicts 870 Wh, the trailing hour 381.7 Wh and the network 220.0 Wh.</p>
</div>

At 17:50 all three estimates fell short of **870 Wh**. At 18:50 all
three overshot **110 Wh**. Repeating the latest reading, called
**persistence**, missed by 750 Wh and then 760 Wh. The bars use the
same scale throughout, from 0 to 1,000 Wh.

## What goes into one row?

Luis Candanedo’s [UCI Appliances Energy Prediction](https://doi.org/10.24432/C5VC8G)
records **19,735** ten-minute readings in one home in 2016. The first
1,008 supply a week of history. Skip five targets between splits so
that each new split’s first forecast starts when the previous split’s
last label arrives. That leaves **18,717 targets**, with no missing inputs.

| Split | Rows | Target dates | Mean Wh | Range Wh |
| --- | ---: | --- | ---: | ---: |
| Training | 12,669 | Jan 18 – Apr 15 | 97.37 | 10–1,070 |
| Validation | 3,024 | Apr 15 – May 6 | 94.82 | 20–870 |
| Test | 3,024 | May 6 – May 27 | 96.53 | 20–850 |

Should the model remember January when it predicts April? [Move a
one-week window](time-folds.md#move-the-clock) through the training
rows and compare the full history with just the last four weeks.

For a target at `t`, the **origin** is `t − 6`. The network sees:

- Appliance use, lights, kitchen and living room temperature and humidity at the origin.
- Average appliance use over the last 6 and 144 readings, ending at the origin.
- Use at the **target clock time** one day and one week earlier.
- The target hour and weekday, both known in advance.

The [YAML recipe](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/energy/forecast.yaml)
expands ten numbers and two categories into **55 channels**. We fit one
block of width 48 in batches of 128, at learning rate 0.003. Seed 42
reached its lowest validation RMSE at epoch 3. Training stopped eight
epochs later. The weights stay fixed as new meter readings arrive.

## Six forecasts on the same targets

**MAE ↓** is the mean absolute miss. **RMSE ↓** squares each miss before
averaging and taking the square root, giving large misses more weight.
Both are in Wh. Lower is better.

<div class="tr-figures">
<img src="assets/benchmark-energy-rules-rmse.svg" alt="RMSE is lowest for the seed 42 network on both splits: 86.32 Wh on validation and 83.02 Wh on test.">
<img src="assets/benchmark-energy-rules-mae.svg" alt="Validation MAE is nearly tied. On test the last six readings beat the network, 42.41 vs 51.19 Wh.">
</div>

<details>
<summary>Read all six forecasts as numbers</summary>

{{#include ../design/energy-rules.md}}

The training mean always predicts 97.37 Wh. The model is the lesson’s
seed 42 network. Validation helped choose the checkpoint.

</details>

The network beat the trailing hour by just **0.05 Wh** on validation
MAE. On test, the trailing hour won by **8.8 Wh**. Why did the
network still win on RMSE?

## Separate spikes from ordinary readings

On **258** test readings at or above 200 Wh, the network cut the
trailing hour’s average miss by **25.9 Wh**. On the other **2,766**
readings it added **12.0 Wh** per row. Those smaller misses occur
often enough to decide MAE.

{{#include ../design/energy-spikes.md}}

These groups use the **observed outcome**. They explain errors after
the fact. At the origin we cannot know which group to use. In step 5
of the notebook, raise `spike_wh` to `300` and compare validation
again without refitting.

## Compare three seeds with trees

For each seed, TabRivet and XGBoost 3.4.1 used the same 55 input channels
fitted on training. Validation RMSE picked the epoch or tree round.
All three tree fits made identical predictions.

<div class="tr-figures">
<img src="assets/benchmark-energy-rmse.svg" alt="On test the networks scored 80.70 to 83.02 Wh RMSE. XGBoost scored 105.49 Wh.">
<img src="assets/benchmark-energy-mae.svg" alt="The trees had lower MAE on validation. All three networks had lower MAE on test.">
</div>

{{#include ../design/energy-paired.md}}

All three networks beat the trees on test RMSE. The simple trailing
hour still had **lower test MAE than every fitted model**. Choose the
cost that matters before looking at the test results.

## What changed between weeks?

```sh
cargo tabrivet describe examples/energy/forecast.yaml --compare examples/energy/test.csv
```

Read [`row_shift.outside_numeric_range`](analysis.md#count-affected-rows-once).
It counts each row with an unusually high or low input once. That share
rose from **7.6%** on validation to **61.5%** on test. The kitchen alone
exceeded its training maximum on 1,673 test rows.

<div class="tr-figures">
<img src="assets/benchmark-energy-spikes.svg" alt="Seed 42 had smaller average misses on high test readings than both simple rules, but larger misses on the other readings.">
<img src="assets/benchmark-energy-weeks.svg" alt="MAE favored the networks in weeks one and three. XGBoost won week two, 33.55 versus 38.85 Wh.">
</div>

{{#include ../design/energy-drift.md}}

Each week is a consecutive block of 1,008 targets. The last two rows
regroup the same test rows by input range. **Networks** averages the
three seeds’ absolute errors, without blending predictions.

Within range the two methods nearly tied. Outside it, the gap widened
to **23.44 Wh**. High readings were also more common outside the range
(197 of 1,861 vs 61 of 1,163). We cannot isolate the effect of
temperature from this comparison, or infer how a different home behaves.

## Time and peak RAM

The full validation lesson took **0.37 s** and peaked at **8.77 MiB**
in [one notebook run](notebooks.md#time-and-memory), including four
charts and the prediction and slice CSVs.

<details>
<summary>Separate three-seed study · Apple M5 Pro · one CPU thread</summary>

{{#include ../design/energy-costs.md}}

{{#include ../design/signals-cost.md}}

</details>

```sh
cargo xtask signals --archive
cargo xtask signals --dataset energy
```

First replay both studies offline, then fit three fresh networks on
this dataset and score validation. See the [atlas entry](atlas-numbers.md#appliance-energy)
for evaluation time or [follow a phone window](motion.md#follow-a-window)
to see how the split changes when one row describes a person.
