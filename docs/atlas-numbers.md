# Forecasts and numeric targets

[Atlas](atlas.md) · [Classification](atlas-classes.md) · [Ranking](atlas-ranking.md)

**RMSE ↓** emphasizes large errors. **MAE ↓** is the mean absolute
miss. Both use the target’s units. **R² ↑** compares squared errors to
predicting the scoring split’s mean. The reference uses the **training
mean** for regression and counts. For pinball loss ↓ it uses the training
label at rank `ceil(q × n)` in ascending order, counting from 1.
**SD** is the population standard deviation. Missing counts
are raw input cells. See [time and RAM definitions](atlas.md#how-long-did-training-take).

## Appliance energy

One ten-minute reading in watt-hours (Wh), forecast **one hour ahead**
in a single home. Start with 19,735 readings from January–May 2016.
Use the first 1,008 for history and skip five targets at each split
boundary. All sensor readings stop at the forecast origin.

{{#include ../design/atlas-records.md:energy}}

Test RMSE improved by **7.14 Wh** over the training mean, but test MAE
improved by just **0.75 Wh**. Averaging the last six readings beat the
network on MAE (**42.41 Wh**) but lost on RMSE (**87.50 Wh**).
[Step through the rolling forecast](energy.md#follow-a-reading).

## Airfoil noise

One frequency reading in a wind tunnel. Predict scaled sound pressure
level in decibels (dB). Keep the entire frequency sweep for each wind
tunnel setting together: **64 training, 21 validation and 21 test**.
This tests new settings in the same experiment.

{{#include ../design/atlas-records.md:airfoil}}

Seed 42 cut test RMSE from **7.28 to 2.26 dB** using the logged inputs.
On the same rows the raw inputs did slightly better at this seed, but
worse on average across three seeds. [Trace a frequency sweep](airfoil.md#follow-a-sweep)
and see how far the largest errors reach.

## Auto MPG

One car and its city fuel economy in miles per gallon. Train on 1970–78
model years, validate on 1979–80 and test on 1981–82. Six cars have
missing horsepower, two in each split.

{{#include ../design/atlas-records.md:mpg}}

The first model estimates the mean given the car’s features. The second targets **P90**
with pinball loss ↓. It put **51 of 60** test cars at or below its
prediction, short of the 90% target. Compare the [change in model years](analysis.md)
with the [percentile example](recipes.md#estimate-a-percentile).

## Abalone

One shell’s physical measurements and sex predict its ring count.
Use 60 / 10 / 15 / 15 input-hash buckets for training, validation,
calibration and test. The **620 calibration shells** play no part here.

{{#include ../design/atlas-records.md:abalone}}

The three models target the mean, **P10** and **P90**. On test, the
observed fractions below or at the percentile estimates were 9.64%
and 89.76%. These two marginal checks do not certify interval coverage.
[Calibrate the pair on separate rows](calibration.md#vary-the-width-by-row).

## Daily bikes

One day of rentals. The calendar and observed weather are inputs.
Exclude casual and registered counts: their sum is the answer. Train
through June 2012, validate on July–September and test on October–December.

{{#include ../design/atlas-records.md:bikes}}

Mean Poisson deviance ↓ rose from **105.49 to 306.69** between the two
quarters. MAE rose much less, from 654 to 707 rentals per day. The
test minimum was just **22**. [Compare three ways to mix training days](packing.md).

## Hourly bikes

One recorded hour from the same Bike Sharing source. Use the same
calendar cutoffs as the daily task. `cargo xtask bike` prepares 61
numeric columns, including indicator columns for calendar and weather
codes. The resulting 17,379 rows include only recorded hours.

{{#include ../design/atlas-records.md:hourly-bike}}

Seed 7 missed by **47.90 rentals per hour** on average. The model uses
that hour’s observed weather. This is estimation given conditions;
it does not establish advance forecast accuracy. See [three seeds and
the tree comparison](evaluation.md#native-regression-results).
