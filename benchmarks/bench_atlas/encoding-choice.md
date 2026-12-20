# Can validation choose the numeric encoding?

The [original study](../bench-atlas-protocol.md) measured both scalar
inputs and 16-bin ramps on six splits. A user starting a new search has
no test scores to choose between them. Replay the [tuner's rule](../../docs/tuning.md)
on those **already published fits**. Freeze this analysis before computing
the choices. The tests are known, and the two Concrete splits share data.
This is a diagnostic, not a new holdout or a change to the default.

## One decision per split

* Use only `main` from [results.json](results.json): Bank, Forest Cover,
  Bike Sharing, Housing, random Concrete and grouped Concrete. Match
  seeds **42, 7, 123**, in that order, for both encodings. Keep the original
  preprocessing, partitions and earliest minimum validation checkpoints.
  Ramps cover the first ten numeric columns on Forest Cover and all
  numeric columns elsewhere. Never include the expanded follow-ups.
* Use only the selected **validation log loss** for Bank and Forest Cover
  and **validation RMSE** elsewhere, including Bike. Add scores in seed
  order and divide by three. Pick ramps only for a strictly lower mean;
  an exact tie keeps the first setting, scalar. The deployable model uses
  the **first declared seed**, even if another seed scores better.
* For stability, omit each seed in turn and repeat the choice on the other
  two. Count how often the choice changes. These checks share validation
  rows and fits. They never override the three-seed decision.

## Evaluate after selection

Report both validation means and the number of matched validation wins.
On test, show each encoding, XGBoost 3.4.1 and sklearn 1.8.0 on the
original primary metric: AP or accuracy ↑, MAE or RMSE ↓. Give the mean
and population SD over the three fits and the single deterministic
sklearn result. Report the selected seed-42 model separately. Count
a gain over scalar or XGBoost only for a better mean **and** at least
two strict same-seed wins. Retain losses and ties. Do not combine scores
across tasks or treat selecting the scalar baseline as a win.

Sum measured fit wall for three scalar fits and all six search fits.
Use the largest individual fit RSS in each set. These totals cover the
original separate processes, not a timed invocation of `tune`. For
the first-seed scalar and selected models, show file size, serving
peak RSS and warm p95 per single and 64-row request. Keep the original
one-thread, encoded-input clocks. Include the costs of checking both
encodings even when scalar wins.
