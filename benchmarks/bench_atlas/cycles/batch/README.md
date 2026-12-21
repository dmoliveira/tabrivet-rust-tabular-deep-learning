# Warm cost per row over four consecutive passes

The [first study](../batch-cost-scores.md) covered passes 001–004.
Continue the [same comparison](../batch-cost.md) one pass at a time:
002–005, 003–006 and so on. Adjacent windows share three passes. They
are not independent replications.

## What counts as a win?

For each of the **227 serving processes** in the new pass, use all
512 timed singles and 128 timed batches of 64. Divide each total by
the number of rows scored (512 and 8,192). Compare those means within
the process. Report the median of the per-seed ratios, both mean costs
per row and the share of each total spent in the slowest 26 singles
or seven batches. Do not trim outliers. Keep ramps and follow-ups
separate from the main recipe.

* Count a lower batch cost when the median ratio is strictly below one.
  Show individual pass counts even if the model changed.
* For **every seed** and **repeated increases**, require matching
  inputs, engine, seeds, model, epochs, checkpoint, predictions and
  scalar scores throughout the four passes. Mark any unmatched group.
* Every seed must have a lower ratio than one in all four passes.
  A repeated increase requires at least 10% higher batch cost on
  the median and a strict majority of seeds in at least three of
  the four passes. Use exact ratios before rounding. One seed gives
  no replication. A flag calls for a paired replay.

## Evidence

Use the [original totals](../batch-cost.json) for 001–004. Starting at
005 the [numbered reports](../README.md) carry the ordered request
hashes. Check the raw receipts and recompute those hashes before adding
one file per pass here. Map each hash to `[total_ns, tail_ns]`. Require
454 distinct series per pass with no reuse anywhere in the history.
Check each total and tail against the nearest-rank p50, p95 and p99,
the positive clock minimum and the serving wall. A public check can
verify these bounds. Reconstructing the sums requires the private clocks.

Singles ran first on the same 64 prepared inputs, after 64 warm-ups
per size. The timing includes DMatrix construction for XGBoost and
the Python call for sklearn. It excludes load, first prediction and
waiting to assemble requests. These results describe the measured
schedule on a shared host.
