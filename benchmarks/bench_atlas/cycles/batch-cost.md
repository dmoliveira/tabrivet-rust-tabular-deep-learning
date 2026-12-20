# Does batching reduce measured time per row?

In [pass 004](engines.md), TabRivet led both references on single-row
p95 for all 34 main splits but led sklearn on only eight batch p95s.
A percentile cannot tell us the total cost of scoring a fixed number of
rows. Use the saved request clocks from **passes 001–004**, including
slow calls. Freeze these calculations before summing the clocks. The
published percentiles and test scores are already known.

## Compare each model to itself

* Use all 227 supervised serving processes per pass. Keep the 34 main
  splits, six ramp variants and five follow-up splits distinct. Check
  each job receipt, split-clock digest and ordered fit list against the
  numbered report. Recompute all percentiles and reject missing or
  duplicated clocks. Require the same input, model, checkpoint, test
  predictions and metrics for each matching fit across the four passes.
* [Rust](../../native/bench_atlas/common.rs) and [Python](../linear.py)
  time 512 rotating single requests (eight visits per row), then 128
  batches of the same 64 prepared rows (128 visits per row). Each size
  gets 64 warm-ups. Exclude loading, the first prediction, warm-ups and
  output checks. Include DMatrix construction or the Python call where
  applicable. Use the recorded one-thread wall times.
* Let S and B be the sums of the single and batch clocks in one process.
  Divide S by 512 and B by 8,192 for mean nanoseconds per row. The
  **batch/single cost** is B / (16 × S). A ratio below one means the
  batches took less measured time per row. Compute the share of S in
  the slowest 26 singles and of B in the slowest seven batches. Use
  those exact counts even if values tie at the p95 cutoff.

## Identify repeat opportunities

Take the median of each per-process measure across scheduled seeds within
each pass. Show all four ratios, pass 004 times per row and both tail
shares for each split and engine. Count strictly lower batch costs by
pass, and separately count leads on every seed in every pass. Highlight
cases where batching costs **at least 10% more** on the median and on
a strict majority of seeds in at least three passes. Keep ties and
one-seed results visible. These are candidates for a new paired test.

The workers always timed singles first. Calls within a process share a
model and the same inputs. A slow call can dominate the sum. This
analysis measures the archived schedules, not queueing delay, throughput
under concurrency or a causal effect of batch size. It sets no defaults.
