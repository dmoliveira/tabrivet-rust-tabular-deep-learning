# When training takes longer, does the worker use more CPU?

[Pass 004](004.md#where-did-the-fit-time-go) recorded 29.458 seconds
elapsed and 17.952 CPU seconds for the Home Credit fit. There is no
worker CPU measurement for the original run. Starting with 004, compare
consecutive [full passes](README.md) that have both clocks. The rules
below precede the first complete comparison. Use them to pick fits for
paired replay on the shared host.

## Match the work

* Verify the complete reports and their order. Never bridge a missing
  clock. Require the same system, Python and package versions, CPU
  accounting method, logical CPU count and input fingerprints. Report
  both release revisions. Rebuilds can change worker binaries.
* Match track, split, engine and seed for all 227 supervised fits. Keep
  numeric ramps separate from the base network. The 34 main splits
  supply 108 split/engine groups and the five follow-ups supply 13.
  sklearn has one deterministic fit. Show single-fit cases explicitly.
* Keep every fit in the time accounting. For a matched-work comparison
  require the model identity, completed and selected epochs, prediction
  hash and scalar scores to match on **every** seed. List groups that
  miss this check and omit them from the change counts.

## Compare the clocks

Use the [fit process](../collect.py) from launch through exit, including
input, validation and model writes. Sum child user and system seconds
**within each process**. Subtract that total from elapsed seconds to
obtain the signed gap. CPU can exceed elapsed time with helper threads.
Sum the actual process differences by engine and reconcile the wall
change as user + system + gap. Do not add split preparation, exports,
serving, failed attempts or companion jobs to this total.

For each clock separately, require an increase of **at least 25% and
1 second** over the preceding pass, both between medians and on a strict
majority of matching seeds. For decreases, apply the same test with the
passes reversed. Count a joint change only when **the same majority**
crosses both limits on both clocks in that direction. Show the separate
seed counts and their intersection. A single fit gives no replication.
Show the largest absolute changes in total fit wall even when the median
rule misses them. Use unrounded times throughout.

These are adjacent-pass diagnostics. The [cost flags](README.md#cost-screen)
still compare against the original study. Neither a growing gap nor a CPU
change on its own identifies a cause. Check the same saved inputs in
alternating trials before attributing a change to the implementation.
