# Did training get slower on Bike Sharing?

In pass 001, median fit time rose from 1.33 to 2.87 s for scalar inputs
and from 1.26 to 3.07 s for ramps. Both crossed the
[cost screen](README.md#cost-screen) on two of three seeds. Those
measurements were taken at different times on a shared host.

## Decision before the paired replay

* Use the **same two release builds** as the study and pass: `7ed8b30`
  then `81a7af8`. One CPU thread, same host, fresh processes, no warm-up
  fits. Compare the binaries as deployed; a difference alone cannot
  identify a commit or a kernel as the cause.
* Verify the original 11,817 fit, 2,086 validation and 3,476 test rows,
  both encoded matrices and all six YAML recipes. Train both width-64
  models with seeds 42, 7 and 123. Four blocks, in each block run seeds
  in that order and scalar then ramps at each seed. Reverse the order
  of builds on alternate pairs and again at each block boundary so each
  build goes first twice per recipe and seed. No discarding slow fits.
* Recheck the entire validation RMSE trace, earliest minimum, selected
  model content digest, test prediction digest and 129 probe scores in
  every process pair. Require exact agreement with the published study.
  No further recipe selection. Time training only from subprocess launch
  to completion including CSV processing and checkpoint writes. Also
  record child user + system CPU time, training peak RSS and the
  [original serving clocks](../../bench-atlas-protocol.md#correctness-and-cost).
  RSS and latency are descriptive. The primary outcome is fit wall.
* For each seed, take medians over its four runs per build. Reapply both
  original cutoffs (+25% **and** +1 s) to the median of seed medians and
  to at least two seeds. Also require a majority of individual pairs to
  cross both cutoffs **in each order**. Otherwise report that the original
  flag did not reproduce under this rule. Do not infer equivalence or
  blame background load from a negative result.

## Reproduce

Use the [original environment and 7ed8b30 workers](../README.md#rebuild-the-workers)
and run `study bike` as in [the study guide](../README.md#run-and-inspect).
Build `81a7af8` as in [full passes](README.md#replay) with `ATLAS_BIN` set
to its release directory. Keep the noncompact Bike files private. Run
alone on a Unix host, with a new output directory:

```sh
"$PY" -B benchmarks/bench_atlas/cycles/bike.py \
  --collect runs/atlas/bike-pairs --bike runs/atlas/main/bike \
  --original runs/atlas/7ed8b30/target/release --current "$ATLAS_BIN"
python3 -B benchmarks/bench_atlas/cycles/bike.py --input runs/atlas/bike-pairs/results.json
```
