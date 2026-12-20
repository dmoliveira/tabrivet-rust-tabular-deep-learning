# How much does saving every epoch cost?

On the first supervised job of pass 004, the three Cancer fits used
0.046, 0.054 and 0.063 s of child CPU in 0.908, 0.485 and 0.553 s of
wall time. The gap alone cannot identify a cause. Test how much time the
trainer spends committing recovery state and exporting the best model.
Compare the default with **one commit every five epochs** for short
experiments that can afford more work after a hard interruption.

| Main split | Fit / validation / test | Measure | Role |
|---|---:|---|---|
| Breast Cancer | 386 / 69 / 114 | ROC-AUC ↑ | Short classification |
| Concrete · grouped by mixture | 674 / 161 / 195 | RMSE ↓ | Short regression |
| Bike Sharing | 11,817 / 2,086 / 3,476 | MAE ↓ | Temporal control |
| Bank | 30,742 / 5,426 / 9,043 | Average precision ↑ | Mixed-feature control |

## Before timing

* Use the [original main splits](../results.json), ordered CSVs, fit-only
  transforms and scalar recipes with seeds 42, 7 and 123. Verify recipe,
  label, matrix, input split and prediction hashes. Use one Rust 1.100.1
  release on macOS AArch64, one compute thread and the standard allocator.
* A uses the original recipe. B adds only `training.checkpoint_epochs: 5`.
  Both start with a durable initial state. Both validate each epoch, keep
  the earliest minimum in memory and save on completion, early stopping
  or a graceful pause. Publish the selected weights with the checkpoint
  that first commits them. Retain `checkpoint_steps: 0` in this study.
  Check update triggers, paused fits, fallback and deterministic replay
  separately. Do not weaken file or directory synchronization.
* Require the same 392 epoch validation records, update counts and stopping
  decisions over the 12 recipes. The SHA-256 of the validation arrays
  keyed by `cancer-42` etc. in sorted compact JSON is
  `d861cf85d5c5bf8881aa099767dae31bf7040b030832f1e91dd71d8662066b03`.
  The corresponding `[latest, best]` content digests hash to
  `5d1d7c24f2af5b52ccb1ecb7ea2e6e2d7e4eea65c77adf6d2becc167b0cab6e2`.
  Check all final optimizer, current and best tensors and the checkpoint
  header, allowing only B's interval field to differ. Require identical
  selected model content, full test outputs, scores and 129 probe outputs.
* Each block should commit 392 → 82 post-start checkpoints and 241 → 71
  best exports. Check the previous generation against the expected last
  nonterminal save. A shorter run or skipped validation disqualifies a gain.

## Decision

Run four blocks, seeds in the order above, then tasks in table order for
each seed. Start A first on Cancer, alternate the first arm by task and
reverse all pairs in each successive block. Retain all 48 pairs, including
startup, input checks, validation and writes. Use fresh fit, export and
serving processes. Report median and range for fit wall, child CPU, worker
peak RSS, training-loop time and the part of that loop spent saving.
Report 512 warm singles and 128 batches of 64 per fit after one cold call
and 64 warm-ups per size. Inference bypasses the save policy.

Recommend the longer interval for short runs only if **both** short tasks
save at least 25% of A's median fit wall and at least 0.1 s in median
paired savings, with B faster in at least four of six pairs in **each**
order per task. Reject if any task's median paired fit peak grows by more
than 2 MiB or a control's median paired slowdown exceeds both 10% of A's
median and 0.1 s. Use [the pass guards](README.md#replay) with 1,024 MiB
group RSS, 1,024 MiB free disk and a 1,800 s study deadline. Repeats
measure shared-host variation. The default remains one epoch: with five,
an abrupt exit can cost four additional full epochs plus work in progress.
