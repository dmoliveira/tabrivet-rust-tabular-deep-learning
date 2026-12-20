# Did the four native slowdowns in pass 003 follow the release?

The 227 supervised fits in pass 003 matched the published model,
checkpoint and prediction identities. Four native costs crossed the
[review thresholds](README.md#cost-screen). None crossed in pass 002.
Three are single-seed observations. Check whether the difference persists
when the release builds run back to back.

| Split | Fit / validation / test | Seed | Cost | Original → 003 |
|---|---|---|---|---:|
| Santander | 136,000 / 24,000 / 40,000 | 42 | Fit s | 22.637 → 49.325 |
| IEEE-CIS | 401,567 / 70,865 / 118,108 | 42 | Fit s | 26.471 → 39.364 |
| ESC-50 fold 3 | 1,200 / 400 / 400 | 42 | Batch-64 p95 µs | 483.667 → 933.459 |
| Housing · ramps | 14,035 / 2,477 / 4,128 | 42, 7, 123 | Batch-64 p95 µs | 70.584 → 95.583 |

## Decision before the replay

* Compare the original `7ed8b30` and pass 003 `c52ed6f` releases on the
  same host and one compute thread. Use [pass limits](README.md#replay)
  and the standard allocator. Run six blocks in table order and the
  listed seed order. Start the original first on Santander. Alternate
  first build within a block and reverse every pair in the next block.
  Keep all 36 pairs with fresh fit, full score and serving processes.
* Rebuild the [original inputs](../results.json) from source, outside
  the fit clocks. Check ordered splits, labels, CSVs and width-64 recipes.
  Keep the Santander stratification and IEEE-CIS time boundaries at
  10,117,687 and 12,192,900. For ESC-50 use test fold 3, validation fold
  4. Each shares two recording IDs with training. Preserve those official
  folds. Use the 143-channel Housing ramp encoding.
* Require the archived epoch count, earliest validation minimum, selected
  model content, encoded test and probe hashes, test predictions, metrics
  and 129 probe rows on every fit. Require identical validation curves
  across all 12 fresh fits per recipe. The compact scale archives retain
  the selected validation metrics, not their full epoch histories.
* For the first two rows, compare fit process wall including input,
  validation, checkpoints and startup. Show training-loop wall and child
  user + system CPU separately. For the last two, compare batch-64 p95
  after a cold call and 64 warm-ups per request size. Retain 512 single
  and 128 batch calls per fit and report worker peaks separately from
  the process-group sample. Other costs are descriptive.
* Reproduction requires an increase of at least **25%** and **1 s** for
  fit or **10 µs** for batch p95. Require both thresholds on the median
  of seed medians, on a strict majority of seed medians and in a strict
  majority of pairs in **each** order (2/3 or 5/9). Decide each row
  independently. Repetition measures variation on fixed inputs, not
  new samples. A miss cannot establish equivalence or explain a slow job.
