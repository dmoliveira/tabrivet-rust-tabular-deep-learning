# Finish a search in two sessions

16 December 2026 (Sydney). Freeze the comparison before implementing
search recovery. Use the first valid run of this design. Compare the
work **after** six completed fits, not the cost of two different grids.

## Question

Suppose a job ends halfway through the [restaurant search](search-budget-protocol.md).
Is it faster to verify and reuse the six completed fits or to start again?
Do the winning settings, model, validation scores or peak memory change?

Use the original `examples/restaurants/ranking.yaml` and `search.yaml`
unchanged: one native CPU thread, the same 610 training and 238
validation ratings, search seed 2026, settings 1, 3, 6, 8, model seeds
42, 7 and 123 in order. Keep the test split closed. Retain every report
and the full search order. Do not select on the first six fits.

## Procedure

Build one release CLI. For each round, first run `tune --max-fits 6`
in a new directory. Require a pause before trial 6, seed 42, with no
selected recipe or leaderboard. Record this setup separately, outside
both arms. Save file hashes for the first six best models, checkpoints
and logs. Then run two fresh processes serially:

- A: start the same search in an empty destination. Fit all 12 models.
- B: use `tune --resume` on the paused directory. Verify the first six
  results, then fit the remaining six. The setup files must be unchanged.

One excluded AB warm-up, then AB, BA, AB, BA, AB, BA. No concurrent
builds or benchmarks. Retain 7 setup processes and 14 comparison
processes, 168 actual fits in all. Compare each trial and seed against
the other arm and the [original recorded fits](results/native-search-budget.json).
Require equal selected and completed epochs, full selected metrics,
mean scores, ranking, winner and best model `content_sha256`. Keep
the original first-seed deployment rule. Count the work actually done
in the second session separately from the total in the leaderboard.

Use the Rust supervisor for wall time through exit and exit peak RSS
bytes. Include setup validation, artifact verification, any input scans,
fit work, selection and JSON output in the respective process costs.
Keep external audits outside timers. Report medians, median within-pair
B − A and strict wins. Also report total sequential wall time including
setup, and the maximum of the setup and second-session peaks in each
round. Show exact bytes and MiB. Suppress paired RAM comparisons when
a required exit reading is missing. Disclose any regressions. This is
a planned pause between fits; test mid-fit recovery separately.
