# Where did the extra evaluation time go?

16 December 2026 (Sydney). Plan before changing the report code.
The [first measurement](README.md#cost-of-a-group-breakdown) found a
**+12.305 ms** paired change for overall Bank × 128 from `0c6fc8c` to
`5c3d7ec`. That is a whole-process difference, not a profile.

## Two hypotheses

1. For one binary logit we can keep the two softmax weights in scalars,
   avoiding per-row vector updates. This should help both sides of the
   spill threshold. Keep log loss, Brier, calibration and tie handling
   exact, including the probability of an unlikely positive class.
2. With one live sorted file, we can read keys in blocks directly and
   interleave the in-memory tail without a heap. This can only help on
   the spilling input. Keep the general multi-file merge and check ties
   across a block boundary and the tail.

Measure each change separately and together against `042e22a`, the
immediate parent with both original paths. These exploratory comparisons
guide implementation. Check the retained implementation independently
against `5c3d7ec`, which introduced groups. The **primary comparison** is
overall Bank × 128 wall time ↓ against `5c3d7ec`. Include the weekday
breakdown and check the four original small inputs for regressions.
Do not treat timing differences between studies as paired differences.

## Hold the work fixed

Reuse one verified `cargo xtask group-costs` directory. Use its original
seed-42 checkpoints and the same detailed CLI calls, batch sizes and
review budgets. Keep all original validation rows and their order.

| Bank validation copies, one header | Rows | Sort buffer (keys) | Keys left after one spill |
| ---: | ---: | ---: | ---: |
| 127 | 1,046,226 | 1,048,576 | No spill |
| 128 | 1,054,464 | 1,048,576 | 5,888 |

Run each both overall and with `--group-by day_of_week`. Repetition
preserves the tie-heavy distribution. It adds no independent evidence
about quality. The two sizes have different row counts: compare builds
**within** a size. Do not subtract one size from the other to estimate
disk time. Use independent cases for rare scores and multi-file merges.

Build with `cargo build --locked --profile inference --no-default-features
--bin tabrivet`. Run one CLI process at a time, one CPU caller. For
each input and report type, warm both builds once, then run six pairs,
alternating which goes first. Record wall time through exit (including
CSV and JSON) and peak resident bytes for each fresh process. Exclude
warm-ups from every statistic. Give each median, the median paired
change (candidate minus control) and the number of faster pairs. Report
missing RAM as unavailable.

Require exact agreement on all JSON scores for every run, including
warm-ups. For grouped calls compare all group reports, their mean log
loss and the pooled report. Require pooled results to equal overall-only
results. Check original reports against the earlier study. Record
hashes of the programs, inputs, model content, reports and this plan.
