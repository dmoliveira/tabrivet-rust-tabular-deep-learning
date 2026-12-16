# Four stopping decisions from one log

16 December 2026 (Sydney). Freeze the comparison before building the
timing harness. The command has already been exercised for correctness.
How much time and peak RAM does one grid take compared with four
separate calls? This measures reading and replay, not training.

## Inputs and answers

First copy `examples/restaurants/seed-123/{config.toml,metrics.jsonl}`
to a fresh directory, without data or models. The log is the complete
5,114-byte native run from trial 1 of the bundled restaurant stopping
grid (SHA-256 `25c475f0d77e8a02a834aa8e51b036513537185b8360ff13c283d6e0eb8c3283`).
Only the two data paths in the config were made relative. This is the
full training split, 610 rows and 72 diners, with 238 rows and 28
other diners for validation. Seed 123, patience 5, cap 25. The 16
logged epochs stop early. No test data.

Then generate a **synthetic** 100,000-epoch regression log to check
scaling. No fit. Use seed 42, one update per epoch, zero margin and
patience disabled, cap 100,000. Identify the hypothetical splits by
the UTF-8 bytes `x,y\n0,0\n1,2\n` and `x,y\n0,0\n`. For one-based
epoch *e*, set RMSE and MAE to `1 − (e − 1) / 131072` and R² to null.
These exact binary fractions let us check the answers analytically.

Use `preview-stopping RUN --min-delta 0,0.01 --patience 5,0`.
Require the following selected / completed epochs; “need 17” means
`insufficient_history` with `required_epoch: 17` and no predicted result.

| Margin | Wait | Restaurant | Synthetic |
| ---: | ---: | ---: | ---: |
| 0 | 5 | 11 / 16 | 100000 / 100000 |
| 0 | 0 | need 17 | 100000 / 100000 |
| 0.01 | 5 | 1 / 6 | 1 / 6 |
| 0.01 | 0 | need 17 | 99637 / 100000 |

Here 1,311 steps are needed to beat the absolute margin of 0.01.
Verify every field including `early_stopped`, all selected validation
metrics and the lower-is-better score (1 − NDCG@10 or RMSE). Use
the original validation objects for the two restaurant decisions.
Reject any different result, including a guessed missing epoch.

## Timing and acceptance

Use one native release binary. A runs the four rows separately in the
order above, one fresh process per row. B uses the single command above.
For each input, exclude one AB warm-up, then measure AB, BA, AB, BA, AB,
BA serially. Retain **70 processes**, including the warm-ups, in the
first complete valid run. No concurrent builds or other benchmarks.

Record CLI seconds through report construction, wall seconds through
process exit including JSON, and exit peak RSS in bytes. Use one
`xtask measure` supervisor per child on macOS or Linux. Keep supervisor
startup, input preparation and result checking outside the timers.
For A, sum the four times of each kind and take the **maximum** of
the four peaks. If any measured peak is unavailable, suppress the
paired RAM result for that input. Report six-pair arm medians,
median within-round B − A differences and strict wins. Lower is better
for time and RAM. Do not infer constant RAM from two observations.

Pin the protocol, binary and input identities. Retain all individual
costs and bind each result to its round, mode, requested rows and
source. Reconstruct each expected report during offline replay and
recompute costs. Publish both favorable and unfavorable results.
