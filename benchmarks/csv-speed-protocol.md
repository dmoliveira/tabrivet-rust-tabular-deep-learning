# Can one UTF-8 check serve the whole CSV row?

16 December 2026 (Sydney). Plan before changing the decoder at `48b8d49`.

The decoder already checks every byte of a decoded record and every
non-ASCII field boundary. It then checks UTF-8 again for each numeric,
categorical, label or key lookup. Test borrowing slices of the validated
record instead. Keep safe Rust, the same bounded buffers and no new
per-row allocation. A deferred ranking row may need its own validated
borrow on replay. No change to quoting, trimming or feature extraction.

## Fixed comparisons

Use the bundled tables in their existing order. Run `describe` on training
and validation without correlations, charts or overrides. Include both
file digests, every feature summary and the training target distribution.

| Recipe in `examples/` | Train | Validation | Numeric / categorical |
| --- | ---: | ---: | ---: |
| `motion/classifier.yaml` | 5,962 | 1,390 | 36 / 0 |
| `bank/classifier.yaml` | 24,712 | 8,238 | 3 / 8 |
| `msnbc/next.yaml` | 172,530 | 37,053 | 4 / 5 |

Also repeat the twelve [report comparisons](report-speed-protocol.md#hold-the-work-fixed)
using the same seed-42 checkpoints, CSVs, flags, budgets and batch sizes
as [the archived reports](results/native-report-speed.json). Run each
both overall and grouped: Bank validation (one, 127 and 128 copies),
Motion validation, MSNBC test and six review sentences. The two repeated
inputs straddle the spill threshold. Repetition adds no quality evidence.
Compare only within a workload, using two fresh builds, never against
the timings of the old study.

**Primary measure:** paired wall time ↓ for the overall Bank × 127
report (1,046,226 rows, no spill). This includes scoring and sorting.
Other reports test strict group keys, a spill, narrow rows, multiclass
scores and text. Scans time a different end-to-end workflow with hashing
and statistics. Any time improvement is for the whole measured operation,
not an estimate of the cost of `from_utf8` in isolation.

## Schedule and decision

Build both with Rust 1.100.1 and `cargo build --locked --profile inference
--no-default-features --bin tabrivet`. Save the control separately. One
CPU caller and one measured process at a time. Warm both builds once per
workload, then run six fresh-process pairs alternating control first and
candidate first. Keep warm-up records but omit them from all statistics.
Record SHA-256 for the plan, programs, recipes, inputs, model content
and reports. Use the same computer for each pair.

Report each median wall time through exit, rows per second at that time,
peak RSS through exit in bytes and MiB, median paired differences
(candidate minus control) and number of faster pairs. For `describe`
also report the inner scan time. Leave missing RAM unavailable. Require
exact JSON equality in every run including warm-ups, except elapsed and
peak memory fields. Require pooled results to equal overall results and
verify the fitted model and scores against the published reference.

Keep the change for speed if the primary paired median is negative with
at least four of six wins. Investigate any other paired median slowdown
above **both** 5% of control median wall time and 0.5 ms, or a paired
peak increase above 1 MiB. Disclose any follow-ups separately.

Before accepting, check malformed UTF-8 in ignored columns (including
bytes becoming valid across a delimiter), strict quote diagnostics,
field and byte limits, Unicode spanning a refill, empty trailing fields,
raw fold round trips, and ranking continuation at group boundaries.
