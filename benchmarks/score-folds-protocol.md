# Rescore a saved run against the original table

17 December 2026, `4b7dc05`. Before implementing `score-folds`.
The [backtest example](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/4b7dc05/examples/backtest.rs)
writes a second CSV of just the test labels before it can use
`score-predictions`. A full-length grouped export can already be
rescored directly, but the caller checks both file hashes manually.
Can one inference-only command handle both cases?

## Frozen inputs

Reuse the three [grouped export](out-of-fold-protocol.md) datasets and
both [Energy histories](backtest-protocol.md), in this order. See
[sources and extraction](../examples/README.md) for CC BY 4.0 credits.
Use the original `examples/<dataset>/train.csv`, the following target
columns and all three training seeds **42, 7, 123** per case:

| Case | Target | Source data records | Scored per seed |
| --- | --- | ---: | ---: |
| Cars | `grade` | 1–1,152 | 1,152 |
| Restaurants | `rating` | 1–610 | 610 |
| Motion | `activity` | 1–5,962 | 5,962 |
| Energy · Expanding | `appliances_wh` | 7,630–12,669 | 5,040 |
| Energy · Rolling | `appliances_wh` | 7,630–12,669 | 5,040 |

Pin the following files in `benchmarks/results`. Do not train or
select models. Reconstruct the exact prediction CSVs from the archived
traces and original fold assignments. For grouped reports use the
`export` observations from rounds 1, 2 and 3. For Energy use the six
accepted reports. Materialize the normalized `report.json` with its
original timing fields and run-relative artifact paths. Check all 15
CSV sizes and hashes before measurement. The scoring processes get
only the source, report and export. No checkpoints or per-fold files.

```text
e8fbd56561cedfb4fe3f217320c7efb022b04fddf4d610e6929d4e4ba58b78dd  native-out-of-fold.json
6e9ac21f6e9b68dd16f3742dac9f2db4c5cab21c55941eec37abf926ce888ca7  cross-validation.jsonl.gz
8a154d055838efb4bbf0b7a2cc7f6322ac75c72879f836f8eb6b9c96477fbfa0  native-backtest.json
0a7ca7ee7e8b682439b7defe80b424fd8da3af8599f6f1c95511d3e88ce4ce34  time-folds.jsonl.gz
```

## Correctness and work

Check all **53,412** one-based `source_row` positions and zero-based
fold IDs. Match all grouped rows, or exactly the contiguous suffix
specified by the test windows. Require both complete file hashes,
including the unscored history. Check malformed, reordered, truncated
and extended inputs; include multiline fields, zero weights, moved
runs, incomplete reports and all six objectives. A matching report
establishes file identity, not the authenticity of the report itself.

For Cars and Restaurants match the prior `score-ranking` results,
including all fields at **1, 3, 5 and 10**, with stable score ties.
For Motion match the earlier `score-predictions` log loss ↓, accuracy ↑
and macro F1 ↑ from the six probability columns. Use `1e-12` absolute
tolerance for grouped scores. For Energy require pooled RMSE ↓ and
MAE ↓ in Wh and R² ↑ within `1e-9` of the prior independent calculation.
No weights or prediction averaging for these measurements.

Require one streaming pass per CSV, no per-row index and **zero
temporary label bytes**. Count bytes written and reread by the former
Energy example separately: `source_row,appliances_wh` and the 5,040
decimal row numbers and corresponding labels, comma separated, with
LF endings. Other tasks already needed no label copy. Count the report
and both CSV sizes separately; these are logical bytes, not OS traffic.

## Descriptive costs

Build one release CLI with `--no-default-features`. Run the 15 commands
serially in fresh processes in the order above, without warm-ups or
concurrent builds or benchmarks. Use `--guard-builds`: if a competing
process is observed, retain and discard that entire prefix. Keep the
first complete clear schedule, irrespective of results. Bind each
measurement to the executable, case, seed, inputs and output. Preparation
and guard checks are outside the command timer.

Report medians over three seeds per case: wall through exit ↓, command
timer ↓, exit peak RSS ↓ and internal peak RSS ↓ in bytes and MiB.
Preserve unavailable peaks as null and suppress the affected median.
No speed, memory reduction or model quality claim.
