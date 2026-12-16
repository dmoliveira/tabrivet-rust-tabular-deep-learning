# Can I rescore every held-out prediction in source order?

16 December 2026 (Sydney), before implementing `--out-of-fold`. The
original [cross-validation study](cross-validation-protocol.md) ran
`predict` separately on each of 45 selected checkpoints. An application
still had to put the five exports for a seed back into training CSV
order. Test an optional export during scoring. Measure its additional
cost against the same fitting command without an export.

## Reference and contract

Use the same three UCI datasets in order: Cars (1,152 rows, 32 queries),
Restaurants (610 rows, 72 diners) and Motion (5,962 windows, 17 people).
Reuse the exact source, fixed external selection data, recipes and
five-way grouped partitions (split seed 42) of the original study.
One CPU thread. No official test data, weighting, refit, tuning or
choice among seeds. Pin these previous results:

| File in `benchmarks/results` | SHA-256 |
| --- | --- |
| `native-cross-validation.json` | `b0e0e0df70f47f1d791ce362d1070a9c3d9be396f172786d862539b125f736b3` |
| `cross-validation.jsonl.gz` | `6e9ac21f6e9b68dd16f3742dac9f2db4c5cab21c55941eec37abf926ce888ca7` |

For each seed, restore the original row order from these exports and
the independent assignment of exact group IDs. Require **every** score,
class and probability to match, including their order within a query.
Require byte-identical CSVs: `source_row` (one-based data record),
`fold` (zero-based), then the ordinary `predict` fields. No target,
features or identifier text. Check the row count, file size and SHA-256.
Each source record must occur exactly once. Keep selected model content
digests, epochs, training and selection fingerprints, all outer scores
and both summaries identical to the reference. Normalize model paths
relative to the run directory.

Rescore each distinct export with the original `train.csv` outside the
timer. Check both input hashes. Compare log loss ↓, accuracy ↑ and macro
F1 ↑ for Motion and NDCG@10 ↑ and MRR@10 ↑ for ranking to the pooled
scores within `1e-12` absolute. Also report MAP@1, 3, 5 and 10 ↑ with
stable input ties, `grade > 0` a hit, denominator `min(k, positives)`
and one vote per eligible query. Check against a full sort. Average
final scores over seeds, never the predictions. No new model comparison.

Test all six objectives, unequal groups, interleaved IDs, different
fold target scales, partial batches, both weight modes, incomplete fits,
changed inputs and cancellation. Require bounded memory as rows grow.
Account for temporary and final file bytes separately from resident RAM.

## Cost of adding one CSV

Use a single release CLI. A: ordinary `cross-validate`. B: the same
command with `--out-of-fold`. Keep the first complete valid run. For
each dataset exclude one AB warm-up with training seed 42, then retain
six pairs in order **AB, BA, AB, BA, AB, BA** with training seeds
**42, 7, 123, 42, 7, 123**. Run serially in fresh processes, without
concurrent benchmarks or builds. Preserve all 42 observations, including
the warm-ups. Bind each report and timing to its executable, dataset,
recipe, round, seed and mode.

For each dataset report arm medians, median paired B minus A differences
and strict win counts for wall through exit ↓, CLI time before writing
the report ↓ and process peak RSS through exit ↓ in bytes and MiB.
Include ordering and publication of the CSV in B. Missing measured exit
peaks suppress the paired RAM comparison. A produces just the scores
and normal run files. It does not run the separate export commands.
There is no speed or adoption threshold.
