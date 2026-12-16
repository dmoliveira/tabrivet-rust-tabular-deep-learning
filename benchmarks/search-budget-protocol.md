# What does a four-trial search miss?

16 December 2026 (Sydney). Freeze this design before implementing or
running sampled searches. Compare two ways to tune the **same** TabRivet
ranker on the same data. No test scores, refits or changes to the split.

## Twelve settings, three model seeds

Use `examples/restaurants/ranking.yaml`: rank by rating within diner,
610 training rows from 72 diners, 238 validation rows from 28 others.
Fit the eight categorical inputs on training only. Native CPU, one
thread, one residual block, batch size 64, shuffle 16 queries, 25 epochs
at most, strict validation improvements. Use `examples/restaurants/search.yaml`:
two widths (8, 16), three learning rates (0.001, 0.003, 0.01), two
patience values (2, 5). Number trials 1–12 in this order, patience
changing fastest. Run seeds 42, 7, 123 for **every** included trial.

- A: omit the `sample` line. Fit all 12 settings (36 fits).
- B: choose four distinct settings (12 fits). Search seed **2026** in
  warm-up and rounds 1 and 4, **7** in rounds 2 and 5, **123** in rounds
  3 and 6. Never choose a search seed by its result.

Draw a prefix of a Fisher–Yates shuffle using `ChaCha8Rng::seed_from_u64`
and `rand` 0.10 `Uniform<u32>` on `[i,12)` at steps i = 0, 1, 2, 3.
Sort the chosen trial numbers before fitting. Preserve their original
numbers in paths and results. Check against an independent shuffle of
a materialized array. Record the dry runs before starting any fits.

Rank by mean validation loss ↓ across the three model seeds. Each score
is `1 − NDCG@10` at that fit's selected epoch. Ties keep grid order.
Deploy the first seed of the winning trial. Report winning trial,
mean validation NDCG@10 ↑ and gap from exhaustive for **each** search
seed. The three samples can overlap. These are validation results for
one split, not independent estimates of generalization.

## Cost and acceptance

One release executable. Use `xtask measure` for each fresh `tune`
process on macOS or Linux. Exclude one AB warm-up; then alternate
AB, BA, AB, BA, AB, BA. Run serially without other builds or benchmarks.
Retain the first complete valid 14 commands (336 fits). Include all
input scans, training, checkpoint writes, selection and JSON output in
wall time through exit. Keep planning probes and audits outside the
timers. Use exit peak RSS bytes, also show MiB. If any measured exit
counter is unavailable omit the paired RAM summary. Show arm medians,
median within-round B − A and strict wins over six measured pairs.
Count completed epochs separately from selected epochs.

Bind the protocol, CLI, recipes, CSVs and observed results to their
identities. Check saved reports, selected settings and paths, trial
order, seed order, selected and completed epochs, full selected metrics
and `best.safetensors` content hashes. Every occurrence of a trial
must match the exhaustive search for the same model seed. Retain
individual process costs and enough evidence to reconstruct all four
leaderboards and paired comparisons offline. Report unfavorable results.
