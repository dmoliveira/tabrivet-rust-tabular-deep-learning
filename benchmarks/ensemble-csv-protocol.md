# Reuse ensemble class probabilities across CSV batches

17 December 2026 (Sydney). Plan before changing `7761226`. The independent
ensemble decodes an owned probability vector per member and row, even
when the caller only wants a CSV or a summary. Can one reusable buffer
per batch remove those allocations without changing the served scores?
Use the same arithmetic for the new detailed and grouped reports.

## Inputs and correctness

Reuse the independent models from the [shared study](shared-ensemble.md),
in order 42, 7, 123. Verify the model content IDs, validation inputs and
mean prediction files against the published manifest. Use one caller,
512 rows per batch, including the final partial batch. No training or test
rows in the cost measurements.

Use Spambase (875 rows) then Digits (769). For each, use three resident
models on one copy, then 32 copies under one header (28,000 and 24,608
rows). For controls, use one copy with three streamed models, then one
resident model (42) via `Ensemble`. For each case measure the ordinary
summary, then export. This gives **16 workloads**. Repetition adds no
independent information about quality.

- Require exact summary equality across builds. Require every exported
  byte, including the header, to match the corresponding archived CSV,
  repeating only its data rows when necessary. Check warm-ups too.
- Independently check detailed reports from the original probabilities
  on both splits, using the SDK log loss floor of `1e-15`, without
  renormalizing. Check `word_freq_make` and `p33` groups respectively,
  and binary review at 1, 5, 10, 20, 50 and 100%. Expect identical
  counts and tie sets; allow `1e-13` relative or `2e-15` absolute error
  for floating sums on one copy. Check the single-member logit winner
  when probabilities round to a tie. Keep the streamed digest checks.

## Measure separately

Build both versions with `--locked --profile inference --no-default-features`.
Use the same [allocation probe](native/ensemble_csv_alloc.rs) for both.
Load models, warm up once, then count one complete file call including
opening, parsing and closing the CSV. Include streamed model reloads
and atomic export. Exclude hashes, output verification and cleanup.
Check the quiet and allocating controls, balanced allocations and frees,
and balanced bytes. Keep the counters out of the timing processes.

The primary measure is **heap requests ↓** (allocations plus reallocations)
for the three-resident Digits summary on 32 copies. To adopt the change
for existing CSV calls, require at least two fewer requests per row on
all three-resident workloads, no increase in requests or allocated bytes
on any workload and exact correctness. If this fails, keep the old CSV
path and evaluate diagnostics separately.

For each workload, run the uninstrumented `ensemble` CLI in fresh
processes: one excluded warm-up pair, then six pairs, alternating the
first build, previous first in round one. Use the [build guard](story-filter-isolation.md)
before each pair and after each side. Retain the first clear attempt at
every position and the full attempt ledger. Use a new path per export.

Report medians for `evaluate_seconds` or `predict_seconds` ↓, process
wall time ↓ and exit peak RSS ↓ in bytes and MiB, retaining nulls.
Compare within pairs before taking the median; show strict wins. Flag
a median paired operation time rise over 5% or a median paired RSS rise
over 1 MiB. Claim a speedup for a workload only if the median paired
percentage change in operation time is at most −5% and at least five
of six pairs are faster. Report all workloads including controls.
