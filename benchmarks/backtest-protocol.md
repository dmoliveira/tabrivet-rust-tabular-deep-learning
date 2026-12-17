# Can one command reproduce all five weekly forecasts?

17 December 2026, `61aff71`. Before implementing `backtest`. The
[five-week comparison](time-folds-protocol.md) is already public. Use
its native models and predictions as fixed references. This checks a
new workflow, not a new model choice or a repeat of that comparison.

## Hold everything but the workflow fixed

Use only the 12,669 rows of `examples/energy/train.csv` and its
`forecast.yaml` recipe. See the [original protocol](time-folds-protocol.md)
for the extraction, CC BY 4.0 attribution, hashes, clock checks, ten
windows and fit settings. Leave the original validation and test data
closed. Read these two archives, without running XGBoost:

```text
2f0ccb38da341d2e3fdd09baf2f6ec9e550e2fcb84948335d4a26bdff2d3b1c8  native-time-folds.json
0a7ca7ee7e8b682439b7defe80b424fd8da3af8599f6f1c95511d3e88ce4ce34  time-folds.jsonl.gz
```

Run one native CPU release CLI with `--out-of-fold` in a fresh process
for each history and training seed. Expanding then Rolling, seeds 42,
7, 123 within each. Run serially, one compute thread, no warm-ups,
other builds or benchmarks. Keep the first complete valid schedule.
No selection among seeds, retries for performance, row weights, tuning,
refitting or prediction averaging. In each command, train five fresh
networks in chronological order. Only the earlier selection week can
choose the checkpoint. Each network retains its own fitted transforms.

## Compare every row

Require the original 30 routed CSV digests, the same selected and
completed epochs, and identical model **content** digests on all 30
fits. Preserve each report and the identity of the actual executable.
Compare all 30,240 exported values to the original f64 predictions
bit for bit. Require exactly `source_row,fold,prediction` with one-based
data records 7,630 through 12,669, in order, fold numbers 0–4, no other
rows. Verify export byte counts and SHA-256. Independently calculate:

* **Pooled:** RMSE ↓ and MAE ↓ (Wh) and R² ↑ over all 5,040 errors
  in order, with one global observed mean for R².
* **Equal fold:** average each of the five finalized weekly scores.
  Compare against the pooled result within each seed and history.
  Match weekly, pooled and equal-fold scores within `1e-9` absolute.

Test non-ranking objectives, different scales, partial batches, quoted
records, expired history, gaps, zero-weight windows and changes to
held-out labels. Check that invalid input, interruption and collisions
cannot publish an incomplete report or prediction file.

## Account for the work

Compare full **source CSV** scans with using `time-folds` five times
with `--origin`, once per week. Count the original input bytes each
scan consumes, not disk traffic. Account separately for a temporary
normalized snapshot, retained split CSVs and exported CSV bytes.
Require fewer source scans and no per-source-row in-memory index or
in-memory prediction collection. Each held-out batch should need one
forward pass for both scores and export.

Report medians across three commands per history: wall seconds ↓ and
process peak RSS ↓ through exit (bytes and MiB). Keep the in-command
timer and pre-report peak distinct; leave unavailable counters null
and suppress an incomplete median. These are descriptive costs on one
host. No speedup, RSS reduction or quality claim.
