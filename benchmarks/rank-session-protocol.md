# Can one query reuse the previous query’s memory?

16 December 2026 (Sydney), before changing the Rust predictor. A caller
needs only the first ten candidates with their scores. Compare the existing
batch SDK with a caller-owned CPU ranking session. Keep the model and
inputs fixed. The primary comparison is **warm time per complete query ↓**
on encoded dense Retail rows. Report every dataset and input separately.

## Fixed inputs

Reuse the seed-42 **Uniform** models and validation prefixes from the
[three-dataset study](rank-weighting-protocol.md). Use its
[manifest](results/native-rank-weighting.json) at `c6dcc0a` for model
content, validation CSV and prefix SHA-256. Use the first 128 complete
queries (all 28 diners) in original order, including zero-gain queries.
No refit or new selection during measurement.

| Dataset | Queries | Candidates | Encoded width | Passes | Calls per worker |
| --- | ---: | ---: | ---: | ---: | ---: |
| Retail | 128 | 16,384 | 12 | 32 | 4,096 |
| Microsoft Web | 128 | 37,259 | 16 | 32 | 4,096 |
| Restaurants | 28 | 238 | 38 | 512 | 14,336 |

For each dataset compare four inputs, in this order:

1. **Dense**: fitted float32 rows, `predict_transformed`.
2. **Rows**: borrowed, already parsed `Row`s in schema order,
   `predict_mixed_batch`. Include fitted encoding in the clock.
3. **CSR**: the same fitted values, sorted nonzero columns, `predict_sparse`.
4. **Embeddings**: unmodified width-16 last hidden layer from that model,
   `predict_embeddings`. This measures only the output head and selection.

Use the corresponding input for both sides. The batch path collects the
ranking scores from `Prediction`, then uses `ranking::top_k`. Read both
the selected indices and their scores. The session returns a borrowed,
best-first slice. Consume the same `(index, score)` values on both paths.
Earlier input wins every exact tie, including signed zero. Short lists
return all candidates. This baseline uses the public SDK, not the custom
insertion selector from the earlier XGBoost worker.

Require exact float32 candidate scores and selected positions against
the archived validation prefix. Verify the batch path for every score,
and both paths for every selected index and score; also replay with
`k` covering the whole query outside the timers. For each returned list,
hash its length as a little-endian `u32`, then each zero-based within-query
index (`u32`) and score bits (`f32`) in rank order using SHA-256.
Exercise missing, unseen and hashed categories, negative scores, ties
at the cutoff, invalid input followed by reuse and batch limits separately.

## Measurements

* One release Rust `--no-default-features` worker for both sides.
  One CPU caller, no concurrent benchmark processes. Preload one input
  representation per trial. Record model loading, session setup and first
  call separately. Warm with a complete output verification pass.
* Time consecutive complete passes with one outer clock. Include scoring,
  stable selection, equivalent `black_box` consumption and dropping owned
  outputs. Exclude preparation, load, setup, warm-up, hashing and reporting.
  Report queries/s ↑, elapsed time per call ↓, process wall time ↓ and
  peak resident bytes through exit ↓ (also MiB; unknown peaks stay null).
* Use separate fresh processes for latency. Record every call in integer
  nanoseconds as exact frequency bins, including slow calls. Take p50,
  p95 and p99 ↓ at one-based `ceil(p × calls / 100)` in each process.
  Do not subtract clock overhead or use histogram workers for peak RAM.
* For each input and timer, discard one warm-up process per side; then
  measure six pairs, alternating which side runs first, batch first in
  round one. Report medians and within-round changes (session − batch).
  Include the number of faster pairs and the range for warm time.
* Count heap events in a separate instrumented process per input, using
  a quiet traversal control and a visible allocation, growth and release
  control. Replay one complete warmed pass. Require **zero allocations,
  reallocations and frees** for the session and identical consumed values.
  Report retained scratch capacity separately from process peak RAM.

Recommend the session for **speed** on an input only if at least five of
six outer-clock pairs improve, median paired time falls by at least 2%
of the batch median, median paired p99 does not increase by more than
5% of the batch median and paired peak RSS does not rise by more than
1 MiB. Otherwise report the measured tradeoff. Keep the existing batch
API for callers that need scores in input order or a parallel batch.
