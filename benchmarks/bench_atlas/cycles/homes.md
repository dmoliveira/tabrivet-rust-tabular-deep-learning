# Housing and Ames · do the recurring serving costs follow the workers?

Four of the seven [recurring flags](002.md#cost-increases-to-investigate)
concern the main regression splits. Compare the original and pass 002
workers with the **same** saved models. Freeze before collection. This
extends the [single-row replay](latency.md) to scalar regression outputs.

| Split and worker | Request | Original → 001 → 002 p95, µs |
|---|---|---:|
| Housing · XGBoost | One row | 14.000 → 25.167 → 45.833 |
| Housing · XGBoost | 64 rows | 148.334 → 214.916 → 287.583 |
| Ames · XGBoost | 64 rows | 309.083 → 506.250 → 450.042 |
| Ames · sklearn ridge | 64 rows | 38.875 → 63.625 → 112.958 |

Use the original Housing (23 encoded columns) and Ames (416) model,
test-score and first-64-row probe hashes. Verify each cold, single and
batch output against the original served bytes and the recorded full-score
tolerance check. The seven original served SHA-256 values, keyed by
`housing-tree-42` etc. and `ames-linear`, have sorted compact JSON digest
`7d217f629e5bd0bae3ea4bf6eca942dc8a7c0f732d0251aa16fe92bfb1823e90`.
Do not round away the small Ames ridge difference against the full export.

Run six blocks: Housing tree seeds 42, 7, 123, Ames tree seeds 42, 7,
123, then Ames ridge. Start with the original worker, alternate by model
within a block and reverse all pairs on the next block. Use the same two
worker builds, script versions, libraries and thread settings as in the
single-row replay. Keep all 42 pairs, with fresh processes, one cold call,
64 warm-ups per size, 512 timed singles and 128 timed batches per worker.
Retain every clock; report nearest-rank p95, its range and worker peak RSS.

Apply the [cost screen](README.md#cost-screen) separately to each of the
four rows above: at least 25% and at least 1 µs for singles or 10 µs for
batches. Require the median of the model medians and a strict majority
of model medians to cross both limits. Also require a strict majority
of pairs to cross both limits in **each execution order**. Other request
sizes are descriptive. A negative result neither establishes equivalence
nor explains the slow passes.
