# Can we reuse memory between messages?

16 December 2026 (Sydney). Plan before changing the Rust predictor.
Compare a fresh owned `Vec<f32>` from `Predictor::predict_one` with a
borrowed probability slice from a caller-owned session. Both keep the
model open. The primary metric is **warm time per call ↓** from a loop
with one outer clock. Report each workload separately, including losses.

## Frozen inputs

Use the original, ordered validation CSVs and seed-42 checkpoints from
the [sentiment](sentiment-protocol.md) and [news](news-protocol.md)
studies. For each encoding, use both logistic and one-hidden-layer
ReLU (width 32). No new fitting or model selection in the comparison.

| Input | Columns | Rows | Passes per trial | Calls |
| --- | ---: | ---: | ---: | ---: |
| Amazon and IMDb · words | 1,168 | 412 | 256 | 105,472 |
| Amazon and IMDb · words and character triples | 3,477 | 412 | 256 | 105,472 |
| June headlines · words | 23,104 | 67,257 | 2 | 134,514 |

Require the input SHA-256, verified model content digest, class order,
row count and canonical float32 probability CSV digest to match the
published study for each model. Also compare an ordered SHA-256 over
the little-endian float32 bits. Check against batched CSR outside timing.

## Process and timing boundaries

1. Use one release `--no-default-features` Rust worker for both modes,
   one caller, one document per request. Start a fresh process for each
   mode and trial. Preload the input strings and predictor. Record setup
   and the first call separately. Warm each worker with one complete
   verification pass before timing.
2. Time whole passes in the order above. Include tokenization, lookup,
   sorting, prediction, equivalent `black_box` consumption and dropping
   the owned result. Exclude startup, loading, CSV parsing, hashing,
   validation and logging from this inner time. Measure process wall
   time and peak resident bytes separately. Report missing peaks as null.
3. In separate fresh processes, time each call individually in integer
   nanoseconds, including all rows and recording exact frequencies. Read
   p50, p95 and p99 at the one-based rank `ceil(p × calls / 100)`. Use
   the outer-clock runs for peak RAM and throughput, so a sample array
   cannot raise the reported peak. No clock overhead subtraction.
4. For each workload and timer, discard one process per mode, then use
   six paired rounds, alternating owned first and session first. Report
   medians, paired differences (session minus owned), range and number
   of wins. Keep warm-ups for output verification only.
5. Count Rust allocator calls separately with instrumentation disabled
   in the timed workers. Compare warmed successful ASCII, non-ASCII
   and original mixed inputs. Require a quiet traversal control, a
   visible allocation and growth control, and zero allocation, resize
   and free events for the warmed ASCII session replay. Check Unicode
   casing, empty rows, duplicate terms, size limits and reuse after
   rejected inputs independently.
