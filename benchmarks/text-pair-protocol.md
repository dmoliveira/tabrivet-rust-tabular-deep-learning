# Can a text classifier return two results in one pass?

16 December 2026 (Sydney). Freeze before implementing. A caller needs
both the class probabilities and the embedding of one message. Measure
the cost of doing this twice versus sharing the encoding and projection.
Both sides must return the same values. No training or model selection.

## Inputs and outputs

Reuse the [message study](text-calls-protocol.md) validation files, class
order, seed-42 sparse models and document order. For each row below
measure logistic, then ReLU with 32 hidden units. Include every document,
including those with no known terms. **Primary: warm ns/message ↓ for
June headlines with ReLU 32.** Publish all six comparisons.

| Input in order | Terms | Documents | Classes | Passes | Messages per process |
| --- | ---: | ---: | ---: | ---: | ---: |
| Amazon and IMDb · words | 1,168 | 412 | 2 | 256 | 105,472 |
| Amazon and IMDb · words and character triples | 3,477 | 412 | 2 | 256 | 105,472 |
| June headlines · words | 23,104 | 67,257 | 4 | 2 | 134,514 |

Both sides load the same frozen predictor and create **one** reusable
Rust text session per process. Neither side copies the returned slices.

* **Separate:** call `predict_one`, consume the probabilities, then call
  `embed_one` on the same string and consume its vector.
* **Together:** call `predict_with_embedding` once. Consume both borrowed
  slices in the same order. Compute the head and softmax in `f64` before
  rounding probabilities to `f32`. Return logits before softmax for
  logistic models and post-ReLU hidden values for the other models.

Check original input and model content SHA-256, vocabulary size, label
order and the original probability CSV. Hash probabilities and embeddings
separately as row-major little-endian `f32` bits. Verify both against the
existing two independent CSR operations and check all rows in a warm-up
pass in every worker. Bind both worker digests, requests, outputs and
measurements in the archive. Separately verify that the combined CSV
matches both original exports, including headings, labels and row order.

## Clocks and decision

Use the [two message clocks](text-calls-protocol.md#process-and-timing-boundaries).
One native release `--no-default-features` worker for both sides, one
CPU caller. Run serially without other builds or benchmarks. Keep the
first valid run. Include tokenization, scoring and equivalent `black_box`
consumption of the two slices. Exclude loading, setup, first call, CSV
parsing, warm-up, hashes and output writes from the warm timer. Count
one complete pair of outputs as one message on both sides.

For each workload and clock, discard one fresh process per side, then
measure six fresh pairs alternating order, separate first in round one.
Use one outer clock for warm time, messages/s ↑, process wall ms ↓ and
peak RSS through exit in bytes and MiB ↓. In separate processes retain
exact integer-ns histograms for nearest-rank p50, p95 and p99 ↓. Keep
zero ticks. Report medians and median within-pair changes (together
minus separate). Measure retained buffer capacity and warmed allocations,
resizes and frees on one full pass in a separate probe with quiet and
positive controls. Require fixed capacity and zero warmed heap events
on both paths for these inputs.

Recommend the joint call for speed on a workload only with at least
five strict warm wins, paired time reduction ≥10% of the separate
median, paired p99 increase ≤5% of its separate median and paired peak
RAM increase ≤1 MiB. Missing peak readings remain null and preclude
a recommendation. These timings apply to callers needing **both**
outputs; they do not measure probability-only calls or CSV throughput.
