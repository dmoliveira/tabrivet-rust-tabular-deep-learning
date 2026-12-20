# Can we skip the empty part of a shared input?

20 December 2026 UTC. Plan before changing the native raw-row path.
The question is about **heap work per prediction**. A 256-bucket key
can take a model over the 256-channel inline limit, even when a caller
supplies only two numbers and one string.

## One change

Start at `6a95b5a5a0d169a89905690ee755d73fce2ece52`. In **Dense scratch**,
`src/predict/shared/serial.rs` has SHA-256
`1ff23620baee9faa3354464f61502dfa2d8b653fa9d76842520ac70a9404f787`.
Encode a full float32 row, borrowing the buffer across a serial call.
In **Active IDs**, if the fitted width exceeds 256, the numeric prefix
including flags fits in 256 and there are 1–32 categorical fields,
gather the active absolute IDs once per row in bounded inline storage.
Reuse the existing mixed projection for all heads. Preserve validation,
error precedence, scaling, column order, factor multiplication, member
order, batch limits and pool dispatch. Use the original path otherwise.
Compare identical production files except this input change. Record
both source identities, binaries and the common worker source.

## Same buyers and same models

Use the [Online Retail generator](../examples/repurchases.rs) and
[chronological windows](README.md#hashing-shopper-and-product-keys)
without `--include-test`. Only earlier purchases enter a feature.
Each row asks whether a shopper bought a product again in the next
61 days. The same pair may recur at later cutoffs.

| Split | Cutoff days | Rows | Positive | CSV SHA-256 |
| --- | --- | ---: | ---: | --- |
| Train | 121, 182 | 44,884 | 8,049 | `4f12768dac46ac43c348979a226f5625a121af9f27bcd9333f593db96d7a016f` |
| Validation | 243 | 30,946 | 5,739 | `369d165e4a8e075339684aa051f6e77fb3228d5b49fc4a53e1d534d71f01d73d` |

For **128, 256, 4,096** buckets, in that order, take the
[binary recipe](../examples/retail/repurchase.yaml), SHA-256
`f83ff224f7c51f909221be3a69f764c14d84eb2a82e9eaa90c42d6ab94d71dd1`.
Set `schema.hash_buckets.key` to that count and add
`model.shared_members: 3`. Keep width 16, one block, training seed
42, one thread and the original epoch and early-stopping rules.
Fit each model once on the baseline, with scaling and vocabulary
from training only. Save validation predictions from that CLI at
batch 512: mean, mean top 1, and member index 1. Bind model content,
input and answer digests before comparing. Report validation log loss
↓ and hits ↑ as identity checks, without choosing a bucket count.

An independent reconstruction from the bundled events predicts
134, 262 and 4,096 fitted columns respectively. The largest hash
table has 4,090 occupied training buckets. Ten validation rows map
to five previously empty buckets; these contribute no categorical
slot. Count these rows even though their key is unseen.

## Count one pass per request

Use Rust 1.100.1, native 64-bit CPU, `--locked --release
--no-default-features`, `RAYON_NUM_THREADS=1` and `stats_alloc` 0.1.10.
Run six fresh processes sequentially, three models in order on Dense
scratch then the same three on Active IDs. Per model:

| Prediction | Inputs, in order | Passes |
| --- | --- | ---: |
| Full mean | Direct, Rows 1, Rows 32, Rows 512 | 4 |
| Top 1 | Direct, Rows 1, Rows 32, Rows 512 | 4 |
| Full member 1 | Rows 1, Rows 32, Rows 512 | 3 |
| Full mean controls | Dense 32, CSR 32 | 2 |

Every pass preserves file order, including the final 2 or 226 rows.
Direct uses `predict_mixed` or `top_classes`. Rows includes raw
encoding. Prepare fitted controls outside the counters. Keep their
buffers bounded by processing one input batch at a time. In each
case verify one complete warm-up, then one counted pass. Verify all
class IDs and probability bits, including the full-distribution
probability in top 1, against the corresponding baseline CSV.
This gives **39 measured passes, 479,259 calls and 1,206,894 rows per
build**, excluding warm-up. Keep the first valid collection, recording
any failures before retrying.

Use [allocator controls](native/allocations.rs). Count only the SDK
call through release of its owned answer. Require quiet verification,
balanced count and bytes per call and allocation-free drop. Report
cumulative allocated bytes ↓, requests (allocations plus resizes) ↓,
resizes ↓ and largest answer (heap bytes released at drop) ↓. Report
peak RSS per process including setup where available; preserve unknown
as null. These counters do not measure stack space or latency.

## Decision

Primary: **256 buckets, Direct full mean**. Require ≥90% fewer
allocated bytes and ≥50% fewer requests. All 22 affected cases must
remove exactly one fitted-width float32 buffer per call. All 17
controls must have identical counts and bytes. Require unchanged
largest answers, zero resizes and exact predictions everywhere.
Before adopting, test exact, hashed, missing, pooled and unseen
levels, multiple active columns, piecewise numeric inputs, malformed
rows and both sides of the inline and parallel cutoffs. No speed or
process-memory claim follows from allocation counts.
