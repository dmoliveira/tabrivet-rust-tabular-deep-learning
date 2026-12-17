# Can we skip the zeros and keep every cosine?

17 December 2026 (Sydney). Plan at `1d40fd6`, before implementing
CSR cosine search. A product description has only a handful of words.
In the larger catalog, just **12,764 of 5,201,616** coordinates are
nonzero. Can we keep the sparse rows through serving and return exactly
the same shortlist, including products with zero similarity?

## Freeze the answers before changing storage

Use the two [Online Retail extracts and CSV digests](decay-protocol.md#data-and-clock)
from D. Chen, [UCI](https://doi.org/10.24432/C5BW33), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Use **Within** from the [dense protocol](dense-filter-protocol.md) at
day 304, on 128 products first, then 2,877. The extracts overlap and
use local IDs. No tuning or new outcome study. All input events must
precede 1 October 2011. A product is eligible if sold in the preceding
seven days and never bought by this shopper. Keep the original ID order.

Fit TF-IDF on each pre-April catalog with the same 16,384 term limit.
Sum product vectors by number of earlier purchase days in ascending
product order, then normalize each shopper row. Use the same 64 MiB
logical budget per matrix. Keep every earlier shopper in ascending ID
order, regardless of later purchases.

| Products | Width | Product nonzeros | Shoppers | Profile nonzeros | Active | Eligible pairs | Fewest eligible | Results per pass |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 233 | 581 | 3,351 | 111,212 | 126 | 385,429 | 10 | 167,415 |
| 2,877 | 1,808 | 12,764 | 3,602 | 361,977 | 1,551 | 5,447,715 | 636 | 180,100 |

SHA-256 from an independent CSV implementation. Hash product and query
rows as row-major little-endian f32, with omitted positions `+0.0`.
Hash eligibility as in the dense plan. For each answer append a `u8`
count and every original ID `u32` and f64 cosine in little-endian order.
Require all four answer digests even when the list is short.

| Products | Record | SHA-256 |
| ---: | --- | --- |
| 128 | Products | `066e7a2e0984b5a3499b64775406a32ed26f066653e11cf608ff353071dac5db` |
| 128 | Profiles | `0c0614e56c72fd356e97d1b13bd3369cfa59f68fe5aacf9e3b3a3bb5b11dcacb` |
| 128 | Eligibility | `93f5a4473682140924a62149fac3883f69b3dec7620dd16d5ca93c770cf949f6` |
| 128 | Float32 | `e6b768cd12173ec9e31e13a39b156c7e888db6a00ed5ecbe011bdd7fed9fa916` |
| 128 | Int8 | `4624bdd8d6dd0fe95339ffc88ab8b43dea0568b710349e7d3bf67bf9fcba7b6c` |
| 2,877 | Products | `b8cf48af27962d06b38d55c90816158a5a3f765d518d2b166148bc67dbb83454` |
| 2,877 | Profiles | `229bd39ff4f7ff8ad51240cb1324a535d17ab9a7e729203cca08a9bc4b9bb20b` |
| 2,877 | Eligibility | `7f4de67314a427fe12ca18d38a9a4416c99dd20c2407e880501a7b941d0ea37d` |
| 2,877 | Float32 | `abac2f4d5fcbc44270e7d0738924ce39faef9fefb27f00aacbedead6a65955ec` |
| 2,877 | Int8 | `61457bb58187dd88ae7cc120123eef5bdd39737bb72c78b3343a909d960db9f1` |

## Compare two complete serving paths

1. **Dense:** convert the products and profiles to contiguous f32.
   Build `CosineIndex::from_embeddings` or `CosineIndex::quantized`
   and call `search_within` with the dense query.
2. **CSR:** keep the profiles sparse. Build a sparse cosine index from
   the same item rows. Reuse one bounded query workspace, heap and
   output list per caller. No dense product or shopper matrix, including
   during verification. An individual query may use a dense scratch row.

Both methods score eligible products only. Use `k = 50`, retaining
zero and negative scores and preferring the smaller ID on a tie. Use
ascending-coordinate f64 products and sums for Float32. For Int8,
round each product and query separately to the nearest signed byte
using `127 × x / max_abs` with halves away from zero. Use integer dots
and lengths from the codes. Divide by the product of the lengths and
clamp to `[−1, 1]`. Independently test negative vectors, signed zeros,
cancellation, rounding, bounds, empty eligibility and invalid requests.
Existing positive-only f32 sparse products solve a different problem.

## Cost and decision

Use one locked release `--no-default-features` binary and one CPU
caller on 64-bit Unix. For each size: Float32, then Int8. Run separate
throughput and latency processes in that order. Each clock has one
excluded warm-up pair, then six alternating pairs starting with Dense
first. Use the [build guard](story-filter-isolation.md). Keep the first
clear pair per slot and the first complete collection (16 warm-up and
96 measured processes). Retain all attempts. Reject changes to the
worker, data or answers. Measure Dense again in its own pairs; no
comparisons to timings from the earlier quality study.

For both sides, load the CSVs, build profiles, check fingerprints,
prepare the index and buffers, time the first request and check one
complete answer digest before the warm clock. Include query and history
access, merging eligibility into a reused ID list, validation, query
preparation, scoring and consuming the results with `black_box`.
Drop owned results inside the clock. Use four passes for 128 products
and one for 2,877. Report setup and first call separately. Include all
costs through exit in process wall time and peak RSS.

Report warm ns/shopper ↓, shoppers/s ↑, nearest-rank p50/p95/p99 ↓
per latency process, wall time ↓ and exit peak RAM ↓ in bytes and MiB
from throughput processes. Report index, profile and retained caller
bytes separately. Medians per side and median paired CSR minus Dense
changes use the same six rounds. A warm percentage uses the Dense
median as denominator. Missing peak observations and flags stay null.

Primary: **2,877 products, Float32**. Require bit-identical answers
everywhere. Call a workload faster only if at least five of six warm
pairs improve, median paired warm time falls at least 10%, paired p99
increases by at most 5% of the Dense median, and complete paired peak
RSS increases by at most 1 MiB. Flag warm or p99 increases above 5%
and peak increases above 1 MiB on every workload. Recommend CSR for
the primary workload only if it qualifies as faster, index plus profile
storage falls at least 50%, and paired peak RSS falls at least 8 MiB.
Keep dense storage the explicit choice for dense inputs.
