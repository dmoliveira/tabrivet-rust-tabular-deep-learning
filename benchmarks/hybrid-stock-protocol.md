# What if only some products are available?

16 December 2026 (Sydney). Freeze before extending the hybrid index.
Test how a fixed list of available products changes **two-source**
recommendations for shoppers who did not contribute to the buyer graph.
Unlike [one-source text search](story-filter-protocol.md), eliminating
an item can change the remaining rank votes and their order.

## Inputs

Use D. Chen, [UCI Online Retail](https://doi.org/10.24432/C5BW33),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Verify the
[four source CSV digests](decay-protocol.md#data-and-clock). Keep the
pre-April 2011 descriptions and original zero-based IDs. The bundled
128 products (79,150 purchase days by shopper and item) overlap with
the full 2,877 products (302,614 rows). IDs are local to each catalog.

Use the [incoming shopper split](hybrid-age-protocol.md#freeze-the-products-and-the-reference-shoppers).
Day zero is 1 December 2010. Rehearse **both** catalogs on days
[243, 304), August–September 2011, before scoring [304, 365),
October–November 2011. These windows have appeared in earlier studies.
Check the original full-window digests against the requests and
hybrid-age archives. No hyperparameter selection or model fitting
on future purchases.

At each cutoff take every earlier shopper. Use **even shopper IDs** to
build the reference graph and query with **odd IDs**, in order. Let H
count distinct earlier purchase days, T be TF-IDF on descriptions (up to
16,384 terms), and G be `presence_neighbors(10, 1, budget)` on reference
H. Use 64 MiB logical budgets for each matrix operation and the combined
index. Use all available history, including purchases now unavailable.
Keep the same matrices for both methods. **Available** means catalog ID
divisible by four: 32 or 720 products. This is synthetic, not observed
inventory. Always exclude items in the original shopper history.

## Two top-50 lists

1. **After:** retrieve up to 50 positive unseen scores from each of
   `normalize(H T) Tᵀ` and `H G`. Fuse and keep the best 50, then remove
   unavailable IDs and close gaps without changing scores or refilling.
2. **Within:** restrict both sources to available, unseen IDs **before**
   selecting each top 50. Start each list at rank one, fuse and keep the
   best 50. Only the outputs are restricted. Do not change features,
   history, graph construction, TF-IDF weights or the catalog layout.

Use equal reciprocal rank votes `1 / (60 + rank)` rounded to f32 after
f64 division. Smaller IDs win ties in both sources and after summation.
Use a separate untimed sparse product with full-width score arrays and
full sorting to check all IDs and f32 score bits for both methods. Also
verify the Within batch, ordered callback and resident session agree.
Exercise independent content and behavior overrides and changing lists
in SDK checks; keep both signals at Count for this comparison.

## Quality and speed

Labels are distinct purchases in the 61 days starting at the cutoff.
Use **every** label, even seen or unavailable, in the ideal ranking and
recall denominator. Score every returning buyer, including empty lists
as zero. Count all incoming shoppers, including nonreturners, in cost,
short lists and distinct product coverage. Report available unseen
positive counts separately. Retain shopper IDs, original history IDs,
labels and both ordered lists including score bits for offline replay.

Primary: **Within minus After, mean buyer NDCG@10 ↑**, 2,877 products,
October–November. Also report recall@50 ↑, paired wins/ties/losses
(absolute tolerance 1e-12) and paired buyer percentile 95% intervals
using 10,000 [shared SplitMix64 draws](../xtask/src/compare/resample.rs),
seed 42, ascending buyer ID. A positive quality claim requires the
primary interval strictly above zero. Check recall separately.

Measure both October workloads, small then full. These are different
answers, not a speed comparison at fixed quality. Follow the [two
clocks](story-filter-protocol.md#clocks-and-memory) and [build guard](story-filter-isolation.md):
one release inference-only worker, one CPU caller, separate throughput
and latency processes, one warm-up per side and clock, six alternating
pairs per clock starting with After. Keep the first complete eligible
collection. Retain 10 passes of the incoming shoppers per process.
Prepare inputs, graph, index and ID slice first. Exclude first call
and full answer verification pass from warm time. Include row access,
selection, After’s availability filter and consumption of the output.
Keep sorted IDs and a reusable output buffer for both. Report warm
ns/shopper ↓, shoppers/s ↑, p50/p95/p99 ↓, process wall time ↓ and peak
RSS through exit in bytes and MiB ↓, with unavailable counters null.
Measure retained caller buffer capacities separately. Report paired
changes before taking medians. No extrapolation to real stock or sales.
