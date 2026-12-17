# Which buyers should connect two products?

17 December 2026, `407d229`. Before implementation or scoring. Compare a
new, opt-in item graph with the ten-link [shared-buyer cosine](../docs/related.md).
Can a graph that gives less influence to wide baskets and accounts for
repeat orders put more purchases near the top?

## One clock, two catalogs

Use D. Chen’s [UCI Online Retail](https://doi.org/10.24432/C5BW33)
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Keep the
[existing extraction](../examples/README.md#retrieve-candidates-from-a-larger-catalog),
pre-April 2011 descriptions, local product IDs and [four CSV hashes](decay-protocol.md#data-and-clock).
The 128 products (79,150 shopper–product–day rows) overlap the 2,877
products (302,614 rows). Never join the catalogs.

Day 0 is 1 December 2010. For cutoff `c`, use **all** earlier shoppers
in ascending ID order. `H[u,i]` counts the distinct days `< c` on which
shopper `u` bought product `i`. Labels are distinct products purchased
on `[c, c+61)`. Use the [earlier split](hybrid-age-protocol.md#freeze-the-products-and-the-reference-shoppers):

* **All:** fit the graph and query it with every earlier shopper.
* **Incoming:** fit on even shopper IDs and query with odd IDs. Split
  by ID, not position. Query shoppers have history but supply no links.

Rehearse day **243** (August–September) on both catalogs and cohorts,
small first, All before Incoming. Save the worker, protocol, settings,
source identities and rehearsal results before scoring day **304**
(October–November) in the same order. This later period has been used
before. No parameter search. Keep the first valid outputs.

Check the controls against these files in `benchmarks/results`:

```text
75abf96f5521f4e52af8cc8c5edca59c801542d864ee849ad660fddbd4269442  native-graph-sweep.json
b73767be6b196dbbb13e9eaa9f6f9fe39a7746139ca374af692e49e29b552850  native-hybrid-age-lock.json
0b047bf82146bce9a6b60b6fd2ca8097c05b2c622669e21b125d4e4fa5ff69d5  native-hybrid-age.json
```

Require the ten-link Cosine and Votes graphs and pools from the All
rehearsal sweep. For every case check the reference and query histories,
labels, text matrix, Cosine graph, text and buyer pools, and fused Cosine
scores against the corresponding Count case of the hybrid study.

## Graph and retrieval

Use the [implicit 0.7.3 recommender’s weighting](https://github.com/benfred/implicit/blob/v0.7.3/implicit/nearest_neighbours.py#L209-L258).
Products are documents and shoppers are terms. On reference histories
`X`, let `M` be catalog width, `d[u]` the number of distinct products
in a shopper row, `L[i]` the sum of column `i`, and `mean` the average
of all `M` lengths **including empty columns**. For nonzero counts:

```text
a[u]   = ln(M) − ln(1 + d[u])
n[i]   = 1 − b + b L[i] / mean
W[u,i] = X[u,i] (k1 + 1) / (X[u,i] + k1 n[i]) × a[u]
S[i,j] = sum over u of W[u,i] W[u,j]
```

Use `k1=1.2`, `b=0.75`, the recommender defaults, not the standalone
helper’s defaults. No L2 normalization. A buyer of `M−1` products has
zero weight. A buyer of all `M` has negative weight on both sides.
Use ordered f64 sums, round each final link once to f32. Nonnegative
finite input; empty histories give empty graphs. Reject invalid parameters
and nonfinite stored scores. Test fractional counts, ties, empty columns,
extreme parameters, output limits and direct versus trimmed graphs.

Keep the ten largest **positive off-diagonal** links per product. Drop
self before selection; smaller product IDs win ties. Do not redistribute
scores after trimming. Bound each sparse output or hybrid index to 64 MiB
logical storage. The native graph must not allocate a product square.

| Position | Rule | Graph fit on reference rows | Shopper query |
| ---: | --- | --- | --- |
| 0 | Cosine | Presence cosine, minimum one shared buyer | `H` |
| 1 | BM25 | Weighted dot product above on counts | `H` |
| 2 | Votes | One [peer vote](../docs/peer-votes.md) per eligible shopper | `H` |
| 3 | Binary | Same BM25 formula, replace nonzeros by one **before fitting** | `H` |
| 4 | Cosine + text | Cosine | `H`, fused with text |
| 5 | BM25 + text | BM25 | `H`, fused with text |

Multiply each query by the graph in the existing f32 CSR order. Keep up
to 50 positive results, allowing repeats, with smaller IDs first on ties.
No repeat bonus or reranker. For text, fit TF-IDF with up to 16,384 terms
on the frozen descriptions `T`. Take 50 positive results from
`normalize(H T) Tᵀ`. Fuse with the 50 graph results using equal votes
`1/(60 + rank)` starting at one, keeping up to 50. Check the hybrid
index against the separate products and `fuse_ranks`.

Independently run **implicit 0.7.3** on the same reference counts in
float64, one CPU thread, both dates and both splits. Request `K=M` to
avoid its diagonal and cutoff tie policies. Drop self and nonpositives,
cast to f32 and sort by descending score then ascending ID **before**
trimming to ten. Compare the entire canonical graph and its f32 count
product with the native BM25 graph and pool using [CSR hashes](../examples/retail/checksum.rs).
Report any mismatches. This is an algorithm check, not an assertion that
the libraries have interchangeable `recommend` defaults or timings.

## Quality and costs

Archive ordered lists, shopper IDs, history IDs, gaps since last purchase,
labels, per-buyer scores and scored-matrix digests for the final period.
Use all labels for the ideal ranking and recall denominator. Include
empty lists as zero. Average over returning buyers; count all shoppers
for list lengths, cost and coverage. Report new and repeat hits at 10
and 50 separately.

Primary: **BM25 minus Cosine**, All, 2,877 products, final mean buyer
NDCG@10 ↑. Include recall@50 ↑. Report wins, ties and losses (`1e-12`
absolute) and paired buyer percentile 95% intervals, [10,000 shared
SplitMix64 draws, seed 42](../xtask/src/compare/resample.rs). Also check
the shorter list length per buyer and gaps ≤30 vs >30 days. Compare
BM25 against Votes and Binary and compare both hybrids as diagnostics.
The intervals condition on the period and graph.

Favor BM25 over Cosine on this task only if the primary gain is at least
0.003, its lower bound is positive, the recall lower bound is at least
−0.005, at least as many buyers see a first-time hit at 10, and the full
Incoming NDCG also improves. Report failed checks. Do not substitute a
diagnostic winner.

Measure native **All**, day 304, small then large. One locked release
inference-only worker, `RAYON_NUM_THREADS=1`, fresh serial processes.
Use the [build guard](story-filter-isolation.md) for each pair, including
one warm-up pair, then six alternating pairs starting with Cosine. Keep
all rejected attempts and the first complete clear pairs. No scoring
future purchases inside timed workers. Time building the graph and
retrieving its whole top-50 batch separately. Verify both score hashes
on each run. Report graph and batch ms ↓, wall through exit ↓ (including
input preparation and checksums), exit peak RSS ↓ (bytes and MiB) and
logical graph bytes ↓. Use medians and within-pair changes. Preserve
unavailable peaks as null and withhold the affected comparison. These
methods return different answers; no speed claim at equal quality.
