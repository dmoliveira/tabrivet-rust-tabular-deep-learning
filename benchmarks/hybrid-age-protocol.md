# Which part of a hybrid search should use recent purchases?

16 December 2026 (Sydney), at `50155a3`. Plan before changing the index.
The [repeat-bonus study](decay-protocol.md) changed an additive score.
Here we change the **query** supplied to each search. We never add a
bonus. Can an interest in a recent product improve the first ten results
without losing too many purchases from the first fifty?

## Freeze the products and the reference shoppers

Use the [same UCI Online Retail inputs and clock](decay-protocol.md#data-and-clock)
(CC BY 4.0), including the four CSV hashes there. Primary catalog: 2,877
products, 302,614 distinct shopper–item–day rows. Sensitivity: 128 products
and 79,150 rows. The catalogs overlap and IDs are local to each extraction.
Keep product order and pre-April descriptions. Fit TF-IDF on descriptions
only, up to 16,384 terms, and call the resulting matrix `T`.

Day 0 is 1 December 2010. For each cutoff `c`, take all shoppers observed
on days `d < c`. Count distinct earlier purchase days in `H` and sum
`2^(-(c-d)/60)` over those same days in `A`. Use `before_with_decay`:
oldest first, sum in f64, round each total once to f32. Keep the original
`H` for membership, graph construction and discovery. Check equal support
on these inputs. Labels are distinct products purchased in `[c, c + 61)`.
Never condition retrieval or timing on buying in this interval.

| Design | Build the graph on | Query and evaluate |
| --- | --- | --- |
| All (primary) | Every shopper in the prefix | The same shoppers |
| Incoming | Even shopper IDs only | Odd shopper IDs only |

Use the **shopper ID**, not the row offset. Incoming shoppers have a
history but contributed no links. Build the graph from scratch on the
reference partition. Neither the two designs nor successive periods
are independent replications.

## One index, four queries

Build `G = H_reference.presence_neighbors(10, 1, budget)` and one
`HybridIndex` from `T` and `G` per catalog, cutoff and design. Do not
change links or descriptions across the four rows below. In the text
branch take `normalize(X T) Tᵀ`. In the buyer branch take `Z G`.

| ID | Rule | X · text | Z · buyers |
| ---: | --- | --- | --- |
| 0 | Count | H | H |
| 1 | Both | A | A |
| 2 | Text | A | H |
| 3 | Buyers | H | A |

Keep up to 50 positive items per branch. Combine equal rank votes
`1 / (60 + rank)` starting at rank one, retaining the top 50. Smaller
IDs break ties at every stage. The rank constant and the half-life
are independent. Keep repeats eligible, with no reranking. For each
rule, verify the scored CSR against separately materialized products
and `fuse_ranks`. For Count and Both also check the original single-input
API. Use 64 MiB logical limits separately for extra affinity, each row
selection, graph, combined index and each sparse output.

1. Rehearse the four fixed rules on days 121, 182 and 243. No tuning.
   In August–September, require the Count windows, graphs and scored
   pools to match [all shoppers](results/native-index.json), the
   [ten-link graphs](results/native-related.json) and
   [incoming shoppers](results/native-requests.json), including query
   digests for the incoming partition. The full catalog must reproduce
   156,550 and 78,267 results, the smaller one 129,538 and 65,345.
2. Save the settings, input, protocol, worker and reference hashes and
   rehearsal results before final scoring. Use day 304 once for these
   contrasts. This is a later period, already seen in other studies.
   Archive shopper IDs, gaps since last purchase, prior item IDs, labels,
   ordered IDs, per-buyer metrics and scored-pool hashes. Verification
   reruns must reproduce these outputs with the same settings.

## Decision

Primary: **Both minus Count**, mean buyer NDCG@10 ↑ on all shoppers in
the full October–November catalog. Also compare Text and Buyers separately
to Count as diagnostic contrasts. For NDCG@10 and recall@50 ↑ include
every label in the ideal or denominator, even on an empty list. Report
buyers and zero-label shoppers separately. Include all shoppers in list
lengths, catalog coverage and cost. Show repeat and first-time hits at
10 and 50. Count buyers going from zero first-time hits to at least one
and those going the other way at each cutoff.

For each contrast report paired means, wins/ties/losses (tolerance
`1e-12`) and 95% paired buyer bootstrap intervals. Use 10,000 samples
with replacement, ascending buyer ID, [SplitMix64 state 42 and linear
interpolation](../xtask/src/compare/resample.rs), sharing draws between
metrics. Intervals condition on that graph and period. For Both vs Count
also compare the shorter of the two lists per buyer without dropping
labels, and report gaps ≤30 vs >30 days separately.

Recommend Both over Count only if the primary NDCG gain is at least
0.003 with a strictly positive lower bound, the recall lower bound is
at least −0.005, first-time-hit buyers@10 do not decrease, and incoming
full-catalog NDCG also improves. Check costs below. The two mixed rules
cannot replace the primary comparison after looking at scores.

## Time and RAM

Use one locked release worker, one CPU caller, one process at a time.
At day 304 time each design and catalog separately. Exclude one warm-up
per rule. Run eight fresh-process rounds, twice through these orders:
`0 1 3 2`, `1 2 0 3`, `2 3 1 0`, `3 0 2 1`. This balances position
and immediate predecessor. Verify the input, graph and scored results.

- Batch: measure prefix and query preparation, index build including the
  graph, and top-50 retrieval. Measure wall time and peak RSS through exit
  including loading, TF-IDF and checksums, excluding label evaluation.
  Count needs no decay matrix. Report extra logical CSR bytes separately.
- Warm sessions: separate processes in the same order. Prepare all rows
  and the index first. Warm one complete pass, then time ten passes in
  query order, including copying each top 50. Check the IDs and scores
  outside the timer. Report per-process nearest-rank p50, p95 and p99.
- Report medians and ranges and paired changes vs Count. Flag a primary
  median paired increase above 10% in wall time or warm p95, or over
  3 MiB in peak RSS, as a reason to keep the rule opt-in. Missing peaks
  stay unavailable. The comparison measures retrieval of recorded orders.

Separately check compatibility and cost of the single-input API against
`50155a3` on August incoming requests with `cargo xtask request-speed`:
same scores, 32 passes, one excluded warm-up and six alternating pairs
per method. Investigate median paired increases over 5% of control
session p50 or p95, or 1 MiB in peak RSS, before keeping the extension.
