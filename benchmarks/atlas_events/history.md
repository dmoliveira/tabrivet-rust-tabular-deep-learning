# Can recent products and their successors beat item cosine?

The [OTTO replay](../atlas_temporal/successors-scores.md) used one held-out
event per session. Test the same rule across visits with **one global time
cutoff**. This is an exploratory comparison on two known holdouts. Freeze
the rule before reading the new scores. Never choose a list by its test
results, transaction status or whether the target is a repeat.

## Workload

Use the [original event splits and scoring](PROTOCOL.md) on all 701,528
All Beauty reviews and 2,756,101 RetailRocket events. Use the validation
period in the final fit. Keep the pre-test catalogue, first-appearance
IDs, event types and source order on ties. Use K=10 for All Beauty, K=20
for Rocket. Retain cold starts, simultaneous events, repeat targets and
out-of-catalogue targets in the denominators.

* **Cosine:** replay the existing Rust worker. Require every list to match
  the [ordered ID digest](paired.json) and reproduce all original scores.
* **Recent:** keep up to K distinct available products in reverse order of
  the user's interactions. Fill remaining positions by pre-test distinct
  audience, ties by smaller product ID.
* **Recent + next:** start with those same recent products. Before the
  popularity fill, try the top K non-self successors of the actual last
  product. Count adjacent changes within each user's pre-test history,
  across visits, once per occurrence. Use descending count, then smaller
  ID. Tied training events use source order, which need not reflect intent.
  An absent or unavailable last product has no successors. Earlier known
  products can still appear in the recent list. Skip duplicates throughout.

Generate requests before consuming any event in a user/timestamp group.
After the request, append the whole group to that user's history in source
order. Never update the index during test. Give the Rust list generator
only training pairs, the prior seed, available history and popularity.
Independently reconstruct each list in Python from raw training pairs and
the evolving history. Require exact ordered agreement, full lists, correct
transition count and no duplicate or unavailable IDs. Include a small
tied-count, duplicate, simultaneous-group and unknown-item fixture.

## Decision and costs

Report macro NDCG@10 (primary for All Beauty) and macro Recall@20 (primary
for Rocket), both higher is better. For each method count repeat and new
hits on distinct targets, including the same transaction-only slice on
Rocket. A **new** product is one the user has never interacted with at any
earlier timestamp. Count gains and losses against each control. Call this
a discovery improvement on a dataset only if the candidate beats **both**
controls on the primary metric and on new-product hits. Report mixed
outcomes as such. No pooled winner or default change.

One fresh release worker per method and dataset, single thread, no warm-up
or dropped requests. Report construction time, retained index bytes, peak
RSS and nearest-rank p50/p95/p99 plus total generation time. Include all
requests and show known seeds separately. Time list generation given the
history, excluding input transfer, history maintenance, output serialization
and scoring. Keep zero-duration samples. The original cosine worker builds
five times; use its median. The new workers build once. Different work and
one run per method make these descriptive costs, not a paired speed test.
Report Python preparation and verification separately. Use at most 128 MiB
of numeric workspace for `NextItems::fit`, a 4,608 MiB sampled group limit,
a 1,024 MiB disk reserve and normal memory pressure. Keep individual lists,
histories, IDs and raw clocks private.
