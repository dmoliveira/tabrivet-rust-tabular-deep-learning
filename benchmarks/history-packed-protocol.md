# Follow-up: reduce the cost of indexing later purchases

16 December 2026 (Sydney). [The first comparison](results/native-history-speed.json)
used the control at `6f9bae7` and chronological shopper rows at `bd2b24e`.
The primary preparation and RAM criteria passed. Preparation and wall time
fell in all 120 pairs. Three of 20 jobs crossed the 1 MiB investigation
threshold, all at the earliest cutoff on the 2,877-product catalog:

| Job | History | Paired peak change ↓ |
| --- | --- | ---: |
| Ordered | Count | +1.03125 MiB |
| Early | Decay | +1.2421875 MiB |
| Ordered | Decay | +1.09375 MiB |

The earlier prefix copy held 91,195 × 16 = 1,459,120 bytes. The new
index holds 302,614 × 8 = 2,420,912 bytes of day and product pairs even
for that short prefix. The 961,792-byte difference is a possible
contributor, not an attribution of process RSS. The input buffer, row
offsets, snapshot, weights, labels and allocator also affect peak RAM.

## One change, new pairs

Try a four-byte day and item representation where all values fit. Keep
the full range of `u32` days and `u64` shopper IDs. No rounding or
coarser dates. Test the last fitting day and item, the first day that
does not fit, extreme dates, exact duplicates and interleaved shoppers.

Use the [original protocol](history-speed-protocol.md), same control
binary, worker source, inputs, 20 jobs, order, timings and acceptance
criteria. Keep all 280 **new** process records separate. Report both
comparisons against their own six control runs. Never pair measurements
across the two experiments. In addition to the original primary criteria,
require no flagged job before recommending the smaller records. Disclose
any positive paired peak change on the three previously flagged jobs.

Reference SHA-256:

- First study: `edfc788724752f0ca93025a9df8f984d46476839a6b2cc5059251bbeb2631912`
- Control binary: `062910fe5fd0e7500154a9492a37929a287060755b1e1156e39f766378ba259f`
- First candidate: `50afb7eb62f88c27f2d6d88c7e2bb839505f10f50d0bad39e8cf91df9f87f503`
- All 20 output identities, including input order and shopper gaps:
  `2e25a1cdabc20d2d25190e178f5dccf57205b14ed7536fe83408f76d81f43624`.
  Independently rebuilt in Rust from the CSVs with a sorted map of
  shopper IDs to products to distinct days. Only the text digest came
  from the earlier hybrid lock.
