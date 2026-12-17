# What if a list stops at the last positive cosine?

17 December 2026. Plan at `46a5e0b` before implementing the option.
The [inverted index study](inverted-cosine-protocol.md) already counted
zero scores. Evaluate an **opt-in serving rule**, not a new predictor.
No purchase labels, timing, peak RAM or quality comparison.

## Fixed lists and expected work

Use the two complete [UCI Online Retail](https://doi.org/10.24432/C5BW33)
extracts (D. Chen, CC BY 4.0), [four file hashes](selected-history-anchors.json)
and [fixed vectors, eligibility and answers](native/csr_cosine/design.rs).
Use the same pre-April product names, day 304 normalized CSR queries in
ascending shopper ID order, all distinct earlier purchase days and the
same active unseen products as in the inverted study. K = 50.

* **Full** is the original search, including zeros and negatives. Require
  the original ordered ID and f64 score-bit fingerprints.
* **Positive** rejects nonpositive dots before normalization and heap
  selection. Require the exact ordered prefix of Full with `score > 0`,
  down to the last score bit. No epsilon or absolute value. Hash with
  [the same encoding](native/retail_rank.rs), including empty results.
  Independently filter the archived `live_shoppers` output. Require both
  layouts to reproduce both CSVs byte for byte, preserving a row with
  `no_positive` if a nonempty list loses every product. Report the whole
  CSV size, including header, UTF-8 descriptions, delimiters and newlines.

These nonnegative inputs have one strictly positive dot per eligible
encoded overlap. Thus we know the expected normalizations and result
counts in advance. Still visit the same product rows or posting lists.

| Products · precision | Normalizations Full → Positive | Results Full → Positive |
| --- | ---: | ---: |
| 128 · Float32 | 385,429 → 161,244 | 167,415 → 133,440 |
| 128 · Int8 | 385,429 → 161,244 | 167,415 → 133,440 |
| 2,877 · Float32 | 5,447,715 → 3,140,031 | 180,100 → 179,262 |
| 2,877 · Int8 | 5,447,715 → 3,140,011 | 180,100 → 179,262 |

## Acceptance

Run a locked 64-bit inference release, `RAYON_NUM_THREADS=1`, one
process per combination: 128 then 2,877 products, Float32 then Int8,
Rows then Postings. Verify the two rankings before and after probing.
Use the [allocator controls](native/allocations.rs), then count one Full
and one Positive pass over all requests, including building eligible IDs.
Keep the first valid records. Require zero heap events and identical
caller capacity, including eligible IDs, in both modes. Check the number
of positive pairs separately with K set to the catalog size. Report
shortened lists and empty lists. No change to default behavior or budgets.

Test signed and cancelling inputs separately, including either sign of
zero, tiny nonzero scores, rounding to zero in Int8, negative matches,
ties, empty eligibility, bad inputs, output limits, switching modes,
explanations and batch cancellation. The rule concerns the **final**
dot product: sharing a feature alone need not make it positive.
