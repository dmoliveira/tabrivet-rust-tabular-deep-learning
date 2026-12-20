# Do short integer features speed up native training?

Each epoch reads the original CSV. Many pixels, terrain flags and calendar
values are only one to three decimal digits. Test a narrow shortcut: for
**numeric features only**, turn one to three unsigned ASCII digits directly
into the corresponding float32. All integers in that range are exact. Keep
the existing path for every other field, including whitespace, missing
markers, signs, longer integers, decimals and exponents.

## Matched builds and inputs

Compare two single-threaded Rust 1.100.1 release builds of `82c5d54` on
macOS AArch64, differing only in `src/data/csv.rs`. Keep the CSV decoder,
UTF-8 checks, labels, weights, groups, missing indicators and error messages.
Before timing, test all 1,110 digit strings including leading zeros against
Rust float32 parsing. Check fallback bits (including negative zero), missing
values, invalid text, nonfinite values and malformed numeric fields.

Use the [original main splits](../../bench-atlas-protocol.md), scalar
recipes and seeds 42, 7 and 123. **Fashion-MNIST** (784 pixels) and
**Forest Cover** (54 features) are the two primary tasks. Include **Bike**
(seven mostly small calendar inputs), **HAR** (561 real-valued inputs)
and **Bank** (mixed numeric and categorical) as controls. Recheck all
CSV and label hashes, grouped and temporal boundaries and recipe bytes.
Preparation time is excluded. Keep the full fit, validation and test sets.

## Decision before measurement

* Four blocks. Within each block visit seeds in the order above, then the
  five tasks in the stated order per seed. Start with the original for
  Fashion seed 42, alternate first build by task and reverse every pair
  in the next block. Both builds run in fresh processes. Keep all 60
  pairs, with no warm-up or time exclusions. One heavy job at a time,
  normal allocator and [pass guardrails](README.md#replay).
* Require all 15 original validation curves (297 losses, sorted compact
  JSON keyed by `fashion-42` etc., SHA-256
  `55b42bb407805203f84ede54fdd9f27ed65fc118c985ed105f6e0f3f172237ab`),
  first minimum, processed row counts, checkpoint content hash and all
  test predictions. Check both raw CLI predictions and the original
  encoded test/probe files with each model. Keep 512 timed single calls
  and 128 batches of 64 for each fit. Encoded prediction bypasses the
  training reader; treat those latencies as descriptive only.
* Primary cost: fit process wall including inspection, training, validation,
  checkpoints and startup. Report CPU time and fit peak RSS separately.
  Adopt only if **each** primary task runs faster in at least 8 of 12 pairs
  with median paired wall saving ≥8% of its original median. Reject if
  any task's median paired fit peak grows by more than 2 MiB or a control's
  median paired wall grows by both >10% of the original median and >0.2 s.
  Show all task outcomes and ranges. A miss keeps the original parser.
