# Delayed labels · replay the Olist cutoffs in Rust

This is a correctness and resource check for `audit-labels` after the
[Olist study](olist-scores.md). No new fits, prediction requests or
model selection. Keep the first complete measurement and report errors.

1. Verify the [archive and receipt](README.md#replay-olist). In original,
   unsorted order, project all 99,441 orders to a private UTF-8 CSV with
   purchase, arrival and binary late status. Leave both outcome fields
   empty unless the order is delivered and has a delivery timestamp.
   Compare calendar dates, not seconds, to determine lateness.
2. Keep the original 80% and 90% purchase timestamps. A purchase at a
   cutoff belongs to the later window. Exclude fit and validation outcomes
   at or after their next boundary. Test has no upper boundary.
3. Compare all counts and positive rates against a separate Python
   calculation with parsed dates, and the visible and excluded label
   counts against [the published table](olist.json). Counts and file
   hashes must match exactly. Allow absolute rate error up to `1e-14`.
4. Use five sequential fresh processes of the inference-only Rust release
   with fixed-width text clocks. Keep every run and report median and
   range for CLI scan time, process wall time and process peak RSS.
   Exclude projection and reference calculations. No cross-machine or
   model-serving speed comparison.
