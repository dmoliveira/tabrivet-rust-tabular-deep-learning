# How much memory does the Fashion-MNIST split need?

[Pass 002](002.md#run-log) sampled **4,337.8 MiB** for the whole job,
270.2 MiB below the stop threshold. The highest XGBoost fit reported
2,074.7 MiB; native fits stayed at or below 35 MiB. A group sample does
not say which phase or process used the rest. Test the Python split in
isolation. A 70,000 × 785 int64 table alone takes 419.2 MiB before
partition copies, overlap checks or CSV export.

## Decision before changing the reader

* Compare `splits.py` from `82c5d54` with a reader that checks integer
  values in blocks of at most 4,096 rows before storing pixels and labels
  as unsigned bytes. Apply only to the pinned Fashion-MNIST edition.
  Exercise 0, 255, invalid values and the block boundary before timing.
* Use the [verified exports](../README.md#get-one-edition), official
  60,000 / 10,000 split and seed 42 for the stratified validation split
  and fit permutation. Recheck the four original source digests, prepared
  CSVs and ordinals on every trial. Require the [original](../results.json)
  51,000 / 9,000 / 10,000 rows, class counts, ordered ID digests, exact
  CSV and float32 label bytes, feature order, zero missing cells and zero
  feature overlaps. Excluding preparation time, the original split record
  hashes to `30483dcde9f88a6e87fedb0a76db6ef25c2def2369df0a93f2937414c9cfc9c2`
  as compact, sorted-key JSON.
* Run four fresh process pairs, starting with the original, reversing
  order in each successive pair. One compute thread, standard allocator,
  same pandas, NumPy and scikit-learn as pass 002. No warm-ups or discarded
  times. Retain the [pass guards](README.md#replay) and serialize trials.
* Primary cost: Python process high-water RSS through `prepare`, including
  imports. Also record current RSS just after return and preparation wall,
  including source checks and writing the three partitions. Exclude startup
  from the preparation clock. Report sampled group peaks separately.
* Adopt if all four pairs reduce peak RSS, the median paired saving is at
  least 40% of the original median peak, and median paired preparation
  time growth is at most 20% of the original median. Any correctness
  failure rules out adoption. These are split costs. Check downstream
  training, prediction hashes and group memory in the next full pass.
