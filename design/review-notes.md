<!-- ANCHOR: queue -->
Round places down to whole rows. Random selection expects the number
of places times the positive share. Sort each model’s exported class-1
probability from high to low. For a tie across the last place, give each
tied row the same chance. Parentheses give the smallest and largest
possible counts when they differ.
<!-- ANCHOR_END: queue -->

<!-- ANCHOR: cost -->
The epoch or round identifies the saved model. **Wall time ↓** includes
later attempts before stopping. TabRivet trains from CSV. XGBoost starts
with prepared matrices and includes prediction export, so the clocks
cover different work. **Peak MiB ↓** measures process RAM through saving
the model; **model KiB ↓** measures the file on disk. Each row is one
run on an Apple M5 Pro. [Settings and raw records](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#messages-and-later-calls).
<!-- ANCHOR_END: cost -->
