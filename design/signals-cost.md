The epoch or round identifies the saved checkpoint. **Wall time**
includes the later attempts before stopping. TabRivet starts from CSV
and times training. XGBoost starts from prepared matrices and includes
prediction export. These times cover different work.

**Peak RAM** is the worker’s peak resident memory through saving the
model, before prediction export. **Model KiB** measures the file on
disk. Each row is one run. [Settings, timing boundaries and raw records](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/tree/main/benchmarks#appliance-forecasts-and-smartphone-activities).
