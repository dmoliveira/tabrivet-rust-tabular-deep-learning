# How much time goes into reading the benchmark evidence?

16 December 2026 (Sydney), before changing the readers. `serde_json`
[does not buffer file reads](https://docs.rs/serde_json/latest/serde_json/fn.from_reader.html).
Some comparison commands give it a `File` directly. Test a shared buffered
reader on complete JSON documents. Keep the same typed deserializers,
input validation, numeric precision and output files. Do not load a
second copy of each entire file or skip evidence checks.

## Match two release builds

Use `cargo build --release --locked -p xtask --bin xtask` with Rust 1.100.1
for both executables. Reference `881c761`, Apple M5 Pro, macOS 26.4.1;
reference executable SHA-256
`e9d30ec3064ab163710a4d819a9dbd3c44b3104cf37680c7e47f32aca6134461`.
Run both on the same checkout with the `881c761` examples, results,
design files and figures. No model training or writes to these inputs.

1. **Primary: `charts`** checks all 214 benchmark figures, including
   the larger compressed prediction and timing archives. This also
   exercises the verification stage of `cargo xtask check`.
2. **`history-speed --archive`** reads four JSON documents totaling
   972,938 bytes and checks the inputs and two 20-job comparisons.
3. **`hash-buckets --archive`** checks the manifest, rebuilds the matrices
   and scores the prediction and serving archives. Most work here is
   outside the JSON file reader.

Start one fresh process per command, with no other measured jobs running.
Run the workloads in this order. For each workload, discard a warm-up
per executable, then measure six pairs. Alternate which version runs
first, starting with the reference. Include startup, reads, checks and
output through exit. Exclude compilation, the outside supervisor, hashing
stdout and writing the comparison. Preserve nanoseconds and peak resident
bytes through exit. Leave missing counters blank. Do not drop outliers.

Require success and identical stdout for every run including warm-ups.
Both `charts` commands must validate the same checked-in outputs. Check
failure on malformed, truncated and trailing JSON separately. Report median
wall time ↓, exit peak RSS ↓, median within-pair differences and the number
of faster pairs per workload. Adopt if median paired time improves on
`charts` and `history-speed` and neither median peak increases by more
than 1 MiB. Investigate any median paired slowdown above 5%. These are
local replay measurements; they say nothing about model throughput.
