# Measure training throughput and memory

The first scale fixture trains one CPU epoch on generated numeric rows.
It exercises the full CSV reader, normalization, shuffle, autograd,
checkpoint and evaluation paths. It cannot establish performance on a
wide table, a categorical vocabulary, a remote object store or a cluster.

## Reproduce a million-row run

```sh
make replay
```

This generates about 31 MB of training data, trains twice and compares the
verified checkpoint and model digests. The second run pauses mid-epoch after
247 updates. The command keeps data, reports and models in a fresh
`runs/replay.*/` directory. On macOS or Linux with the appropriate
`/usr/bin/time`, the `.time` files include process time and memory.
Set `ROWS` to 10000000, 100000000 or 1000000000 to use the larger fixtures.

For a single run or another row count, use the generator directly.

```sh
make release
cargo run --release --locked --example scale -- data/scale-1m --rows 1000000
target/release/tabrivet train data/scale-1m/config.toml --run runs/scale-1m
```

Use new paths when changing row counts. Each generated row has eight integer
features, one sometimes missing, and one regression target. Validation always
uses 8,192 independently generated rows. The generator writes about 31 bytes
per row. One billion rows require roughly 31.3 GB of temporary CSV storage.
Check free space before generating large datasets.

## What uses memory?

- The decoder limits a decoded record to 1 MiB. Normalization statistics grow
  with column count. Predictions and evaluation consume bounded batches.
- Each numeric feature has two float32 channels. For F features, B rows per
  batch and S batches per shuffle block, the raw shuffle payload including
  targets and 64-bit indices is about `B × S × (8F + 12)` bytes. Add vector
  capacity, one assembled minibatch, model tensors and native workspaces.
- A float32 AdamW step needs weights, gradients and two moment arrays. Those
  four arrays alone cost 16 bytes per parameter. Best-weight snapshots,
  transient operations and serialization require additional headroom.
- The configuration caps the estimated shuffle payload and a separate
  activation estimate at 64 MiB each. They are budget checks. Actual process
  memory includes LibTorch, the allocator and operating system behavior.

Start on CPU with one thread, a small batch and a short shuffle block.
Compare time to a fixed score, memory and recovery cost before scaling up.
The per-process report excludes input checks, so use an external process
timer as well. On macOS use `/usr/bin/time -l`. On Linux use GNU
`/usr/bin/time -v` and convert the reported KiB to bytes.

## Fitting a file larger than the memory budget

We tested a Linux x86-64 CPU debug build under emulation on Apple Silicon.
A Docker container had one CPU, **256 MiB of memory and zero swap**. The
10-million-row training CSV was 312,328,213 bytes. Fixture generation and
compilation took place outside the container limit.

Training paused at 2,403 updates and resumed after 4,921,344 rows. It
processed the remaining 5,078,656 rows to reach 4,883 total updates.
An uninterrupted run in the same container produced matching verified
digests for both checkpoints and inference bundles. Validation RMSE was
1.14551. Peak cgroup memory reached the configured limit. The kernel
recorded no out-of-memory events. Cgroup accounting includes file cache
and other container memory, unlike process RSS.

To reproduce, see `benchmarks/limited.sh` and `benchmarks/README.md`.
The recorded measurements are in `benchmarks/results/limited-2026-12-13.json`.
The result applies to this small numeric model and its fixed-width schema.
