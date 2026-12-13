# Measure training throughput and memory

The first scale fixture trains one CPU epoch on generated numeric rows.
It exercises the full CSV reader, normalization, shuffle, autograd,
checkpoint and evaluation paths. It cannot establish performance on a
wide table, a categorical vocabulary, a remote object store or a cluster.

## One epoch on a single CPU thread

We ran the release build at revision `bd902c7` on an Apple M5 Pro with
64 GiB of memory, macOS 26.4.1, Rust 1.100.1 and standalone LibTorch 2.15.0.
Each input size had one continuous run with this build. All four used
eight numeric features, width 32, one residual block, AdamW, batches of
2,048 rows and eight batches per shuffle block. The training seed was 42.

| Rows | Updates | Wall time | Peak RSS | Rows/s | RMSE |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 million | 489 | 0.66 s | 105.33 MiB | 1,515,152 | 6.86341 |
| 10 million | 4,883 | 5.46 s | 107.56 MiB | 1,831,502 | 1.14548 |
| 100 million | 48,829 | 54.31 s | 108.52 MiB | 1,841,282 | 0.64976 |
| 1 billion | 488,282 | 733.30 s | 104.72 MiB | 1,363,698 | 0.57162 |

Wall time includes process startup, a full input and statistics scan,
training, periodic saves, validation and export. It excludes fixture
generation and compilation. Rows/s divides the training row count by
wall time. Peak RSS is the maximum resident set size reported by macOS
`/usr/bin/time -l` for that process. Other builds and tests shared the
machine. We did not control the file cache or thermal state.

**What this shows.** The CLI trained on a 31,233,089,531-byte CSV with
memory use comparable to the million-row run at fixed width. Each larger
experiment also took more optimizer steps. The validation errors describe a
simple synthetic function with integer inputs. Use the [real dataset
comparison](evaluation.md) to understand how a model performs on rental data.

## Recovery checks

We repeated the billion-row run with the same release binary at `bd902c7`.
After 244,141 updates the trainer saved a checkpoint and exited. The cursor
described a shuffle block starting at byte 15,616,219,647, with 10,240
shuffled rows already consumed in that block. The new process verified the
inputs and processed the remaining 499,999,232 rows.

| Invocation | Rows processed | Wall time | Peak RSS |
| --- | ---: | ---: | ---: |
| Train to pause | 500,000,768 | 466.38 s | 103.34 MiB |
| Resume to completion | 499,999,232 | 262.87 s | 105.11 MiB |

The two processes took 729.25 seconds combined. The uninterrupted process
took 733.30 seconds. Timing variation and shared resources prevent a
conclusion about the cost of restarting from this difference. The completed
runs agreed exactly on parsed headers, tensor bytes, optimizer moments,
best weights and validation scores. We also confirmed this equality after
pausing the million-row trial at update 247.

### Earlier builds

An earlier billion-row trial at `b7bc172` paused at update 50,003 after
102,406,144 rows. The new process verified both input fingerprints and
finished the remaining 897,593,856 rows. We compared its final model and
checkpoint to a continuous run at `9ffca62`, which combined input hashing
with the statistics scan. Both bundles matched in parsed metadata and
tensor bytes, including AdamW moments and the validation-selected weights.
The smaller workloads also produced identical final states across these
revisions.

The source file `benchmarks/results/scale-2026-12-13.csv` records all
14 trials. It includes the two data hashes, per-process timings, peak
memory, validation scores and verified digests of both bundles.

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
