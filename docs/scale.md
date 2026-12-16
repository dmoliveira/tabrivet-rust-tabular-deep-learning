# Measure training throughput and memory

At one million generated rows, four CPU threads cut wall time from
**2.63 s to 1.51 s** and increased peak memory by **2.26 MiB**.
Start with one thread and measure the tradeoff on your own data.

## Native Rust replay

<div class="tr-figures">
<img src="assets/benchmark-training.svg" alt="Million training rows per second, higher is better. One million rows: 0.38 with one thread and 0.66 with four. With four threads: 1.03 at 10M and 1.15 at 100M.">
<img src="assets/benchmark-memory.svg" alt="Peak RSS in MiB, lower is better. One million rows: 17.19 with one thread and 19.45 with four. With four threads: 20.03 at 10M and 20.34 at 100M.">
</div>

**Training rate ↑** divides training rows by elapsed time for the entire
process. **Peak RSS ↓** is the most physical memory that process occupied.
Only the 1M-row case compares thread counts on the same data. These are
single observations on an Apple M5 Pro, not averages across trials.

| Training rows | Threads | Wall time ↓ | Peak RSS ↓ | Validation RMSE ↓ |
| ---: | ---: | ---: | ---: | ---: |
| 1,000,000 | 1 | 2.63 s | 17.19 MiB | 2.73040 |
| 1,000,000 | 4 | 1.51 s | 19.45 MiB | 2.73039 |
| 10,000,000 | 4 | 9.68 s | 20.03 MiB | 1.82649 |
| 100,000,000 | 4 | 86.93 s | 20.34 MiB | 1.14668 |

**RMSE ↓** measures error on a synthetic target. Larger files also give
the model more optimizer updates. Use [held-out data](evaluation.md)
to judge prediction quality on real tasks.

### Run the same workload

```sh
cargo xtask replay --width 128 --threads 1
cargo xtask replay --width 128 --threads 4
cargo xtask replay --width 128 --threads 4 --rows 10000000
cargo xtask replay --width 128 --threads 4 --rows 100000000
```

Each command trains once continuously and once with a pause. Both the
best model and the checkpoint matched their uninterrupted digests in each
of these four trials. Different thread counts can round gradients differently.

One continuous process per setting on an Apple M5 Pro, macOS 26.4.1,
Rust 1.100.1, release build. The first three runs used `/usr/bin/time -l`.
For 100 million rows the Rust supervisor timed the child process and read
peak RSS from `getrusage`. Both methods include startup, the full statistics
scan, training, checkpoints, validation and model export. Each run
used eight generated numeric columns, 8,192 validation rows, one residual
block, seed 42, width 128, batch size 2,048 and eight batches per block.
Compilation and fixture generation are excluded. See the [recorded
digests](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/results/native-replay.csv).
These observations cover a local numeric workload. They do not predict
throughput on other machines, wide categorical tables or accelerators.

The 100-million-row replay stopped at update 24,413, after 49,997,824
rows. The next process verified the data and trained on the remaining
50,002,176 rows. Both paths finished at update 48,829. The pause and
resume processes took 59.34 s and 41.09 s respectively. Budget at least
3.2 GB of free space for the generated training CSV.

To measure CSV reading and statistics separately, run `cargo xtask scan`
on the generated `table/config.toml` with `--correlate a,b,h,y`.
[Compare throughput and RAM with and without correlations](analysis.md#speed-and-peak-ram).

Native training splits batches into contiguous shards with at least 64
rows per worker when parallel. Large ranking queries share one loss
across workers so candidates on different shards still compete.
The serial reader and checkpoint writer share the run's budget.
For scoring, pass `--threads 4 --batch-size 1024` and compare against
one thread. On a busy server, budget threads across concurrent jobs.

## Earlier LibTorch results

We ran the release build at revision `bd902c7` on an Apple M5 Pro with
64 GiB of memory, macOS 26.4.1, Rust 1.100.1 and standalone LibTorch 2.15.0.
Each input size had one continuous run with this build. All four used
eight numeric features, width 32, one residual block, AdamW, batches of
2,048 rows and eight batches per shuffle block. The training seed was 42.

| Rows | Updates | Wall time ↓ | Peak RSS ↓ | Rows/s ↑ | RMSE ↓ |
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

| Invocation | Rows processed | Wall time ↓ | Peak RSS ↓ |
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
cargo xtask replay
```

This generates about 31 MB of training data, trains twice and compares the
verified checkpoint and model digests. The second run pauses mid-epoch after
247 updates. The command keeps data, reports and models in a fresh
`runs/replay.*/` directory. Each phase prints peak RAM in MiB. The
`.time.json` files record wall time and `peak_rss_bytes`. Linux and
macOS measure the child at exit; Windows uses its peak working set
through the training report. See [how to track RAM in your own run](training.md#reading-logs).
Use `cargo xtask replay
--rows N` with 2,049 through one billion rows. The generated dataset and
three training processes use the same selected width and thread count.

For a single run or another row count, use the generator directly.

```sh
cargo build --locked --release
cargo run --release --locked --example scale -- data/scale-1m --rows 1000000
target/release/tabrivet train data/scale-1m/config.toml --run runs/scale-1m
```

Use new paths when changing row counts. Each generated row has eight integer
features, one sometimes missing, and one regression target. Validation always
uses 8,192 independently generated rows. The generator writes about 31 bytes
per row. One billion rows require roughly 31.3 GB of temporary CSV storage.
Check free space before generating large datasets.

## Size a shuffle block

[Preview an update](packing.md#watch-one-block) or compare the
[measured RAM and time](packing.md#process-time-and-peak-ram) for five workloads.

```sh
cargo tabrivet check examples/msnbc/next.yaml
```

Find **`buffers`** in the output. With 512 rows per batch and 16 batches
per block, the reader can mix **8,192** visitors at a time. Only the
next **512** need the 103 input channels the network expects.

| Field | MSNBC | What it counts |
| --- | ---: | --- |
| `shuffle_rows` | 8,192 | Maximum records to shuffle together |
| `shuffle_bytes` | 278,528 | Packed inputs, targets and order |
| `max_shuffle_batches` | 1,024 | Largest allowed block in batches at this batch size |
| `batch_bytes` | 212,992 | One expanded minibatch, including targets |

These are **logical limits**, even when the file has fewer rows.
`peak_rss_bytes` in `check` measures the scan. Use the same field in
`train` for the training process, including the network and workspaces.
`train` and `resume` also report `buffers`. To compare several sizes
on the same split, try the [shuffle grid](tuning.md#how-much-data-should-i-shuffle).

### Where the savings come from

For each visitor, store four numbers (16 bytes), five category positions
(10 bytes), the label (4 bytes) and the shuffled row ID (4 bytes).
That’s **34 bytes**. Storing all 103 channels, the label and a 64-bit
row ID would cost **424 bytes**. A new category in the fitted vocabulary
can widen the network input without increasing the packed row.

Each numeric field keeps its original float32 value, including a marker
for missing data. When a row is selected, the reader standardizes it or
expands it into ramps and adds missing flags. Each category sets one channel to 1. Missing and
rare values have their own channels. A previously unseen value during
[fine-tuning](training.md) leaves its channels at zero.

<details>
<summary>Calculate the limits for your recipe</summary>

Let `B` be `batch_size`, `S` be `shuffle_batches`, `N` and `C` count
numeric and categorical source columns, and `F` count encoded channels.

- Ordinary training: `B × S × (4N + 2C + 8)` bytes.
- Ranking: `S × (B × (4N + 2C + 4) + 8)` bytes. Shuffle whole
  queries by their start and end positions. A query can be shorter than `B`.
- The separate dense minibatch takes at most `B × (F + 1) × 4` bytes.
  Each numeric column contributes one value or its fitted ramp width,
  plus one missing flag. Each category contributes its frequent levels
  plus two reserved channels.
- A [weight column](row-weights.md) adds `4 × B × S` bytes to the
  ordinary shuffle and `4 × B` bytes to the minibatch. For MSNBC that
  gives **311,296** and **215,040 bytes** respectively. The weights
  never become network inputs.

In Rust, change `config.training.shuffle_batches` and call
`scan.profile.training_buffers(&config.training)?` to try another
budget without rereading the files. `scan` is the result of
`tabrivet::data::inspect(&config)?`.

</details>

## What uses memory?

- The [CSV reader](architecture.md#read-a-csv-row) reuses a 128 KiB input
  buffer, 1 MiB for a decoded record and space for 4,096 field ends.
  Normalization statistics grow with column count. Predictions and
  evaluation consume bounded batches.
- For [numeric ramps](config.md#give-a-number-several-slopes), each selected
  column holds up to 32,768 observed float32 keys (128 KiB). Beyond that,
  an anonymous temporary file holds four bytes per observed value in
  that column, including the first 32,768. Four passes over each file
  recover the exact ranks. `check` reports file payload as
  `piecewise_spill_bytes`, separately from peak resident RAM. See
  [the 1,064,400-value check](piecewise.md#when-the-values-spill-to-disk).
- A float32 AdamW step needs weights, gradients and two moment arrays. Those
  four arrays alone cost 16 bytes per parameter. Best-weight snapshots,
  transient operations and serialization require additional headroom.
- [Shared members](ensemble.md#what-is-shared) reuse the saved activations
  for one member at a time. Each training worker also needs room for its
  scaled inputs and their derivatives. Scoring CSR rows applies factors
  directly to stored values.
- The configuration caps the packed shuffle, dense minibatch and
  activation estimate at 64 MiB each. The native trainer also caps replicated
  gradients at 64 MiB. These estimates exclude derivative buffers, thread
  stacks, allocator headroom and any optional LibTorch runtime.
- [Sparse CPU prediction](predict.md#score-sparse-inputs-on-cpu) allows
  up to 64 MiB of CSR pairs and row offsets, independently of the dense
  size. Hidden and output vectors still count toward the activation limit.

Start on CPU with one thread, a small batch and a short shuffle block.
Compare time to a fixed score, memory and recovery cost before scaling up.
The training interval excludes input checks. The Rust replay command
records end-to-end process times separately in each `.time.json` file.

## Fit a target scale

How much memory does it take to find the middle of a column? With
[robust scaling](scaling.md), `cargo tabrivet check` finds three exact
quartiles before training. It keeps up to **1,048,576 labels** in a
4 MiB buffer. Add **one more row** and it writes all 1,048,577 keys to
a temporary file, then reads it once. Budget **4 bytes per training
row** on disk. The file closes before validation. Look for
`target_quartiles.spill_bytes` in the output.

<div class="tr-figures">
<img src="assets/benchmark-quartiles-ram.svg" alt="Repeat session, median peak RAM ↓. At the in-memory limit, standard used 7.81 MiB, old robust 15.06 and robust 11.86. After the first spill robust used 13.99 MiB, and at 8,388,609 rows it used 14.03.">
<img src="assets/benchmark-quartiles-time.svg" alt="Repeat session, median wall time ↓ at 8,388,609 rows. Standard took 1,314 ms, old robust 1,391 and robust 1,251. The first session had a different order.">
</div>

The new implementation reserves the buffer once and builds a histogram
only when it spills. At the in-memory limit, median peak RAM fell by
**3.2 MiB** in both sessions. At 8,388,609 rows, it fell by **1.95 MiB**
in the first session and **2.23 MiB** in the repeat. Both implementations
returned identical quartiles and fitted profiles.

**Time varied.** On the largest file, median wall time rose from 1.51 to
1.57 s in the first session and fell from 1.39 to 1.25 s in the repeat.
The new code was faster in only three of six matched rounds in the repeat.
The consistent gain here was lower peak RAM.

<details>
<summary>Both sessions · scan time, wall time, RAM and disk space</summary>

{{#include ../design/quartiles.md}}

Each number is a median over six fresh processes after one warm-up.
**Scan** measures the input checks, including validation. **Wall** also
includes startup and reporting. **Peak** is resident memory through
process exit, separate from disk usage. **Old robust** is revision
`cc6da14`. **Standard** fits the mean and standard deviation.

</details>

```sh
cargo xtask quartiles --archive
```

Drop `--archive` to generate three two-column CSVs and compare both
scales locally. The [benchmark protocol](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#quartiles-at-the-spill-boundary)
explains how to add the old implementation as a control.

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

For a native Linux check, use `cargo xtask replay --rows 10000000
--cgroup DIR` with a delegated cgroup v2 directory. Each training process
gets a fresh one-CPU scope, 256 MiB of memory and no swap. The Rust
supervisor checks the limits and saves the peak and memory events.
The recorded measurements are in `benchmarks/results/limited-2026-12-13.json`.
The result applies to this small numeric model and its fixed-width schema.
