# How fast can you suggest three sections?

You have the last five clicks from [one reader](class-session.md#follow-one-reader).
Three networks score the next section. You need three links now.
Should you ask Rust for a fresh list or borrow one?

<img class="tr-cover" src="assets/trays.webp" width="1200" height="400" alt="A nuthatch stands beside a tray with three news sections, a stack of empty trays and a stopwatch.">

**Borrow the list for this reader.** In six paired rounds, a warm
call took **3.4213 µs with Owned** and **2.6588 µs with Session**
at the median. The paired reduction was **22.18%**. The same choice
met our [speed rule](#check-all-80-decisions) for 20 of 32 single-row
requests and only seven of 48 larger batches.

**Owned** gives you a vector you can keep. **Session** lends you a
slice until you score the next reader. Both callers here use the
suggestions immediately. Copying borrowed lists would add work
that neither clock measures. To keep the lists, choose Owned or
[share matching results](row-groups.md) across readers.

## Time the same list

1. Start with **MSNBC · Mean → Direct · 1**. Switch from **Warm call**
   to **p99**. How long did a slow call take? Pick a round to see the
   two processes that ran back to back.
2. Choose **Session setup**. You pay this cost once per caller. Switch
   to **First call** for the time to score the first reader after setup.
3. Try **Dense · 512**. Divide **Rows/s** by **Calls/s** for the same
   API and round. How many readers did a call actually cover?

<div class="tr-response" data-class-speed role="group" aria-label="Compare owned and borrowed class lists by model, input, batch size, measure and paired round" hidden>
<template><!--
{{#include ../design/class-speed.json}}
--></template>
</div>

<details>
<summary>Check the last call</summary>

One pass over **37,053** validation readers takes 72 calls of 512
and one call of **189**. That’s **37,053 ÷ 73 ≈ 507.58** readers
per call. In eight passes the worker scores 296,424 rows in 584 calls.
Multiplying calls/s by 512 would count 323 extra readers per pass.

</details>

**Direct** takes one raw row. **Rows** takes a slice and includes
encoding too. **Dense** and **CSR** take [already encoded matrices](predict.md#export-and-reuse-network-inputs).
The batch size is a maximum. One **call** scores the whole batch,
including any short last batch. Timing starts once the inputs are ready.

**Solo** uses seed 42. **Mean** averages probabilities from three
independent networks. **Scaled** uses a [calibrated shared network](shared-temperature.md).
It serves a smaller selection file, with separate rows set aside for
calibration. Compare the two APIs within a choice. Spambase returns one
guess, Digits and MSNBC return three.

<div class="tr-figures">
<img src="assets/benchmark-class-speed-warm.svg" alt="Warm microseconds per call, lower is better. Session was faster on all four single-reader inputs, from 2.4091 µs with prepared CSR to 2.7326 µs with Dense.">
<img src="assets/benchmark-class-speed-tail.svg" alt="Single-reader p99 in microseconds, lower is better. Owned to Session: Direct 3.827 to 2.945, Rows 3.797 to 2.951, Dense 3.637 to 3.036, CSR 3.3715 to 2.675.">
</div>

## Read the two clocks

- **Warm call ↓** divides the time around a loop by the number of
  calls. Each call includes scoring, ranking, reading all the lists and
  releasing owned answers. **Rows/s ↑** uses the actual row count;
  **Calls/s ↑** counts batches. Neither includes loading or setup.
- **p50, p95 and p99 ↓** come from a separate run that times calls
  individually. Sort each process’s times. For **Direct · 1** on
  MSNBC, p99 is observation **36,683 of 37,053**. For **Dense · 512**,
  it’s **579 of 584**. [Five calls can still be slower](metrics.md#is-p99-the-slowest-call).
  The viewer takes the median of six such readings.
- **Load and prep ↓** includes opening the models and preparing inputs.
  **First call ↓** includes copying the first answer into reserved
  caller storage. **Wall time ↓** and **peak RAM ↓** cover the entire
  outer-clock process, including verification, through exit. Peak RAM
  measures resident memory. One MiB is 1,048,576 bytes.

For the first reader, setting up Session took **1.538 µs** and reserved
**876 heap bytes**. The first call then took **18.985 µs**. Both are
medians. For a service with resident models, reuse that session on the
next request. Each concurrent caller needs its own session.

| MSNBC · Mean · Direct 1 | Owned | Session | Paired change |
| --- | ---: | ---: | ---: |
| First call after prep and setup ↓ | 24.5255 µs | 18.9850 µs | −5.6355 µs |
| Warm call ↓ | 3.4213 µs | 2.6588 µs | −0.7588 µs |
| p99 ↓ | 3.8270 µs | 2.9450 µs | −0.8865 µs |
| Readers/s ↑ | 292,286 | 376,113 | +83,122 |
| Peak RAM ↓ | 17.363 MiB | 16.934 MiB | −450 KiB |

<div class="tr-figures">
<img src="assets/benchmark-class-speed-rounds.svg" alt="Warm time in microseconds, lower is better. Session won all six rounds, with times between 2.657 and 2.671 µs.">
<img src="assets/benchmark-class-speed-p99.svg" alt="p99 in microseconds, lower is better. Session lost round one at 4.338 versus 3.827 µs and won the next five rounds.">
</div>

In round one, **p99 rose** even though the warm call took less time.
Across all six rounds the paired p99 fell **23.16%**. The clocks
sample different calls; a faster loop can still have slow requests.

## Should you wait for a batch?

For **MSNBC · Mean → Dense**, Session served about **366,000 to 369,000
readers/s** at all three sizes. A caller with one reader ready has
little reason to wait for 511 more. The worker measures no queue time.

| Session · Dense | Warm µs/call ↓ | p99 µs/call ↓ | Calls/s ↑ | Readers/s ↑ | Peak MiB ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 2.7326 | 3.0360 | 365,956 | 365,956 | 27.090 |
| Up to 32 | 86.7589 | 96.1600 | 11,526 | 368,808 | 24.529 |
| Up to 512 | 1,381.0711 | 1,452.5995 | 724 | 367,523 | 24.553 |

<div class="tr-figures">
<img src="assets/benchmark-class-speed-rate.svg" alt="Dense readers per second, higher is better. With up to 512 readers, Owned served 359,180 and Session served 367,523 per second.">
<img src="assets/benchmark-class-speed-peak.svg" alt="Dense peak RAM, lower is better. Both APIs peaked near 27.1 MiB at one reader and near 24.5 to 24.7 MiB at the larger batch sizes.">
</div>

Already have [CSR inputs](sparse-inputs.md)? At **CSR · 512**,
Session served **417,764 readers/s** and peaked at **17.428 MiB**.
Owned also did well here: **405,049 readers/s** and **17.379 MiB**.
Session saved just **3.04%** in paired warm time. Both workers started
with all of the prepared batches in memory.

## Try a bounded batch in Rust

Follow [the newsstand example](class-session.md#reuse-one-list-in-rust)
to train three models. Then score validation in small batches and
count hits as the suggestions arrive. This example reads the next batch
only when it needs it. The timing workers prepare all inputs up front.

```sh
cargo run --locked --release --no-default-features --example class_batches -- runs/newsstand/trial-001 rows 32
cargo run --locked --release --no-default-features --example class_batches -- runs/newsstand/trial-001 dense 512
cargo run --locked --release --no-default-features --example class_batches -- runs/newsstand/trial-001 csr 512
```

On the [newsstand fits](class-session.md#reuse-one-list-in-rust), each
route found **32,322** next sections in the top three. That includes
**7,959 of 12,676** readers who switched. Try changing the batch size
from 512 to 32. The hit counts should stay the same.

| Maximum rows | Calls | Last call | Largest Dense input ↓ | Largest CSR input ↓ |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 37,053 | 1 | 412 B | 88 B |
| 32 | 1,158 | 29 | 13,184 B | 2,568 B |
| 512 | 73 | 189 | 210,944 B | 40,968 B |

For 512 readers, **CSR used 80.58% fewer input bytes**. Dense stores
103 numbers per reader. CSR stores up to nine pairs per reader, plus
513 row offsets. These are logical sizes on a 64-bit machine. Count
the 876-byte session buffers, CSV records, weights, spare capacity and
other process memory separately. **Rows** needs no fitted matrix.

In [the Rust source](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/class_batches.rs),
`encoder` is the first resident model. All three share the same
fitted feature order, scales and category IDs. `lines[i][4]` is the
last section visited. `lines[i][9]` is the next section, used only
to check the guesses. A **switch** means the two differ.

```rust,ignore
{{#include ../examples/class_batches.rs:visit}}
```

## Check all 80 decisions

We set the [speed rule](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/class-speed-protocol.md#decision)
before timing. The lists must agree down to the last probability bit.
Session must win at least **five of six** warm pairs and cut paired
warm time by **10%** or more. Paired p99 can rise by at most **5%**,
paired peak RAM by at most **1 MiB**. All twelve peak readings are required.

For a **paired change**, subtract Owned from Session in each round.
Take the median of those six differences. For percentages, divide by
the Owned median. Subtracting the two bars in the median view can give
a different answer.

| Dataset | One row · met / compared | Up to 32 | Up to 512 |
| --- | ---: | ---: | ---: |
| MSNBC | 8 / 8 | 2 / 6 | 1 / 6 |
| Spambase | 10 / 12 | 0 / 9 | 0 / 9 |
| Digits | 2 / 12 | 3 / 9 | 1 / 9 |
| **Total** | **20 / 32** | **5 / 24** | **2 / 24** |

**One p99 regression:** choose **Spambase · Solo → Dense · 512 → p99**.
Median p99 went from **524.1995 to 592.9535 µs**. In rounds 1, 3 and 5,
Session ran second and took **655–670 µs** at p99. In the other rounds
it took **509–531 µs**. All six pairs count. The paired change was
**+13.12%**. Warm calls took **2.18% less** time. For this workload,
prefer Owned when slow calls matter.

In ten comparisons Session increased paired warm time. The largest
increase was **1.93%** on **Spambase · Mean → CSR · 512**. All 80
comparisons had complete RAM readings; the largest paired rise was
**838 KiB**, below the limit. We used one inference thread on an
[Ubuntu 24.04 runner with an AMD EPYC 7763](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/actions/runs/50148444307).

<details>
<summary>Wins, paired changes and the speed rule for every request</summary>

**Warm target** means too few wins or too little time saved.
**Warm regression** and **p99** flag increases above 5%. **Peak RAM**
flags an increase above 1 MiB. Decisions use unrounded measurements.

{{#include ../design/class-speed-decisions.md}}

</details>

<details>
<summary>Time, throughput, setup and memory for all 80 requests</summary>

Read paired cells as **Owned → Session (paired change)**. Setup and
reusable heap capacity apply only to Session. **↓** favors smaller
values and **↑** larger ones. One millisecond (ms) is 1,000 microseconds (µs).

{{#include ../design/class-speed-costs.md}}

</details>

## Replay the measurements

From the [checkout](install.md), verify the archived measurements and
calculate the paired change for the primary comparison. This uses the
saved answers and clocks. It needs no training run.

```sh
cargo xtask class-speed --archive --json > class-speed.json
python3 - <<'PY'
import json
from statistics import median
with open("class-speed.json") as file:
    report = json.load(file)
primary = report["workloads"][report["decision"]["primary"]]
m = primary["metrics"]
w = m["warm_ns"]
change = median(session - owned for owned, session in w["pairs"])
print(f"Warm time: {change / 1000:+.4f} µs ({100 * change / w['previous']:+.2f}%)")
print("Session setup (ns):", m["session_setup_ns"]["samples"])
print("Speed rule met:", primary["qualified"])
PY
```

Expect **−0.7588 µs (−22.18%)** and `Speed rule met: True`. Replay
checks the full and ranked CSVs, reconstructs the three-member means
and verifies the model and input for each process. The two clocks each
covered **10,442,880 measured calls** and **90,735,984 rows**.

See [the build, models and local commands](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#class-shortlist-latency)
or [check the same requests for heap use](class-session.md#count-heap-requests).
