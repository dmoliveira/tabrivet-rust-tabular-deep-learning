# How long does a prediction take?

An inbox has **425 messages**. How long will one caller wait? How
quickly can the service clear the inbox? Those questions need different
measurements, even with the same classifier.

<img class="tr-cover" src="assets/clocks.webp" width="1200" height="400" alt="A nuthatch checks a letter between two stopwatches. One clock stands beside a bundle of mail and the other beside a single envelope.">

We compared two builds of the native Rust [shared model](shared-ensemble.md).
**Before** gave each member its own temporary buffers. **Reuse** gives
one call [a single working row](shared-scratch.md) to use across members.
Both return the same predictions, down to the last bit.

**One encoded message:** Reuse took less time in all six rounds, but
the paired reduction was **8.53%**, short of our **10%** target.
**Nine of 55** requests met the [full speed rule](#check-all-55-decisions).
All nine scored one row at a time. A drop in heap requests alone is a
poor guide to how much time a batch will take.

## Compare one call with a batch

Choose **Spambase → Scaled · full**. Each result has two probabilities
after [temperature calibration](shared-temperature.md). **Dense** means
the inputs are ready to score.

1. Start with **Dense · 1**. Switch between **Rows/s** and **Calls/s**.
   The two numbers match because each call scores one message.
2. Change to **Dense · 32**. Divide **Rows/s** by **Calls/s**.
   Why is the answer about **30.36**?
3. Choose **p99**. Now you’re timing one whole call. Switch **Round**
   from **Median** to **1**, then **2**, to see the builds swap places
   in the running order.

<div class="tr-response" data-shared-speed role="group" aria-label="Compare prediction time, throughput and peak RAM by dataset, output, input, batch size and paired round" hidden>
<template><!--
{{#include ../design/shared-speed.json}}
--></template>
</div>

<details>
<summary>Check the last batch</summary>

Every pass includes all 425 messages. There are 13 calls of 32 and
one of **nine**. That’s **425 ÷ 14 ≈ 30.36** messages per call. Each
worker makes 128 passes: **54,400 rows in 1,792 calls**. Multiplying
the call rate by 32 would count 23 nonexistent messages per pass.

</details>

| Reuse · Spambase | Warm µs/call ↓ | p99 µs/call ↓ | Calls/s ↑ | Rows/s ↑ | Peak MiB ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense · 1 | 3.1014 | 3.3440 | 322,435 | 322,435 | 17.223 |
| Dense · 32 | 90.8096 | 110.9655 | 11,012 | 334,300 | 17.199 |

For a single message, use **one row**. If a whole file is ready,
the larger batch processed more messages per second in these runs.
The caller waits for **all** the messages in the batch. The clock
starts after they have arrived.

<div class="tr-figures">
<img src="assets/benchmark-shared-speed-rate.svg" alt="Rows per second, higher is better. Dense 1 went from 294,613 to 322,435; Dense 32 from 344,268 to 334,300.">
<img src="assets/benchmark-shared-speed-peak.svg" alt="Peak RAM, lower is better. Dense 1 went from 17.260 to 17.223 MiB; Dense 32 from 17.320 to 17.199 MiB.">
</div>

## Read the two clocks

- **Warm call ↓** uses one clock around the whole loop. Divide elapsed
  time by calls. Divide actual rows or calls by elapsed seconds for
  **Rows/s ↑** or **Calls/s ↑**. Each call includes scoring, creating
  the answer and dropping it.
- **p50, p95 and p99 ↓** use a separate process that starts and stops
  a clock for each call. In a round of 27,200 calls, p99 is the
  **26,928th** time in ascending order. We take the median of six such
  readings. [What can happen after p99?](metrics.md#is-p99-the-slowest-call)
- **Load and prep ↓** includes reading the fitted model and preparing
  requests. **First call ↓** ends when the first prediction returns.
  **Wall time ↓** and **peak RAM ↓** cover the whole warm-loop process
  through exit, including answer checks. Peak RAM is resident memory
  in MiB, with 1 MiB = 1,048,576 bytes.

**Direct** scores a single raw row. **Rows** takes a slice of raw rows.
Both apply the fitted preprocessing inside the call. **Dense** and
[**CSR**](sparse-inputs.md) use matrices built during preparation.
For **top 1** or **top 3**, class order comes from the original mean.
Each returned probability still refers to the full distribution.
The [dense shortlist method](classification.md#choose-a-shortlist-by-input)
arrived after these builds.

<div class="tr-figures">
<img src="assets/benchmark-shared-speed-warm.svg" alt="Warm time in microseconds, lower is better. One scaled Spambase message in Reuse took 3.1996 Direct, 3.2551 Rows, 3.1014 Dense or 2.8760 CSR.">
<img src="assets/benchmark-shared-speed-tail.svg" alt="Time per Dense 1 call in microseconds, lower is better. Median p50 fell from 3.3980 to 3.0895, p95 from 3.4640 to 3.2110 and p99 from 3.6570 to 3.3440.">
</div>

For **Dense · 1**, the primary comparison, median warm time went from
**3.3943 to 3.1014 µs**. The middle two paired differences were
−0.2914 and −0.2875 µs. Their mean, **−0.2894 µs**, divided by the
Before median gives **−8.53%**. Paired p99 fell **8.83%** and paired
peak RAM fell **88 KiB**. Only the warm time target was missed.

## Inspect the slow rounds

Choose **Spambase → Scaled · top 1 → Rows · 32 → Warm call**. In
rounds **1, 3 and 4**, Reuse took **143–152 µs** per call. In the
other three it took **95–97 µs**. All six pairs count. The middle
two differences are far apart: **+2.78** and **+49.26 µs**.

<div class="tr-figures">
<img src="assets/benchmark-shared-speed-rounds.svg" alt="Mean warm time per call by round, lower is better. Reuse ranged from 95.511 to 151.851 µs and won only round 2.">
<img src="assets/benchmark-shared-speed-p99.svg" alt="Individual-call p99 by round, lower is better. The six Reuse processes ranged from 116.093 to 130.295 µs on the separate clock.">
</div>

This was the only warm increase over 5%: **+27.73%**. The p99 workers
ran separately and saw a paired change of **+2.87%**. These clocks
tell us where to investigate, but cannot identify the cause.
We chose this request for a [new comparison of two projections](residual-speed.md#compare-the-two-builds).

Two other shortlists crossed the p99 limit. Compare them in the
viewer with **Raw** and **p99** selected:

| Input | p99 µs ↓ · Before → Reuse | Paired change ↓ | Peak MiB ↓ · Before → Reuse |
| --- | ---: | ---: | ---: |
| Spambase · top 1 · Rows 32 | 113.478 → 120.112 | +6.20% | 17.125 → 17.291 |
| Digits · top 3 · Rows 1 | 19.756 → 20.754 | +5.20% | 17.098 → 17.334 |

## Check all 55 decisions

We chose the speed rule [before measuring](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/shared-speed-protocol.md#decision).
The answers must match. Reuse must win at least **five of six** warm
pairs and reduce paired warm time by at least **10%**. Paired p99 may
rise by at most **5%** and peak RAM by at most **1 MiB**. All twelve
peak readings must be available.

| Dataset | One row · met / compared | Up to 32 · met / compared |
| --- | ---: | ---: |
| Airfoil noise | 2 / 4 | 0 / 3 |
| Spambase | 7 / 14 | 0 / 10 |
| Handwritten digits | 0 / 14 | 0 / 10 |

For example, **Airfoil → Dense · 1** met the rule: paired warm time
fell **10.91%**, p99 fell **14.28%** and peak RAM rose **0.305 MiB**.
All 55 requests had complete peak readings and none exceeded the RAM
limit. We used one CPU thread on an Ubuntu 24.04 runner with an Intel
Xeon Platinum 8573C. The allocation counts came from a different host.

To find a **paired change**, subtract Before from Reuse in each round,
then take the median of those six differences. For a percentage, divide
by the Before median. The two medians shown by the bars can come from
different rounds.

<details>
<summary>Wins, paired changes and the speed rule for every request</summary>

**Warm target** means too few wins or too small a reduction.
**Warm regression** and **p99** flag increases above 5%.
**Peak RAM** flags a rise above 1 MiB. The rule uses unrounded values.

{{#include ../design/shared-speed-decisions.md}}

</details>

<details>
<summary>Time, throughput and RAM for all 55 requests</summary>

Read each cell as **Before → Reuse (paired change)**. Measures with
**↓** favor smaller values; **↑** favors larger values. One µs is
one thousandth of a millisecond.

{{#include ../design/shared-speed-costs.md}}

</details>

## Replay the measurements

From a [checkout](install.md), verify the archive and print the primary
comparison. These commands need neither trained models nor a timer.

```sh
cargo xtask shared-speed --archive --json > speed.json
python3 - <<'PY'
import json
with open("speed.json") as f:
    report = json.load(f)
decision = report["decision"]
primary = report["workloads"][decision["primary"]]
print(decision)
for before, reuse in primary["metrics"]["warm_ns"]["pairs"]:
    print(f"{before:.1f} → {reuse:.1f} ns ({reuse - before:+.1f})")
PY
```

Want to try the API on your own machine? [Check four Banknote
predictions in Rust](shared-scratch.md#check-the-answers-in-rust)
or [compare two builds](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#shared-prediction-speed).
