# Does a fixed width make a batch faster?

**We kept the generic Rust code.** Telling the compiler that a hidden
layer was 48 numbers wide cut warm time by **9.90%** for a batch of
mail. We had set a 10% target. For a single sparse message, the time
within which 99% of calls finished (p99) **rose 24.26%**.

<img class="tr-cover" src="assets/abacus.webp" width="1200" height="400" alt="A nuthatch carries an envelope toward a wooden abacus beside a stack of letters tied with red string.">

## Compare the two builds

Our mail filter returns the most likely class for up to **32 messages**
at once. Both builds picked the right class for **404 of 425** messages
in the selection file and returned identical probability bits.

**Generic** reads the width at runtime. **Fixed** uses an array of
48 sums in the [residual block](#what-changed-in-rust). The same three
networks score each message, average their probabilities and
[adjust the mean](shared-temperature.md) before returning the top class.

1. Start with **Spambase → Scaled · top 1 → Rows · 32**. Compare **Warm
   call** and **p99**. How many rounds did Fixed win on each clock?
2. Choose **Round 1**, then **Round 2**. Which build ran first?
   Each bar shows one process. The scale stays fixed across rounds.
3. Return to **Median**. Compare **Rows · 1** and **Rows · 32**.
   Watch the heap requests below the chart. Why does the byte count
   stay the same?

<div class="tr-response" data-shared-speed data-residual role="group" aria-label="Compare Generic and Fixed by dataset, prediction, input, batch size, measure and round" hidden>
<template><!--
{{#include ../design/residual-speed.json}}
--></template>
</div>

For that first setting, **Fixed won all six rounds on both clocks**.
Here’s why a win in every round can still fall short.

| Measure ↓ | Generic | Fixed | Median paired change |
| --- | ---: | ---: | ---: |
| Warm time per call | 70.3130 µs | 63.2062 µs | −6.9638 µs (−9.90%) |
| p99 per call | 95.6700 µs | 87.0365 µs | −9.7985 µs (−10.24%) |
| Peak RAM | 17.672 MiB | 17.746 MiB | −28 KiB |

Subtracting the two warm medians gives a saving of **7.1068 µs**.
But those medians combine different rounds. Subtract **within each
round** first, then take the median saving: **6.9638 µs**. We needed
**7.0313 µs**. Pairing also explains why the RAM change has the
opposite sign from the difference between the two bar heights.

<div class="tr-figures">
<img src="assets/benchmark-residual-rounds.svg" alt="Warm time per call, lower is better. Generic took 69.670 to 71.716 µs. Fixed took 62.901 to 63.583 µs and won all six pairs.">
<img src="assets/benchmark-residual-p99.svg" alt="p99 time, lower is better. Fixed won all six pairs. The largest gap came in round 4: 146.651 to 91.571 µs.">
</div>

The **warm clock** times the whole loop. Each process makes 128 passes
over the 425 messages, with 13 batches of 32 and one of nine per pass.
Divide the elapsed time by **1,792 calls**. For **p99**, a separate
process times each call. In ascending order, take time **1,775**.
Each clock has its own six pairs.

## Find the slow calls

Keep **Scaled · top 1** and switch to **CSR · 1**. The message is
already encoded as a sparse row. Fixed won all six warm pairs here
too. But on the p99 clock it won only **rounds 2 and 3**. Try
round 1: the slow end of the distribution went from **2.361 to
3.613 µs**. The median paired increase was **0.590 µs**.

<div class="tr-figures">
<img src="assets/benchmark-residual-warm.svg" alt="Warm time per message, lower is better. Fixed took 2.2594 µs for Direct, 2.1267 for Rows and 2.0012 for CSR.">
<img src="assets/benchmark-residual-tail.svg" alt="p99 time per message, lower is better. The medians fell for Direct and Rows but rose from 2.4315 to 3.5970 µs for CSR.">
</div>

Now choose **CSR · 32**. This time p99 fell **8.50%** and warm time
fell **10.13%**. The batch qualified. If you start with raw messages,
compare **Rows · 32** instead: its clock includes the work of encoding
each message. The CSR clock starts with prepared inputs.

<div class="tr-figures">
<img src="assets/benchmark-residual-rate.svg" alt="Rows per second, higher is better. With up to 32 messages, Rows rose from 431,743 to 480,288 and CSR from 422,038 to 470,410.">
<img src="assets/benchmark-residual-peak.svg" alt="Process peak RAM, lower is better. Median Rows peaks were 17.672 and 17.746 MiB; CSR peaks were 17.719 and 17.576 MiB.">
</div>

## What changed in Rust?

A residual block adds a correction to its input. To calculate the
correction, each output starts at its bias and adds a product for
each nonzero input, in column order. **48 × 48** means up to 2,304
products per member. The same block runs three times per message.

The [candidate patch](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/native/residual48.patch)
chooses the existing fixed-size projection for this one shape:

```rust,ignore
if delta.len() == 48 {
    layer.dense_fixed::<48>(x, std::iter::empty(), delta);
} else {
    layer.linear(x, delta);
}
```

`delta` holds the correction before activation. The empty iterator
means there are no extra categorical columns inside this block.
Each of the 48 sums can progress independently, but the additions
within one sum must stay in order. With float32, `(1e20 + 1) - 1e20`
gives zero, while `(1e20 - 1e20) + 1` gives one.

The compiler may keep several sums in registers. It may also run out
of registers and store some on the stack. The clocks measure the
whole public call. They can’t tell us which instructions explain a
change.

## Count the answers

Each owned top-one result holds a 24-byte list header and one
16-byte class score on this 64-bit build. One pass needs **425 × 40
= 17,000 bytes** either way. Batching lets one allocation hold all
the headers in that call.

| Scaled top 1 | Calls per pass | Heap requests ↓ | Allocated bytes ↓ | Largest answer ↓ |
| --- | ---: | ---: | ---: | ---: |
| Rows · 1 | 425 | 425 + 425 = 850 | 17,000 | 40 B |
| Rows · 32 | 14 | 425 + 14 = 439 | 17,000 | 1,280 B |

Both builds allocated only their answers in all 55 heap comparisons.
These counters come from a separate run. **Peak RAM** in the viewer
includes the whole timed process through exit: loading the model,
preparing requests and checking predictions as well as scoring.

## Check the decision

We chose the primary request after [a previous study](shared-speed.md#inspect-the-slow-rounds)
found a slow batch. This comparison starts from a newer build and
uses only pairs from the same machine.

Fixed won **137 of 144 warm pairs** across the 24 Spambase requests.
Only **five requests** qualified. Many wins were small. We counted
each request once and divided its median paired change by its Generic
median to get a percentage.

To qualify, a request needs identical answers, at least **five warm
wins**, **10% less** paired warm time or better, a p99 increase of
at most **5%** and a peak increase of at most **1 MiB**. All twelve
peak readings must be available.

To adopt the change we required the primary and at least **12 of 24**
Spambase requests to qualify. A warm or p99 increase above 5%, a peak
increase over 1 MiB or any missing peak ruled it out. This last check
includes the **Airfoil** and **Digits** controls. Their residual blocks
have widths 32 and 96, so neither uses the new path.
Their paired warm changes were **+0.01%** and **+0.40%**, respectively.
All 26 requests had complete peak readings and passed the RAM limit.

<details>
<summary>All 26 decisions, including both controls</summary>

**Warm target** means too few wins or too small a reduction.
**Warm regression** and **p99** flag increases above 5%.

{{#include ../design/residual-speed-decisions.md}}

</details>

<details>
<summary>Warm calls, percentiles, throughput and process costs</summary>

Read each cell as **Generic → Fixed (paired change)**. Lower is
better for **↓**, higher for **↑**.

{{#include ../design/residual-speed-costs.md}}

</details>

<details>
<summary>Heap requests and bytes for all 55 comparisons</summary>

{{#include ../design/residual-speed-heap.md}}

</details>

## Replay the six pairs

Run from a [checkout](install.md). The replay verifies the saved
answers, heap records, timing samples and the decision from
[one Ubuntu run](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/actions/runs/50572969967)
on an Intel Xeon 6973P-C. Other widths, processors and training
workloads need their own measurements.

```sh
cargo xtask residual-speed --archive --json > residual.json
python3 - <<'PY'
import json
from statistics import median

with open("residual.json") as f:
    report = json.load(f)
decision = report["decision"]
case = report["workloads"][decision["primary"]]
for key in ("warm_ns", "p99_ns"):
    pairs = case["metrics"][key]["pairs"]
    changes = [b - a for a, b in pairs]
    change = 100 * median(changes) / median(a for a, b in pairs)
    print(key, sum(d < 0 for d in changes), "wins", f"{change:+.2f}%")
print("Adopt Fixed:", decision["adopt"])
PY
```

See the [frozen plan](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/residual-speed-protocol.md)
and [reproduction commands](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#fixed-width-residual-blocks).
