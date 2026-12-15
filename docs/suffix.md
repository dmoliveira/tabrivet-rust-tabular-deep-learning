# How much should one match count?

Only **one** training visitor followed the same five clicks as visitor
91. That reader stayed in `misc`. Our reader switched to `local`.
How could we have seen that coming?

<img class="tr-cover" src="assets/suffix.webp" width="1200" height="400" alt="A magnifying glass picks out the last two sports visits in a trail of five news sections.">

```sh
cargo notebooks suffix
```

[Lesson 21](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/suffix.ipynb)
fits two models on 172,530 training visitors. It saves three charts and
a nine-row `validation.csv`. To replay the full comparison without
training, run `cargo xtask suffix --archive`.

## Follow five clicks

Start with **visitor 91**, depth **5**. Change **smoothing strength**
from **1** to **100**. Watch the first choice and the share of the
prediction that comes from a shorter path. The viewer uses counts alone.

<div class="tr-response" data-suffix hidden>
<template><!--
{{#include ../design/suffix.json}}
--></template>
</div>

The five sections were `msn-sports → misc → msn-sports → local → misc`.
Only one training path matched all five. But **1,082** ended in
`local → misc`. Just **228** of those continued to `misc`.

| Strength | Weight of the one exact match | Chance of `misc` | Chance of `local` | First choice |
| ---: | ---: | ---: | ---: | --- |
| 1 | 1/2 | 83.92% | 7.43% | `misc` |
| 100 | 1/101 | 26.43% | 58.74% | `local` ✓ |

A **suffix** is the end of a path. Start with overall popularity, adding
one count to each of the 17 possible answers. Then use the last click,
the last two and so on. At each depth:

1. Count the training matches and what came next.
2. Borrow **strength** votes from the shorter prediction. Divide those
   votes in proportion to its probabilities.
3. Divide each section’s votes by **matches + strength**. If there are
   no matches, keep the shorter prediction.

The strength changes **every** step. The same reader can contribute at
several depths, so five levels of evidence need not mean five readers.

**Try two more paths at strength 100.** Visitor **24** has no full
match. Dropping the oldest click leaves four matches and exactly the
same probabilities. For visitor **2409**, depths four and five both
have five matches. Yet adding that last level changes the first choice
from `frontpage` (42.38%) to `tech` (42.83%).

## How many clicks help?

With only the last click, the rule always guesses a repeat first.
That gets **24,377** first choices right but misses every switch.
With five clicks, it catches **2,406 of 12,676** switches in the first
slot and **7,780** in the first three.

<div class="tr-figures">
<img src="assets/benchmark-suffix-loss.svg" alt="Validation log loss ↓ at depths zero through five: 2.5312, 1.3335, 1.1979, 1.1545, 1.1346, 1.1222. Lower is better.">
<img src="assets/benchmark-suffix-switches.svg" alt="Top-three accuracy on switches ↑ at depths zero through five: 35.96%, 47.75%, 57.00%, 59.56%, 60.66%, 61.38%. Higher is better.">
</div>

<details>
<summary>Compare all six depths at the same strength</summary>

{{#include ../design/suffix-depth.md}}

**Histories** counts distinct training endings of that length.
**Longest match** counts validation visitors whose longest known ending
has that length. **Top 1** and **Top 3** count correct suggestions among
all 37,053 validation visitors. Strength is 100 throughout; depth zero
uses popularity alone.

</details>

## Mix two predictions

The history rule sees the five section IDs. The [neural network](clicks.md#what-did-the-model-learn-from)
also sees four counts, including how often the reader changed sections.
For each possible next section, add **75% of the network probability**
to **25% of the history probability**. Rank the 17 resulting probabilities.

Why a quarter? It gave the lowest **log loss ↓** averaged across three
seeds. A confident miss costs more than a close call. The gain over
a half was just **0.000062**. Try `weight = 0.5` in step 6 of the
notebook and rerun from there. No refit is needed.

<details>
<summary>Check the selection, including the near tie</summary>

{{#include ../design/suffix-weights.md}}

Every entry is a validation log loss. First we tried popularity and six
strengths for each depth from one to five: **31 settings** in total.
Depth five and strength 100 won. Then we held that rule fixed and chose
one weight for all three seeds. The same visitors also guided early
stopping. These numbers describe **validation**, not a fresh test.

</details>

## Who gains a correct answer?

A **stay** means click six repeats click five. A **switch** means
the section changed. We can separate these groups only after seeing the
answer. Every visitor gets the same blend.

At seed 42, the blend fixed **179** first choices and lost **114**
that the network had right. The net gain of **65** hides a difference:
**+140** on stays, **−75** on switches.

<div class="tr-figures">
<img src="assets/benchmark-suffix-fixed.svg" alt="New validation hits ↑ from blending, stay then switch. First choice: 149 and 30. First three: 9 and 144. More is better.">
<img src="assets/benchmark-suffix-lost.svg" alt="Lost validation hits ↓ from blending, stay then switch. First choice: 9 and 105. First three: 1 and 138. Fewer is better.">
</div>

Give the reader three slots and the tradeoff changes. The blend gains
**six** switch hits at seed 42, **57** at seed 7 and **65** at seed 123.

<details>
<summary>Count hits gained and lost for each seed</summary>

{{#include ../design/suffix-changes.md}}

**Fixed** means the network missed and the blend hit. **Lost** means
the reverse. An answer moving from second to first can fix the first
choice without changing the top-three result.

</details>

### Which model wins?

**XGBoost** had the lowest overall log loss: **1.08853**. Blending
lowered the network’s mean from **1.10117 to 1.09395**. On stays alone,
history had the lowest loss. On switches, blending lowered log loss but
made the **Brier score ↓** worse on every seed. Brier checks squared
errors across all 17 probabilities; log loss looks at the probability
assigned to the recorded section.

{{#include ../design/suffix-quality.md}}

These are means on the same visitors for seeds 42, 7 and 123. History
has no seed. Its first three suggestions missed just **one** of the
24,377 stays. The three XGBoost fits gave identical probabilities.
**Top 1 ↑** and **Top 3 ↑** are percentages correct; higher is better.
For a separate held-out comparison with shorter rules, see [lesson 10](clicks.md#compare-the-same-visitors).

## Time and peak RAM

History alone was faster than the network in **five of six** paired
CSV runs. It also used **more memory**. The count tables take 705,129
bytes and their file takes 705,937 bytes. The network file takes just
21,852 bytes. Peak RAM includes the process, models and working buffers.

<div class="tr-figures">
<img src="assets/benchmark-suffix-time.svg" alt="Median prediction time ↓ per validation CSV: network 200.66 ms, history 142.94 ms, blend 201.90 ms. Lower is better.">
<img src="assets/benchmark-suffix-ram.svg" alt="Median process peak RAM ↓: network 8.95 MiB, history 9.78 MiB, blend 10.84 MiB. Lower is better.">
</div>

{{#include ../design/suffix-times.md}}

**Predict** includes reading all 37,053 rows and writing every class
probability. **Wall** covers the entire command. Each column shows its
own median. **Δ** pairs each run with the network in the same round
*before* taking the median. The blend added **18.35 ms** and **1.95
MiB** by that measure. Timings varied across rounds.

Seed 42 · four CPU threads · 512 visitors per batch · Apple M5 Pro.
Try the [three CLI workflows](clicks.md#fit-and-reuse-history-counts)
or [compare sparse and dense inputs](sparse-inputs.md).

<details>
<summary>Training time, model sizes and peak RAM</summary>

{{#include ../design/suffix-fits.md}}

Each fit used one CPU thread. Wall time includes process startup and
model export. The tree worker also loads prepared matrices and returns
validation probabilities; its fit peak is read before that prediction.
The blend reuses two saved models.

</details>

## Export the same predictions

How much time goes into writing **629,901 probabilities**? We ran the
same models through two releases of the CSV writer. The **numeric**
writer formats numbers into one 64 KiB buffer. The **general** writer
also handles text fields and quoting. Both produced **identical files**
for each model, down to the last byte.

The numeric writer finished sooner in **9 of 12** paired exports with
the network alone and **9 of 12** with history alone. The **blend**
split **6–6**. Its median paired time **increased** by 57.92 ms in the
first session and 28.44 ms in the repeat. Peak RAM changed by less than
0.1 MiB in either direction on the paired medians.

<div class="tr-figures">
<img src="assets/benchmark-exports-time.svg" alt="Median prediction time, lower is better. In the repeat, general to numeric: network 226.32 to 181.54 ms, history 120.57 to 105.48 ms, blend 156.72 to 190.18 ms.">
<img src="assets/benchmark-exports-ram.svg" alt="Median process peak RAM, lower is better. In the repeat, general to numeric: network 9.09 to 9.05 MiB, history 9.86 to 9.96 MiB, blend 10.91 to 10.89 MiB.">
</div>

**1** and **2** mark separate sessions on the same Mac. Each bar is
the median of six fresh processes after one warm-up. Prediction includes
input, scoring and saving the file, so these times also reflect other
work on the computer.

<details>
<summary>Compare the two writers round by round</summary>

{{#include ../design/export-pairs.md}}

For **Δ**, subtract general from numeric in each round, then take the
median. Negative means less time or memory. The two speed counts compare
prediction alone and the whole process, respectively.

{{#include ../design/export-costs.md}}

Here each column has its **own** median. Look at history in session 1.
The numeric writer had a higher median time, yet finished sooner in
four paired rounds. The runs varied enough to change the conclusion
depending on how you compare them.

```sh
cargo xtask exports --archive
```

[Inspect the measurements and reproduce the comparison](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#prediction-exports).

</details>

[Replay the benchmark and inspect the evidence](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#click-history).
D. Heckerman, [MSNBC.com Anonymous Web Data](https://doi.org/10.24432/C5390X),
UCI, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Each visitor contributes one row. This predicts a recorded section on
[one day](clicks.md#what-this-test-covers); it cannot tell us whether
showing a suggestion would change someone’s choice.
