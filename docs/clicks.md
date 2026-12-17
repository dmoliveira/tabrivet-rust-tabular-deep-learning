# Which news section comes next?

After five page requests, suggest three of 17 sections. On **37,276 held-out
visitors**, TabRivet put the next section in its top three **87.27%** of the
time. A rule using the last two sections scored **85.62%**.

<img class="tr-cover" src="assets/clicks.webp" width="1200" height="400" alt="Five requests at a desktop computer lead to three possible news sections.">

```sh
cargo playbook --only msnbc
```

This offline Rust example fits a classifier and compares three rules on
**validation**. Open `msnbc/next/shortlist.csv` in the printed folder.
Use `cargo notebooks clicks` for the [step-by-step notebook](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/clicks.ipynb).

## Guess the sixth request

Validation visitor 8 went **frontpage → frontpage → sports → frontpage →
sports**. Would you suggest another sports page or a return to the front page?

<div class="tr-response" data-trail hidden>
<template><!--
{{#include ../examples/msnbc/sections.csv}}
--></template>
<label>Validation example<select></select></label>
<ol aria-label="First five requests in order" aria-live="polite"></ol>
<details>
<summary>Reveal the shortlist and sixth request</summary>
<div></div>
<p></p>
</details>
</div>

<p class="tr-answer">For visitor 8 the model gave frontpage <strong>49.16%</strong>
and sports <strong>48.18%</strong>. The next request was sports. That’s a
miss with one slot and a hit with three.</p>

Probabilities refer to all 17 options, so three guesses can sum to less than 100%.

## What did the model learn from?

Each row describes one visitor. All inputs stop at request five. `lag5`
is the oldest and `lag1` the most recent. IDs are **categories**:
13 means sports, not 13 visits. `next` is the target.

| Input for visitor 8 | Value | How to count |
| --- | ---: | --- |
| `distinct` | 2 | Different sections in the path |
| `switches` | 3 | Changes between consecutive requests |
| `streak` | 1 | Uninterrupted run at the end |
| `last_count` | 2 | Visits to the final section anywhere in the path |

```yaml
{{#include ../examples/msnbc/next.yaml}}
```

This is **multiclass classification**: one section comes next. Use
[ranking](retail.md) when several items can be relevant for the same
shopper. To serve a live history, compute the same [counts in Rust](features.md#from-clicks-to-transitions)
and pass them with the five IDs to `model.top_classes`.
For many visitors, [pack the same inputs into nine pairs per row](sparse-inputs.md#follow-one-visitor).
Lesson 10 turns those pairs into [one vector for prediction and search](embedding-reuse.md).
For three independent models, [see how a fourth choice gets into the top three](class-session.md#follow-one-reader).

## Fit and reuse history counts

Try the last five requests. If the full path is new, the
[suffix model](features.md#use-more-than-one-click) uses the last four,
then three, down to overall popularity. Rare paths borrow information
from shorter ones.

```sh
cargo tabrivet fit-history examples/msnbc/next.yaml --max-index-mib 1 -o runs/history.safetensors
cargo tabrivet predict-history runs/history.safetensors examples/msnbc/validation.csv --strength 100 -o runs/history.csv
```

`fit-history` reads only `data.train`. List event columns **oldest to
newest** in `schema.categorical`. Use decimal IDs `0` to `classes − 1`,
without blanks or leading zeros. Each row contributes one target.
`--order 2` would use up to the last two events. The default uses all five.
The 172,530 training rows produce **36,108** paths including the empty
one, **76,030** nonzero counts and **705,129 bytes** of packed tables.
That excludes the file header, training workspace and prediction buffers.

To give counts a quarter of the probability and the neural network the
remaining three quarters:

```sh
cargo tabrivet train examples/msnbc/next.yaml --run runs/news-network --quiet
cargo tabrivet predict-history runs/history.safetensors examples/msnbc/validation.csv \
  --network runs/news-network/best.safetensors --strength 100 --weight 0.25 \
  --threads 4 -o runs/news-blend.csv
```

Read `prediction` and `probability_0` to `probability_16` in input order.
The target is optional. Only the network needs the numeric features.
Keep the same section IDs in both models. The commands report elapsed
seconds and peak process RAM in MiB; prediction also reports load time.
Use new output paths. Pick depth, strength and weight on validation data.
[Watch a single match change the prediction](suffix.md#follow-five-clicks)
or run `cargo notebooks suffix` to compare repeats with switches.

## Compare the same visitors

**Top-k accuracy ↑** counts visitors whose next section appears in the
first *k* suggestions. **Log loss ↓** penalizes low probability on the
correct section. A confident wrong answer costs more than a near tie.

<div class="tr-figures">
<img src="assets/benchmark-clicks-loss.svg" alt="Test log loss: popularity 2.5371, last one 1.3374, last two 1.1989, TabRivet 1.1065. Validation: 2.5312, 1.3334, 1.1975, 1.1000.">
<img src="assets/benchmark-clicks-accuracy.svg" alt="Test top 3 accuracy: popularity 39.63%, last one 82.33%, last two 85.62%, TabRivet 87.27%. On switches alone: 35.46%, 48.91%, 58.42%, 63.30%.">
</div>

The three rules count sixth requests in the **training split**:

- **Popularity:** use the same section frequencies for everyone.
- **Last one:** use frequencies after the same fifth section. Its first
  guess here always repeats that section. We add one count per possible
  answer to both this rule and popularity so unseen answers get some probability.
- **Last two:** use frequencies after the same fourth and fifth sections.
  Add 17 observations distributed according to the last-one rule. This
  gives rare pairs a fallback.

## Who benefits from three slots?

<div class="tr-response" data-clicks hidden>
<template><!--
{{#include ../benchmarks/results/native-msnbc-be2e577.json}}
--></template>
</div>

With three slots, the network matched **32,530** visitors versus **31,916**
for the last-two rule. The difference of **614** hides two effects:

| Test visitors | Last two | TabRivet | Difference |
| --- | ---: | ---: | ---: |
| Changed section | 7,532 | 8,160 | +628 |
| Stayed in the same section | 24,384 | 24,370 | −14 |

With only **one** slot, popularity actually matched more of the switchers
than the network (2,719 vs 2,596). But we learn who switched **after**
the next request. These groups help explain mistakes; they cannot be
used to choose a rule in advance.

We **do** know the fifth section when we make a prediction.
[Give a busy section and a quiet one equal weight](sections.md#follow-one-section)
and check how the sixth-click errors change.

## Do the counts help?

Keep the model settings fixed and try three input sets with the same
seeds (42, 7, 123). Select by mean **validation log loss ↓**.

```sh
cargo tabrivet tune examples/msnbc/next.yaml --grid examples/msnbc/ablation.yaml --run runs/click-study
```

| Inputs | Seed 42 | Seed 7 | Seed 123 | Mean ↓ |
| --- | ---: | ---: | ---: | ---: |
| Last section | 1.3366 | 1.3357 | 1.3359 | 1.3361 |
| All five sections | 1.1031 | 1.1036 | 1.1016 | 1.1028 |
| All five + counts | 1.1000 | 1.1020 | 1.1015 | **1.1012** |

Most of the gain came from including earlier sections. The counts
helped a little on all three seeds. They summarize the same five
requests. We used the first seed of the selected recipe for the test.

## Runtime and peak RAM

```sh
cargo playbook --only msnbc --test
```

One test run, including fitting, baseline scoring and CSV writes, took
**2.86 s** with **10.84 MiB** peak RAM. The model file was **21,852 bytes**.
Open `runtime.json`, `classification.json` and `baselines.json` under `msnbc/next/`.

The original CLI benchmarks (`be2e577`) used one Apple M5 Pro CPU thread.
Each number below is the median of three fresh processes reading the
same test CSV ten times.

| Rows per call | p50 ↓ | p99 ↓ | Rows/s ↑ | Peak RAM ↓ |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.458 µs | 0.584 µs | 1,483,034 | 12.89 MiB |
| 256 | 105.333 µs | 128.041 µs | 1,649,376 | 8.09 MiB |

Latency covers a whole **encoded batch** and probability decoding.
Throughput includes CSV input. Neither times sorting or writing suggestions.
Process RAM includes the timing samples: 372,760 single-row calls versus
1,460 batch calls. [Original protocol and measurements](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#next-section-prediction).

A later [paired timing study](latency.md#timing-millions-of-calls) changed
how the CLI stores durations. At 372,760 calls the median peak fell from
**13.02 to 7.91 MiB** across five rounds. The predictions were identical.

## What this test covers

D. Heckerman, [MSNBC.com Anonymous Web Data](https://doi.org/10.24432/C5390X)
(1999), UCI, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Of 989,818 visitors on September 28, 246,859 had at least six recorded
requests. We kept their first six, recoded the sections, added counts
and [split by visitor](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/README.md#predict-the-next-news-section):
172,530 train, 37,053 validation, 37,276 test.

Different visitors can follow identical paths. Cached pages may be
absent. This measures the next **recorded section** for other visitors
on the same day. It cannot tell us who will return, which article they
will read, or whether showing suggestions will change their choices.
