# Can a bounded category replace a table of shopper–product keys?

16 December 2026 (Sydney), `e73785c`. Recorded after a row-count check,
before changing the encoder or fitting these models. The same months have
appeared in earlier Retail studies. This is a reused historical benchmark.

Two questions:

1. Can a Rust model trained from raw keys exactly reproduce the inputs
   and predictions of a model trained on externally bucketed strings?
2. Does the bucket add predictive value beyond frequency and recency?
   A smaller vocabulary alone is not evidence that a key is useful.

## Rows and clock

Use the bundled 128-product extract of D. Chen (2015),
[Online Retail](https://doi.org/10.24432/C5BW33), UCI,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The [catalog](../examples/retail/catalog.csv) was fixed before 1 April.
The 79,150 [events](../examples/retail/events.csv) are distinct days
for a shopper and product, numbered from 1 December 2010 (day 0).
SHA-256:

- `catalog.csv`: `e7930b667a46c1edcc6b210a4565f79f9657bd9c1d76c4b6999a9f8f83fe6b40`
- `events.csv`: `7e90e2226f7b5b04cc965e274f1192e047c581d4158f2deedced6542d9655703`

At each cutoff, include **all** earlier shopper–product pairs, even if
the shopper never returns. One binary label: was this same product bought
again in `[cutoff, cutoff + 61)`? Each row gets one vote. Sort by cutoff,
numeric shopper ID, then numeric item ID. The same pair may recur in
successive windows. Nothing from the label interval enters the inputs.

| Use | Cutoff | Pairs | Bought again |
| --- | ---: | ---: | ---: |
| Train | 121 | 19,040 | 3,536 |
| Train | 182 | 25,844 | 4,513 |
| Validation | 243 | 30,946 | 5,739 |
| Test | 304 | 37,060 | 6,779 |

There are **25,844 distinct training keys**, beyond the exact dictionary
limit of 4,096. Record rejection with and without rare-level pooling.
Do not silently switch encoders or drop rows.

## Models

Use two numeric inputs in order: number of distinct earlier purchase
days for the pair and days since its last purchase. Standardize from
training only and include both missing indicators. **Base** stops there.
**Hash 256** and **Hash 1,024** each add one categorical value, the two
decimal IDs joined with `:` (shopper first, no leading zeroes).

Hash the trimmed UTF-8 bytes with MurmurHash3 x86 32, seed zero.
Interpret the result as a signed 32-bit integer. Take its unsigned
magnitude modulo the requested bucket count. This is the bucket rule
of [scikit-learn FeatureHasher](https://github.com/scikit-learn/scikit-learn/blob/1.8.0/sklearn/feature_extraction/_hashing_fast.pyx)
on a single nonmissing token per row with `alternate_sign=false`.
Use separate blocks for distinct columns. Count buckets on training
only. Reserve slot 0 for missing and 1 for rare, as for exact categories.
Number frequent buckets from 2 in ascending bucket order. A bucket never
seen in training activates no slot. A new key can collide with an old one.
Use `min_frequency` 1 and report occupancy and colliding keys.

For both widths, also train TabRivet on a **Manual** CSV with each key
replaced by `b` followed by its four-digit, zero-padded bucket number,
using ordinary exact categories. Generate these strings independently
of the library. Require identical transformed f32 matrices, validation
loss curves, selected epochs and all exported probabilities. Metadata and
bundle digests may differ. Check legacy exact profiles with the earlier
CLI (`327e0358a92f5ad9b427ff79bc41b4c624b29d952a257b5c3440695447a2fccb`
on the measurement host). Exercise missing, rare, unseen, Unicode,
collisions, mixed columns, width limits and resume separately.

Pair seeds **42, 7, 123**, with no averaging of predictions. Use Base,
256, 1,024 in that order at 42 and 123; reverse at 7. At each width put
Manual after native hashing at 42 and 123, before at 7. Fit on one CPU
thread per fresh process. No class weights, sampling or test refits.

| Learner | Fixed settings | Selection |
| --- | --- | --- |
| TabRivet | Native Rust, width 16, one residual block, AdamW 0.003, decay 0.01, batch 512, shuffle 16 batches, no dropout or smoothing | Earliest minimum validation log loss, up to 16 epochs, patience 3 |
| XGBoost 3.4.1 | Official library via Rust, same transformed f32 rows, `gbtree`, CPU `hist`, `binary:logistic`, eta 0.05, `boost_from_average=1`, remaining tree defaults | Earliest minimum validation `logloss` as returned by the binding, up to 2,000 rounds, patience 50 |

For each learner, choose among Base, Hash 256 and Hash 1,024 by mean
validation log loss from exported probabilities. Ties prefer Base then
smaller widths. Save all selected checkpoints and freeze the choices
before scoring test. Use seed 42 for the deployment example.

## Scores and costs

- Primary: test log loss ↓ in nats, averaged over observed pairs and
  then over seeds. Use finite `−ln(p[observed class])` without clipping.
  Also report average precision ↑ (whole score ties), ROC AUC ↑ (half
  credit for ties), Brier score ↓ and prevalence. Give paired differences
  against Base. Report all designs, even if worse. Only recommend adding
  a key for a learner if selected on validation, lower test log loss on
  all three seeds and no lower mean test AP. No claim about new products,
  unseen shoppers, causal lift or a random sample of stores.
- Save per-split and matrix hashes, model bytes, validation history,
  selected steps and prediction evidence sufficient to recompute scores.
  Check the raw-key transform independently. A collision is an additional
  distinct training key assigned to an already occupied bucket.
- Record process wall time ↓ and peak RSS ↓ through exit in fresh
  release workers for training and prediction. Keep bytes and report
  MiB; preserve unavailable measurements. Report Manual preprocessing
  separately and include it once when comparing end-to-end preparation
  plus training. Exclude common row construction, compilation and audits.
  Native fits include CSV, transforms and checkpoints. Tree fits start
  with the prepared matrix and save a selected tree prefix. Do not rank
  these as equal-cost training pipelines.
- For each seed-42 design, compare encoded single-row calls on the
  first 4,096 validation rows, looping in order. Exclude first request
  and 1,024 warm-ups. Use 16,384 timed calls in each of three fresh
  processes per engine, alternating engine order. Keep process peak
  RSS and median per-process p50, p95, p99 latency ↓ and requests/s ↑.
  Both receive identical transformed inputs. Disclose any batching,
  allocation and library-conversion costs inside the call. Check every
  validation-prefix output against the corresponding saved predictions.
