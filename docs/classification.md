# Where did the classifier go wrong?

The [first classifier](quickstart.md) got 28 of 30 flowers right. Were
the two errors spread across species? Use `--detailed` to see the counts
behind the score.

```sh
tabrivet evaluate runs/flowers/best.safetensors examples/iris/test.csv --detailed
```

## Read the confusion matrix

In `confusion_matrix`, a **row is the true class** and a **column is the
predicted class**. Class IDs start at zero. Here is one native CPU result
with the bundled settings.

<figure class="tr-matrix">
<table>
<caption>Iris · 30 test flowers</caption>
<thead><tr><th scope="col">Actual ↓<br>Predicted →</th><th scope="col">Setosa</th><th scope="col">Versicolor</th><th scope="col">Virginica</th></tr></thead>
<tbody>
<tr><th scope="row">Setosa</th><td class="hit">10</td><td>0</td><td>0</td></tr>
<tr><th scope="row">Versicolor</th><td>0</td><td class="hit">8</td><td class="miss">2</td></tr>
<tr><th scope="row">Virginica</th><td>0</td><td>0</td><td class="hit">10</td></tr>
</tbody>
</table>
<figcaption>Correct answers are on the diagonal. Both mistakes were versicolor flowers labeled virginica.</figcaption>
</figure>

Read `per_class` for virginica (ID 2). Higher precision, recall and
F1 are better. Support is a count, not a score.

- **Support**: 10 flowers were actually virginica.
- **Recall**: we found all 10, so recall was 10/10 = 100%.
- **Precision**: only 10 of the 12 predicted virginicas were correct,
  so precision was 10/12 ≈ 83%.
- **F1** combines precision and recall. Macro F1 averages across all
  configured classes. A class with no examples or predictions gets zero F1.

Precision or recall is `null` when its denominator is zero.
`balanced_accuracy` averages recall over classes present in the CSV.
It gives a rare class the same weight as a common one.

To see where a classifier struggles, [compare scores by group](groups.md).
For example, `evaluate --group-by day_of_week` returns a full report
for each weekday as well as the overall report. The model scores each
contact once.

## Shortlist three letters

Suppose a reader can choose between three suggestions. How often is the
right answer on that list? The Letter Recognition example uses 16 shape
measurements per printed capital letter. IDs run from **A = 0** to **Z = 25**.

```sh
cargo tabrivet train examples/letters/classifier.yaml --run runs/letters
cargo tabrivet evaluate runs/letters/best.safetensors examples/letters/validation.csv --detailed
cargo tabrivet predict runs/letters/best.safetensors examples/letters/validation.csv \
  --top-k 3 -o runs/letters/shortlist.csv
```

In `top_k_accuracy`, `hits` counts how many rows have the correct class
among the first `k` guesses. Pick a list length on validation rows. In one
Rust CPU run, 1,823 of 1,891 validation letters were correct on the first
guess. A list of three contained 1,879 correct labels.

<figure class="tr-shortlist">
<figcaption>Letter Recognition · test row 12 · true letter U</figcaption>
<ol>
<li><strong>N</strong><span>First guess</span>97.73%</li>
<li class="correct"><strong>U</strong><span>Correct · rank 2</span>1.27%</li>
<li><strong>D</strong><span>Third guess</span>0.56%</li>
</ol>
</figure>

The first CSV pair is `class_rank_1,probability_rank_1`. The next pair is
rank 2, and so on. Probabilities still refer to **all 26 letters**. The
list keeps the original scores and breaks ties by smaller class ID.

With seed 42, epoch 25 had the lowest validation log loss. On 3,010
held-out rows the first guess was correct 2,885 times (95.85%). Three
guesses included the answer 2,995 times (99.50%). This measures how often
the answer is available, not how often a reader will choose it.

`predict --top-k` always gives exactly `k` guesses. For a list that
can be empty or change length with the input, use [class sets](calibration.md#predict-a-set-of-classes).

For a recommendation example, [suggest three news sections](clicks.md).
To compare a baseline or another classifier, [score its own predictions](#score-another-classifier).

```rust,ignore
use tabrivet::{Backend, Predictor, Row};

fn main() -> anyhow::Result<()> {
    let model = Predictor::load("runs/letters/best.safetensors".as_ref(), Backend::Cpu)?;
    let x = [3., 6., 4., 5., 4., 6., 7., 5., 4., 6., 5., 9., 4., 8., 1., 8.].map(Some);
    for guess in model.top_classes(Row::new(&x, &[]), 3)? {
        let letter = char::from(b'A' + guess.class as u8);
        println!("{letter}: {:.2}%", guess.probability * 100.);
    }
    Ok(())
}
```

### Choose a shortlist by input

Use the data you already have. For a three-letter shortlist, each entry
contains a zero-based class ID and its share of the full distribution.
With fewer than three classes, reduce `k` to the class count or less.

| Starting point | Rust call |
| --- | --- |
| One raw row | `model.top_classes(row, 3)?` |
| Several raw rows | `model.top_classes_batch(&rows, 3)?` |
| [Fitted dense inputs](predict.md#export-and-reuse-network-inputs) | `model.top_classes_transformed(&dense, 3)?` |
| [Fitted CSR inputs](sparse-inputs.md#reuse-the-encoded-rows) on CPU | `model.top_classes_sparse(&csr, 3)?` |
| [Last hidden layer](embedding-reuse.md) of a single network | `model.top_classes_embeddings(&vectors, 3)?` |
| A CSV file, 512 rows per batch | `model.top_classes_csv(input, output, 512, 3)?` |

For [independent fits](ensemble-review.md#shortlist-three-digits), use
the same calls on an `Ensemble` for rows, dense inputs, CSR or CSV.
An ensemble shares fitted inputs across models. Each model computes its
own hidden layer, so there is no common embedding to pass in.

Scoring one list at a time? [Reuse a class session](class-session.md#choose-a-session-input)
to borrow the guesses from a CPU workspace. You can also
[score a dense or CSR batch](class-speed.md#try-a-bounded-batch-in-rust)
without keeping every list. Need to look up suggestions later?
[Score repeated inputs once](row-groups.md#compare-the-batches)
and borrow each result by its original row index.

To use [adjusted probabilities](#adjust-the-probabilities), replace
`model` with `scaled` in the table. Build the input matrix with the
original model. Scaling preserves class order, even when two small
probabilities round to zero. [Run a four-row check](shared-scratch.md#check-the-answers-in-rust).

## Score another classifier

Have probabilities from a tree, a neural network or a rule? Feed one
row at a time into the same Rust report. Use one label order throughout.
For example, let **0** mean negative and **1** positive:

```rust
use tabrivet::ClassificationScores;

let mut scores = ClassificationScores::new(2)?.with_review(&[50, 100])?;
for (actual, p) in [(1, [0.2, 0.8]), (0, [0.2, 0.8])] {
    scores.push_probabilities(actual, &p)?;
}
let report = scores.finish()?;
assert_eq!(report.confusion_matrix, [[0, 1], [0, 1]]);
assert_eq!(report.roc_auc, Some(0.5));
assert_eq!(report.review.unwrap().budgets[0].expected_positives, 0.5);
```

Both rows predict positive. At a **50%** budget there is one place
and the two rows tie. The positive might come first or second, so the
expected number found is **½**. A model that orders them correctly
gets ROC AUC **1.0 ↑**.

| Available output | Supply per row | Binary ranking key |
| --- | --- | --- |
| `push_probabilities` | One `f32` probability per class, including both binary columns | Class 1 probability |
| `push_probabilities_f64` | One `f64` probability per class, including both binary columns | Full-precision class 1 probability |
| `push_logits` | One raw class-1 logit for binary, one logit per class for multiclass | Raw logit |

Choose one method per report. A probability row must sum to 1 within
`0.000001`. TabRivet keeps the supplied values and floors only the true
class at `1e-15` for **log loss ↓**. Passing probabilities as logits
would apply softmax twice. Raw logits can retain differences lost when
probabilities round to 0 or 1.

**Why keep `f64`?** Suppose a positive row scores `0.500000001` and a
negative row scores `0.5`. At 50% review, the positive takes the only
place. Converting both to `f32` creates a tie and cuts expected hits
from 1 to ½. Pass the original probabilities to `push_probabilities_f64`
when scoring predictions returned by the Rust SDK.

Have a site or customer ID for each prediction?
[`GroupedClassificationScores`](groups.md#bring-your-own-predictions)
adds a group ID to each call and reports both overall and by ID.

### Rank selected classes against the rest

`ClassificationScores::new(4)?.with_one_vs_rest(&[0, 1, 2, 3], false)?`
adds `one_vs_rest` to the report. You can also set `one_vs_rest` and
`strict_curves` in `ClassificationOptions`. Probabilities keep their supplied
precision. For logits the sort uses log probabilities after normalization.
All columns share an 8 MiB buffer; above 524,288 row-column pairs, allow
temporary disk for sorted runs (16 bytes per entry, plus merge space).

Each class gets a half win for tied positive-negative pairs. Average
precision uses each complete tie at once. AUC requires both labels; AP
requires positives. Each mean reports the number of contributing columns
and their total positive support. Strict mode rejects incomplete coverage.
The binary fields retain their existing meaning.

## Evaluate labeled text

Try this from a checkout with new output paths:

```sh
cargo tabrivet text train examples/reviews/triples.yaml -o reviews.safetensors
cargo tabrivet text evaluate reviews.safetensors examples/reviews/validation.csv \
  --review-percent 25,50,100 --reliability confidence.svg
```

Look under `scores`: the two-label model gets **6 of 8** right,
**0.2563 log loss ↓** and **0.9375 ROC AUC ↑**. In
`scores.review.budgets`, the first two places find two of four positives:
**100% precision ↑**, **50% recall ↑**. These invented validation rows
also selected the checkpoint. Use a new labeled sample to estimate
performance on future texts.

`confidence.svg` compares confidence with accuracy. Replace
`--reliability confidence.svg` with `--review-chart queue.svg` for
precision and recall. Choose columns with `--text body --target tone`
if your headers differ from `text,label`. The output includes the saved
label order, input and model digests, empty rows, elapsed time and peak RAM.
Rows without a known feature still count.

In Rust, reuse the loaded predictor. The last argument lists review
percentages. Use `&[]` for ordinary evaluation, including multiclass.

```rust,ignore
use tabrivet::text::Predictor;
let model = Predictor::load("reviews.safetensors".as_ref())?;
let result = model.evaluate_csv(
    "examples/reviews/validation.csv".as_ref(), "text", "label", 128, &[25, 50, 100],
)?;
println!("Log loss ↓ {:.4}", result.scores.metrics.score());
```

The report scores the exact `f32` values from `text predict`. Training
compares unrounded logits, so a checkpoint's recorded loss can differ.
The model and [sparse encoder](features.md#train-directly-on-sparse-rows)
stay in memory; the CSV is read in batches of 1–1,024 documents.

## Ask three neighbors for a second opinion

Suppose the network gives **D** a 40% chance, but two of the three
closest training letters are D. Give each source half the vote:
`0.5 × 40% + 0.5 × 2/3 ≈ 53.33%`. Repeat for every class, then choose
the highest probability.

Use the [Letters model above](#shortlist-three-letters). Keep the
**training** labels in the index and query it with **validation** rows.

```sh
cargo tabrivet classify-neighbors runs/letters/best.safetensors examples/letters/validation.csv \
  --reference examples/letters/train.csv --neighbors 3 --weight 0.5 \
  --threads 4 --max-index-mib 5 --compare
```

| Seed 42 · 1,891 validation letters | Correct ↑ | Accuracy ↑ | Brier ↓ | Log loss ↓ |
| --- | ---: | ---: | ---: | ---: |
| Network | 1,823 | 96.40% | 0.05580 | 0.12241 |
| Closest label only | 1,838 | 97.20% | 0.05605 | Infinite |
| Network + three votes | 1,842 | 97.41% | 0.04052 | 0.08898 |

Higher accuracy means more correct guesses. Lower Brier score and log
loss mean better probabilities. The blend changed **32** guesses:
`helped` counts 23 mistakes fixed, `hurt` counts 4 correct answers lost,
and 5 switched between wrong answers. We explored several rules on these
same validation rows. Use a separate split to judge the final choice.

Try `--neighbors 1 --weight 1`. Copying just the closest label gave the
true letter zero probability **53** times. One such miss makes mean log
loss infinite: the JSON reports `log_loss: null` and `zero_support: 53`.
The blend computes loss in log space, so an extremely small network
probability can still contribute a finite loss.

### Search only when confidence is low

Add `--search-below 0.95` to the comparison. A top probability **below**
95% sends the row to the index. A value of 95% or more keeps the network’s
entire probability vector. This cutoff uses the original network scores.
Choose it on validation, since a confident network can still be wrong.

On the same letters, `searched` fell from **1,891 to 204**. The selective
rule fixed 20 errors and introduced 4. It saved 1,687 lookups at the cost
of three correct answers and higher log loss (0.10217 vs 0.08898).
The reference still occupies **4.55 MiB**. [Follow a handwritten
digit](digit-votes.md#follow-a-digit) to see why a vote can help or hurt.

In Rust, use `classifier.with_search_below(0.95)?`. A cutoff of zero
skips all lookups. Omit the cutoff to search even when the network
probability rounds to exactly one.

### When the reference has never seen a class

Suppose a site labeled A and B but never collected labels for C. The
network gives a query probabilities `[0.20, 0.30, 0.50]`. Its three nearest
neighbors vote A, A, B. With `--weight 0.6` the ordinary blend gives
`[0.48, 0.32, 0.20]`, so A wins.

Add `--preserve-unrepresented` to `classify-neighbors` to keep C at 0.50.
Only 0.50 remains for A and B. The votes redistribute 60% of that mass:
A gets `0.4 × 0.20 + 0.6 × 0.50 × 2/3 = 0.28`, B gets 0.22, and C wins.
The CLI then reports `reference_support: [true, true, false]` and
`represented_classes: 2`. Even a single C label anywhere in the index,
including outside the nearest three, restores the ordinary blend here.

The rule leaves unrepresented probabilities unchanged even at weight 1.
One represented class or zero mass among represented classes leaves the
whole distribution unchanged. For a filtered set of hits in Rust, pass
the **full** label list to `ReferenceSupport::new` and the filtered counts
to `blend`. All-zero counts return the network probabilities. A vote for
a class absent from the reference is an error. The classifier derives its
flags from the labels and accepts no separate mask.

```rust,ignore
use tabrivet::NeighborOptions;

let options = NeighborOptions { weight: 0.6, ..Default::default() };
let site = model.neighbor_classifier("site.csv".as_ref(), options)?
    .preserve_unrepresented();
let path = "site.safetensors".as_ref();
site.save_index(path)?;
let restored = model.load_neighbor_index(path, options)?;
assert_eq!(site.reference_support(), restored.reference_support());
```

Keep this file private: it contains training embeddings and labels.
The loader checks the model identity, dimensions, byte budget and checksum,
then rebuilds the class flags from the saved labels. The index keeps its
precision, support policy, confidence cutoff and any reference CSV digest.
Supply the query settings, including `k` and weight, when loading. Saved
indexes have a 256 MiB logical limit. The checksum detects accidental
damage; use a trusted source.

Check which classes **can occur** at a new site. Reserving probability
for an impossible outcome can make predictions worse. Keep the ordinary
default unless validation on held-out sites supports the change.

#### A held-out site check

On a synthetic three-class site, keeping C’s probability lowered log loss
when C went unlabeled. The network alone still did better (0.6704).
At another site where C could never occur, keeping its probability
**raised** loss. The ordinary rule remains the default.

| Reference / query | Vote rule | Log loss ↓ | AUC for A / B / C ↑ | Time ms | Peak MiB |
| --- | --- | ---: | --- | ---: | ---: |
| A B C / A B C | Ordinary | 0.7649 | .889 / .871 / .832 | 10.24 | 9.05 |
| A B C / A B C | Preserve | 0.7649 | .889 / .871 / .832 | 8.08 | 9.03 |
| A B / A B C | Ordinary | 0.9140 | .879 / .863 / .865 | 7.57 | 9.11 |
| A B / A B C | Preserve | 0.7002 | .895 / .884 / .865 | 6.23 | 8.95 |
| A B / A B | Ordinary | 0.5632 | .895 / .895 / — | 7.56 | 8.95 |
| A B / A B | Preserve | 0.8131 | .882 / .875 / — | 6.09 | 8.95 |

Run `python3 benchmarks/neighbor_support.py` after building the release
CLI. Eight sites supply training rows, a ninth selects the model, and a
tenth supplies 256 references per class. The first four rows above use
the same 1,536 queries from site 11. We removed just the C references
for the second pair. Site 12 has 768 A and 768 B queries, so C’s AUC is
undefined. With complete coverage the two prediction CSVs matched byte
for byte.

These are medians from five alternating pairs after one warm-up pair on
a busy Apple M5 Pro. Each process loaded the model, indexed the reference
and compared all queries using exact cosine, one thread, batches of 256,
three neighbors and weight 0.6. Even the identical complete-coverage
calculations ranged from 7.96 to 15.82 ms. The timings do not establish
a speed advantage.

### Save predictions or reuse the index

Replace `--compare` with `-o runs/letters/blended.csv` to write the
winning class and every class probability. Input labels are optional.
The same command works for binary classifiers. `--weight 0` keeps the
network’s answer; `--weight 1` uses only the votes by default. Each selected row
votes once, regardless of distance. The search takes at most the number
of rows available. Earlier training rows break [cosine ties](embeddings.md#find-similar-rows);
smaller class IDs break tied vote probabilities.

For repeated requests, build the index once in Rust:

```rust,ignore
use tabrivet::NeighborOptions;

let options = NeighborOptions { search_threads: Some(4), ..Default::default() };
let classifier = model.neighbor_classifier("examples/letters/train.csv".as_ref(), options)?;
let scores = classifier.compare_csv("examples/letters/validation.csv".as_ref())?;
println!("{} fixed, {} lost", scores.helped, scores.hurt);
let answers = classifier.predict_batch(&rows)?;
```

`classifier.with_rule(5, 0.25)?` reuses the index. Already have
[dense or sparse features](predict.md#score-sparse-inputs-on-cpu)?
Use `model.neighbor_classifier_from_embeddings(train_z, labels, options)`
and `classifier.predict_embeddings(&query_z)`. Keep one `u8` label per
training vector and the original embedding magnitudes for the output layer.

The default index uses `4 × width + 9` bytes per row: float32 coordinates,
a float64 length and one byte for the class. That’s **4,769,448 bytes**
for Letters. `--max-index-mib` limits this storage; `peak_rss_mib`
also includes the network, workers, batches and spare capacity.
Record `model_content_sha256` and `reference_sha256` with your results.
`--compare` rejects a byte-identical reference file, but you still need
to check for overlapping records.

For a smaller index, rerun the comparison with `--index-precision int8
--max-index-mib 2`. At width 96, the labeled Letters index needs
**1,274,280 bytes** (`width + 9` per row). Only the
[cosine search](embeddings.md#pack-a-smaller-index) uses rounded vectors.
The network probabilities and the 95% routing decision use the original
embeddings. A different neighbor can still
[change the final class](compact-index.md#when-two-letters-swap).

```rust,ignore
let votes = model.neighbor_classifier_with_precision(
    "examples/letters/train.csv".as_ref(), options, tabrivet::IndexPrecision::Int8,
)?;
println!("{} bytes", votes.index_bytes());
```

For in-memory training vectors the corresponding method is
`neighbor_classifier_from_embeddings_with_precision`.

## Check the order of binary scores

```sh
tabrivet train examples/iris/binary.toml --run runs/virginica
tabrivet evaluate runs/virginica/best.safetensors examples/iris/test.csv --detailed
```

Here, class 1 means virginica. On the 30 test rows, ROC AUC and average
precision both reached 1.0, yet the model still made two mistakes. All
positives ranked above all negatives, but two negatives also scored above
the 0.5 probability boundary. To set a different boundary, [compare the
cost of misses and false alarms](decisions.md) before scoring the test set.

| Field ↑ · higher is better | What it measures | When it is `null` |
| --- | --- | --- |
| `roc_auc` | Fraction of positive–negative pairs in the right order. A tie gets half credit. | Either class is absent |
| `average_precision` | Precision at each distinct score, weighted by the increase in recall | No positive rows |

Both fields are `null` for multiclass models. A single tabular network
ranks raw logits with `evaluate`. A [shared ensemble](groups.md#two-missed-flowers)
or [independent ensemble](ensemble-review.md) ranks the class-1 probability
after averaging in `f64`. Even with just one `--model`, `ensemble` ranks
decoded probabilities for these curves. Text evaluation
ranks the exported class-1 probabilities. Ties enter the calculation together.

## How many rows can you review?

Try [one message in ten](spam.md#choose-a-review-budget) or compare a
fixed budget with [a cutoff on later calls](bank.md#freeze-the-score-cutoff).

Suppose you can check **10%** of a batch by hand. Which matters more:
finding most positives, or spending few places on false alarms? Try
several queue sizes on one labeled file:

```sh
tabrivet evaluate runs/virginica/best.safetensors examples/iris/test.csv \
  --review-percent 5,10,20,50,100 --review-chart runs/virginica/review.svg
```

Look under `review.budgets`. A **10%** budget on 30 flowers gives
**3 places**. The model puts three virginicas first. Precision is
**3/3 = 100%**, recall is **3/10 = 30%**, and lift is **3×** the
positive rate of 10/30. All three metrics are **higher is better ↑**
when comparing models at the same budget.

| Field | How to read it |
| --- | --- |
| `reviewed` | Total rows × percent ÷ 100, rounded down. A small percentage can leave zero places. |
| `expected_positives` | Class-1 rows found among the highest scores, averaging over tied orders. |
| `min_positives`, `max_positives` | The possible range if a tie crosses the boundary. |
| `precision` | Expected positives divided by places. `null` with no places. |
| `recall` | Expected positives divided by all class-1 rows. `null` with no positives. |
| `lift` | Precision divided by the positive rate on these rows. `null` with no places or no positives. |

**What if two rows tie for the last place?** If one is positive,
either zero or one more hit is possible. With a fair draw you expect
half a hit. `tie` gives the group size, positives and places taken.
The calculation uses counts, so rerunning it never draws a different
sample. It evaluates a queue, without assigning a decision to any row.

Use increasing whole percentages from 1 through 100. With just
`--review-chart FILE.svg`, the budgets are 1, 5, 10, 20, 50 and 100%.
Omit `--review-chart` for JSON alone. One pass and one
score sort cover every budget, ROC AUC and average precision.
[Temporary files](groups.md#when-does-a-report-need-disk) let the sort
handle larger inputs. [Temperature scaling](#adjust-the-probabilities)
keeps the original queue. It ranks the raw logit for one network or
the unadjusted class-1 probability for shared members.

```rust
let report = model.classification_report_with_review(
    "validation.csv".as_ref(), 512, &[5, 10, 20],
)?;
let review = report.review.unwrap();
println!("{}", review.table()?);
review.save_svg("review.svg".as_ref())?;
```

## Can you trust the probabilities?

Look at `confidence_bins`. For each row the highest probability is the
model’s confidence. In the binary run, 24 flowers had at least 90%
confidence. Their mean confidence was 98.6% and all 24 were correct.
Small bins are noisy; use more data before drawing conclusions.

- `expected_calibration_error` averages the absolute gap between confidence
  and accuracy across ten equal-width bands, weighted by row count. Only
  occupied bands appear. The final band includes 1.0.
- `brier_score` is the mean squared error of the class 1 probability.
  For multiclass it sums the squared errors of all probabilities per row
  before averaging. Lower is better for both metrics.

### Calibration of class 1

Call `ClassificationScores::new(2)?.with_positive_reliability()?` or use
`classification_report_with_options` with `positive_reliability: true`.
`report.positive_reliability` compares the mean evaluated probability of
class 1 with the event rate, including rows where class 0 won. Its `svg()`
plots occupied bins. Intervals include their left edge and exclude their
right edge, except that the last includes 1. A library using right-closed
bins can put boundary scores in a different bin.

With probabilities `[.25, .25, .75, .75]` and labels `[1, 0, 1, 1]`,
the winning confidence matches accuracy at 75%. Class 1 occurs in 50%
and 100% of the two probability bins, giving class-1 ECE of 25%.

## Plot reliability

If a classifier says “85% sure” a hundred times, how many answers
does it get right? Use the [Letters model](#shortlist-three-letters)
or substitute your classifier and a labeled CSV:

```sh
cargo tabrivet evaluate runs/letters/best.safetensors examples/letters/test.csv \
  --reliability runs/letters/before.svg
```

<figure class="tr-heatmap">
<a href="assets/letters-reliability.svg"><img src="assets/letters-reliability.svg" width="664" height="622" loading="lazy" alt="Seven occupied confidence bands on 3,010 test letters. In the 80% to under 90% band, the model averaged 85.33% confidence but was correct only 73.33% of the time. Overall calibration error was 1.356 percentage points."></a>
<figcaption>Letters · seed 42 · original probabilities. Open the SVG for the full-size chart and a text description of each band.</figcaption>
</figure>

1. **Pick a band.** There were 105 first guesses from 80% up to, but
   excluding, 90% confidence. Only 77 were correct.
2. **Compare the markers.** The circle (mean confidence) is to the right
   of the diamond (accuracy). The model was **overconfident** by 11.99
   percentage points. Gaps use the unrounded rates.
3. **Check the count.** The 90–100% band contains 2,748 letters, so
   even its small gap carries more weight in the overall error than a
   large gap on six letters. [See what changes after scaling](confidence.md#does-85-confidence-mean-85-correct).

`--reliability` writes a **new** SVG and prints the same JSON as
`--detailed` in one pass. It works for binary and multiclass models,
including [temperature-adjusted probabilities](#adjust-the-probabilities).
Run threshold, conformal and ranking evaluations separately. See
[measured time and peak RAM](confidence.md#what-does-saving-a-diagram-cost).

In Rust, use the same report for a terminal table and a chart:

```rust,ignore
let report = model.classification_report("examples/letters/test.csv".as_ref(), 256)?;
print!("{}", report.reliability_table()?);
report.save_reliability("bands.svg".as_ref())?;
```

`>99.99%` means very confident, short of certainty. A gap below the
display precision reads `<0.01 pt`. Try [lessons 1 and 14](notebooks.md)
to compare the table with an inline chart.

## Adjust the probabilities

If a model makes **confident mistakes**, try temperature scaling on a
separate labeled CSV. The network stays frozen. A single number **T**
adjusts the probabilities of every class, keeping their order and ties.
For example, at **T = 2**, a binary prediction of 90% becomes 75%: the
odds change from 9:1 to 3:1. At **T = 1**, nothing changes.

[Try a temperature on the misread U](confidence.md#try-a-temperature)
or run `cargo notebooks confidence` to compare the same 3,010 test
letters before and after scaling.

Use the model from [Shortlist three letters](#shortlist-three-letters)
and [save the original diagram](#plot-reliability). Validation chose
the epoch. Fit T on **calibration** rows, then compare `before.svg`
and `after.svg` on the same **test** rows.

```sh
cargo tabrivet temperature runs/letters/best.safetensors examples/letters/calibration.csv -o runs/letters/temperature.json
cargo tabrivet evaluate runs/letters/best.safetensors examples/letters/test.csv --temperature runs/letters/temperature.json --reliability runs/letters/after.svg
cargo tabrivet predict runs/letters/best.safetensors examples/letters/test.csv --top-k 3 --temperature runs/letters/temperature.json -o runs/letters/adjusted.csv
```

- **T > 1** spreads probability across more classes. **T < 1** concentrates
  it on the leading classes. The fit minimizes **log loss ↓** on calibration
  rows over `0.25 ≤ T ≤ 4`. It requires at least two different labels.
- Check **test log loss ↓**, **Brier score ↓** and **calibration error ↓**.
  They can move in different directions. Accuracy and top-k hits stay
  the same for the same model scores. The fit’s own before/after values describe
  only the calibration rows.
- Use **one** saved adjustment per command. For different binary actions,
  use an [alert threshold](decisions.md). For a set of plausible labels
  at a target coverage, use [class sets](calibration.md#predict-a-set-of-classes).

In Rust, call `model.fit_temperature(path, 512)?` to get a `Temperature`
and a fit summary. Save it with `temperature.save(path)?`. For later use:

```rust,ignore
use tabrivet::{Backend, Predictor, Temperature};

fn main() -> anyhow::Result<()> {
    let model = Predictor::load("runs/letters/best.safetensors".as_ref(), Backend::Cpu)?;
    let t = Temperature::load("runs/letters/temperature.json".as_ref())?;
    let scaled = model.temperature_scaled(&t)?;
    let test = "examples/letters/test.csv".as_ref();
    let report = scaled.classification_report(test, 512)?;
    println!("T = {:.3}, test log loss = {:.4}", t.value(), report.metrics.score());
    report.save_reliability("runs/letters/scaled.svg".as_ref())?;
    Ok(())
}
```

The JSON has a checksum and identifies the exact model and calibration
file. Evaluation rejects a byte-for-byte copy of that file. When a
checkpoint records training and validation hashes, fitting also rejects
copies of those files. `best.safetensors` may lack those hashes. Keep
splits separate yourself: a hash cannot detect partial overlap or reordered
rows.

The fitter reads the CSV once and caches the scores. For one network,
each row takes 5 bytes for binary classification or `1 + 4 × classes`
bytes for multiclass. For a shared classifier it takes `1 + 8 × classes`
bytes (17 for binary). Above 8 MiB the cache moves to a temporary file. Check
`fit.spill_bytes`, `elapsed_seconds` and `peak_rss_mib` in the output.

### Adjust a shared classifier

Suppose three members give class 1 probabilities of 60%, 90% and 90%.
Their mean is **80%**. At **T = 2** the odds change from 4:1 to 2:1,
so the model serves **66.67%**. TabRivet fits one temperature **after**
[averaging](ensemble.md#what-is-shared). For each class it raises the
mean probability to `1/T` and divides by the sum across all classes,
even when requesting just the first two. A zero stays zero.

Try it on [Banknote Authentication](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/README.md#four-way-calibration-splits)
with the native CPU build. The [recipe](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/banknote/shared.yaml)
trains on 829 notes and selects the epoch on 151 more. The
[Rust example](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/shared_temperature.rs)
fits T on another 189, saves `temperature.json`, reloads it, then checks
decisions and a 10% review queue on all 203 test notes.

```sh
cargo tabrivet train examples/banknote/shared.yaml --run runs/notes
cargo run --locked --no-default-features --example shared_temperature -- runs/notes
cargo tabrivet evaluate runs/notes/best.safetensors examples/banknote/test.csv --temperature runs/notes/temperature.json --review-percent 10 --reliability runs/notes/after.svg
```

In a native CPU run with seed 42, **T = 0.25** sharpened the scores.
Test log loss ↓ fell from **0.002293** to **0.00000274**. The model
already classified all 203 notes correctly. Its first 20 review places
still contained 20 of the 91 class-1 notes. On a harder dataset, sharpening
a wrong prediction can be expensive. [Try it on a 5 misread as a 9](shared-temperature.md#try-the-same-guess-twice)
and compare the penalty with a correct guess.
The same example [checks a shortlist against the full distribution](shared-scratch.md#check-the-answers-in-rust)
for raw rows and encoded sparse inputs.

To fit from the CLI instead of the example, use `cargo tabrivet temperature runs/notes/best.safetensors examples/banknote/calibration.csv -o runs/notes/temperature.json`.
Use a new output path. The JSON records version 2 for shared probabilities
and version 1 for single-network logits.

The fit ignores labels with zero probability when finding T: no
temperature can recover them. Reported log loss counts them using the
same `1e-15` floor as other shared predictions. If the adjustment fails
to lower calibration log loss, the model keeps **T = 1**. Compare the
test scores before deciding whether to serve the adjustment.

## Use the report in Rust

```rust,ignore
use tabrivet::{Backend, Predictor};

fn main() -> anyhow::Result<()> {
    let model = Predictor::load("runs/flowers/best.safetensors".as_ref(), Backend::Cpu)?;
    let report = model.classification_report("examples/iris/test.csv".as_ref(), 256)?;
    for c in &report.per_class {
        println!("class {}: {} rows, F1 {:.3}", c.class, c.support, c.f1);
    }
    Ok(())
}
```

Call `report.reliability_svg()?` for an SVG string or
`report.save_reliability(path)?` for a new file. Both also work with
reports built from external logits via `ClassificationScores`.

The report reads the CSV once. Binary ranking uses an 8 MiB score buffer.
It holds **1,048,576 rows**, or **524,288** when grouping `f64`
probabilities. [Check temporary disk space](groups.md#when-does-a-report-need-disk)
for larger files. Standard `evaluate` and training use the smaller
summary without sorting; validation still selects the lowest log loss.

## Several binary outcomes per row

Suppose a sensor may have failed by week 2, 5 or 9. A sensor still
working when observation ends at week 4 has a known week-2 outcome and
two unknown outcomes. Use `multi-binary` to give the three predictions a
shared network and a separate sigmoid each. For example:

```csv
sensor,x,w2,w5,w9,m2,m5,m9
a,2.6,1,1,1,1,1,1
b,1.4,0,?,?,1,0,0
c,0.8,0,0,0,1,1,1
d,2.1,0,0,1,1,1,1
```

Split by sensor once, keeping all outcomes together. For example, on a
larger table with repeated measurements, the Rust API can write one pair
of files for all three targets:

```rust,ignore
use tabrivet::data::CsvFolds;
let folds = CsvFolds::from_csv("sensors.csv".as_ref(), "sensor", 5, 42)?;
folds.write(0, "split".as_ref())?;
```

Check class support on the actual split. Save this as `split/sensors.yaml`
beside `train.csv` and `validation.csv`:

```yaml
version: 1
data: {train: train.csv, validation: validation.csv}
schema: {task: binary, target: w5, features: [x]}
targets:
  - {name: w9, mask: m9, weight: 0.25}
  - {name: w5, mask: m5}
  - {name: w2, mask: m2}
training: {epochs: 4, batch_size: 7, selection_metric: roc_auc}
```

```sh
cargo tabrivet multi-binary train split/sensors.yaml -o sensors.safetensors
cargo tabrivet multi-binary evaluate sensors.safetensors split/validation.csv
cargo tabrivet multi-binary predict sensors.safetensors split/validation.csv -o risks.csv
```

`risks.csv` has `p_w9,p_w5,p_w2` in declaration order. Prediction needs
only the feature columns. These probabilities can cross: three independent
logits impose no monotonicity over time. For cumulative risks that must
increase, use an estimator with that constraint.

The Rust entry points are `tabrivet::data::multi_binary::{Recipe, train, Predictor}`.
`schema.target` names the primary outcome. By default its validation log loss, or
`1 − roc_auc` above, determines the selected epoch using `patience` and
`min_delta`. The report gives each target's observed and positive counts,
unweighted metrics and exact ROC AUC at that epoch. Missing validation
support gives `null` metrics for an auxiliary outcome and an error for
the primary. A single class gives `null` AUC and prevents AUC selection.
Allow up to one 8 MiB ranking buffer per target before temporary disk use.
If the outputs are ordered thresholds of the same quantity, you can
[select by error in the decoded mean](#select-by-the-decoded-mean).

### Which cells contribute?

- Declare 1–16 distinct targets. Label, mask, input and row-weight column
  names must be disjoint. A mask of `0` skips the label before parsing;
  `1` requires `0` or `1`. Omit `mask` for a fully observed target.
- Multiply `training.weight_column` values by each target's `weight`
  (both default to one). Divide the sum of weighted binary cross-entropies
  by the sum of those same weights across observed cells of the **whole
  minibatch**, including all workers. A row with only auxiliary labels
  still trains the shared layers. A row with no labels contributes only
  to training feature statistics. Zero total weight skips the entire update,
  including weight decay and the learning-rate schedule.
- Weights must be finite and nonnegative. The primary weight must be
  positive. Each positive-weight target needs both classes on observed,
  positive-weight training rows. A zero-weight auxiliary output receives
  no data gradient; its probability is untrained. Label and mask columns
  never enter feature statistics.

Training uses the native CPU build with one trunk and no class weights or
label smoothing. With `-o`, the command writes one selected SafeTensors
model at completion. It stores the fitted inputs, target names, masks,
weights, order, primary target, selection metric and epoch. The ordinary
`train` and `predict` commands continue to use their existing model format.

For a reproducible cost comparison, build `cargo build --release --locked
--bin tabrivet` and run `python3 benchmarks/multi_binary.py`. The script
holds out entire sensors, compares three sequential single-target fits
to a shared fit and checks the selected losses against the exported CSVs.

### Resume a masked fit

Choose `--run` for periodic recovery. Start in a new directory. This
example pauses after two batches, then continues in a second process:

```sh
cargo tabrivet multi-binary train split/sensors.yaml --run runs/sensors --max-batches 2
cargo tabrivet multi-binary train split/sensors.yaml --run runs/sensors --resume
cargo tabrivet multi-binary predict runs/sensors/best.safetensors split/validation.csv -o resumed.csv
```

`--max-batches` counts additional **physical batches** in this invocation.
If the second batch has no observed cells with positive weight, the report
shows `steps: 1` and `skipped_batches: 1`. The next batch is still the
third. Ctrl+C during training also requests a pause at a batch boundary.
At the end of an epoch, validation runs before the pause. A finished or
early-stopped fit keeps its final status.

Set `training.checkpoint_steps` to the number of optimizer updates between
saves (default 1,000; zero disables this interval). `checkpoint_epochs`
saves every N completed epochs (default 1). A pause or stop always saves.
The Rust API is `tabrivet::data::multi_binary::train_run` with `RunOptions`.
Use `@run/sensors` for a [separate drive](config.md#keep-runs-on-a-separate-drive).

Keep the run directory together and both source files immutable. Supply the
same recipe on resume. TabRivet refits preprocessing, checks both file
hashes and compares settings, masks, target order and objective weights
with `multi-binary.json`. It reconstructs the shuffled block from the seed,
epoch, starting record and consumed prefix. Reading through earlier blocks
again verifies the CSV without repeating their optimizer updates.

`latest.safetensors` contains the current network, both AdamW moments,
physical position, stopping state and any selected weights. If it
is missing or damaged, a successful fallback to `previous.safetensors`
sets `recovered_previous: true`. Work after the recovered boundary is
repeated. A successful pause or finish after validation exports the
selected `best.safetensors` for prediction. Before the first validation,
`best_model` is `null`. If export was interrupted, run `--resume` again;
even a completed fit can recreate the selected file.

## From ordered thresholds to class probabilities

Suppose a parcel weighs **0, 1, 3 or 7** units. Predict the chance that
it weighs more than 0, more than 1 and more than 3, in that order.
A parcel over 3 must also be over 1. Independent binary predictions can
break that rule. Subtracting 0.8 from 0.2 would assign a probability of
−0.6 to weight 3.

| Weights | P(>0), P(>1), P(>3) | Masses at 0, 1, 3, 7 | Mean |
| --- | --- | --- | ---: |
| Raw scores | 0.9, 0.2, 0.8 | 0.1, 0.7, −0.6, 0.8 | 4.5 |
| Equal | 0.9, 0.5, 0.5 | 0.1, 0.4, 0, 0.5 | 3.9 |
| Level gaps (1, 2, 4) | 0.9, 0.6, 0.6 | 0.1, 0.3, 0, 0.6 | 4.5 |

`tabrivet::ordinal` pools adjacent violations until the probabilities
are nonincreasing. Here the gap-weighted average is
`(2 × 0.2 + 4 × 0.8) / 6 = 0.6`. Subtract adjacent entries of
`[1, 0.9, 0.6, 0.6, 0]` to get the class masses. The mean equals the
lowest level plus the sum of each gap times its exceedance probability.
Pooling with those gaps preserves the sum, up to floating-point rounding.
The raw row’s 4.5 is only a formal sum because one mass is negative.

```rust
use tabrivet::ordinal::{Scale, Weighting};
let scale = Scale {
    exceedance_columns: vec!["p_gt0".into(), "p_gt1".into(), "p_gt3".into()],
    levels: vec![0., 1., 3., 7.],
    weighting: Weighting::Gaps,
};
// Pass the actual prediction CSV header to bind.
let decoder = scale.bind(&["p_gt0", "p_gt1", "p_gt3"])?;
let row = decoder.decode(&[0.9, 0.2, 0.8])?;
assert_eq!(row.raw[1], 0.2);
assert_eq!(row.masses[2], 0.);
assert!((row.mean - 4.5).abs() < 1e-12);
```

Save `Scale` as JSON alongside the model. Reload and bind it to the
exported columns before decoding. The order is strict and every event
means **greater than**. The levels must increase with finite positive gaps
and a finite total span. `decode` and `decode_batch` reject missing
scores, NaNs and values outside [0, 1]. Keep an incomplete row unscored.
Use `Weighting::Equal` when only rank matters. The standalone decoder
also accepts scores from other models; the shared binary trainer still
supports up to 16 outputs.

This projection enforces order. It cannot establish calibration or
unbiasedness. Fit any calibration inside the training folds and evaluate
on held-out labels. Keep unrelated binary outcomes independent.

### Select by the decoded mean

Suppose the deployed prediction is the expected parcel weight. A model
can detect almost every nonempty parcel and still misjudge its weight.
In a four-row [example](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/issues/42),
both epochs rank nonempty parcels perfectly. The two selection rules
choose different epochs:

| Epoch | First threshold log loss ↓ | RMSE of mean weight ↓ |
| --- | ---: | ---: |
| A | **0.01005034** | 4.10724969 |
| B | 0.10536052 | **0.35355339** |

Use a multi-binary recipe `heads.yaml` with targets `gt0`, `gt1`, `gt3`
in that order. Leave `training.selection_metric` at `task_default`.
Supply the following `scale.yaml` to select by **decoded RMSE**:

```yaml
reference: reading
scale:
  levels: [0, 1, 3, 7]
  exceedance_columns: [p_gt0, p_gt1, p_gt3]
  weighting: gaps
```

```sh
cargo tabrivet multi-binary train heads.yaml --decoded-rmse scale.yaml --run gauge --max-batches 2
cargo tabrivet multi-binary train heads.yaml --decoded-rmse scale.yaml --run gauge --resume
cargo tabrivet multi-binary evaluate gauge/best.safetensors valid.csv --decoded-rmse
cargo tabrivet multi-binary predict gauge/best.safetensors queries.csv -o probabilities.csv
```

`--decoded-rmse` also works with `train ... -o model.safetensors`.
Use `equal` or `gaps` as described above. The score names must match the
entire prediction header, including the `p_` prefixes. Keep all thresholds
in the same units and give each positive training weight. The monitor
leaves the masked binary objective and prediction CSV unchanged.

Add `reading` only to the validation CSV, alongside its features, binary
labels and masks. It must be separate from every input, target, mask and
weight. The reading can be between levels, for example `1.25`. Every
finite reading contributes one squared error after decoding, even when
a binary label is masked. Empty fields, `NA` and `null` count as missing
regardless of case. Other nonnumeric or nonfinite values and zero
coverage are errors. Only
the explicit reading supplies the reference. The trainer checks the
whole validation file each epoch, including which readings are missing.
Keep **outer test groups or future periods** separate for final evaluation.

`best_score` is the RMSE at `best_epoch`, in the reading's units. A
replacement must reduce RMSE by **more than** `min_delta`. A tie consumes
patience. `validation` lists the individual heads at the selected epoch.
`selection_metric.decoded_rmse` records the specification. For the most
recent completed epoch, `selection_metric.last` gives `observed`, `missing`
and `rmse`; `selection_metric.rejection` gives `worse`, `tie` or
`insufficient_decrease` if the earlier model stayed selected. Both are
`null` before validation, and a winning epoch has no rejection.

On resume, pass the same specification. The run and its checkpoints
bind the reference, score order, levels and weighting. Evaluation with
`--decoded-rmse` reads the specification from the selected model.
Prediction needs only features. In Rust use
`tabrivet::data::multi_binary::DecodedRmse` with `load`, `train` or
`train_run`, and `Predictor::decoded_rmse` or `evaluate_decoded` on reload.

### Cost per decoded row

One CPU thread on a shared Apple M5 Pro, Rust 1.100.1, release build.
Each process checks 65,536 synthetic rows against their original
gap-weighted means before timing seven passes. The table gives the median
and range across 21 passes in three fresh processes. Timing includes
validation of each score, pooling, output allocation and disposal.
It excludes header checks, model inference and file I/O.

| Thresholds | Median ns/row ↓ | Range |
| ---: | ---: | ---: |
| 4 | 99.7 | 80.3–108.0 |
| 16 | 330.7 | 263.5–353.2 |
| 64 | 1,287.5 | 1,195.6–1,314.0 |

```sh
cargo test --locked --no-default-features --test ordinal
cargo run --locked --release --no-default-features --example ordinal_cost
```

## Positive and unlabeled samples

`tabrivet::pu` provides a CPU loss and logit gradients for two independent
samples. `Source::Positive` must represent the positive class, and
`Source::Population` the entire population, including its positives. Supply
the population positive rate from the sampling design. The observed fraction
of certified rows in a batch is generally a different quantity.

Each worker pushes its logits and sources into `Sums::default()`. Merge the
sums in a fixed order, call `finish(prior)` once and send the returned `Risk`
to every worker. For logistic losses `L+ = softplus(−z)` and `L− = softplus(z)`,
the correction is `B = mean_population(L−) − prior × mean_positive(L−)`.
The reported loss adds `max(0, B)` to `prior × mean_positive(L+)`.
`Risk::gradient` includes the separate sample denominators. At zero the
correction contributes no gradient. Clipping each shard separately can
change both the value and the training direction.

Each logical minibatch needs both sources; individual workers can receive
just one. This [non-negative risk](https://arxiv.org/abs/1703.00593)
primitive leaves the ordinary binary trainer unchanged. It omits the paper's
separate corrective update. Use fully labeled examples for validation.
