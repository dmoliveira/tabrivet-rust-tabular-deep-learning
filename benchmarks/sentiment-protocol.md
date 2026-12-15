# Sentiment transfer · protocol before fitting

15 December 2026 (Sydney). Can a classifier trained on product and movie
reviews recognize the tone of restaurant reviews? Do parts of words help
when the subject changes?

Source: Dimitrios Kotzias (2015), [UCI Sentiment Labelled Sentences](https://doi.org/10.24432/C57604),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See also
Kotzias, Denil, de Freitas and Smyth, *From Group to Individual Labels
Using Deep Features*, KDD 2015. The authors selected 500 positive and 500
negative sentences from each site, avoiding neutral sentiment. This is
not the natural proportion of positive reviews.

## Split before learning words

Use the original ZIP, SHA-256
`afc26626d710899948693e1a61405dce197f57ffa719fa1130d346b4cc095343`.
Read the final tab of each physical line as the label separator. Preserve
text and order, Amazon before IMDb. Map `0` and `1` to `negative` and
`positive`. Neither the site nor the label is an input feature.

1. Lowercase the entire sentence, take Unicode alphanumeric runs, sort
   and deduplicate them and join with one ASCII space. This is its bag
   identity, even if some of the words will be unknown to the model.
2. Hash each **source** bag with SHA-256. Interpret the first eight bytes
   as a big-endian unsigned integer modulo five. Residue 0 goes to
   validation, 1 to the source test, 2–4 to training. Keep duplicate
   examples together and give each sentence one vote. The 1,227 training
   and 412 validation rows leave 361 for the source test.
3. **Target test**: retain Yelp except for bags matching any source bag,
   including source test. Keep within-Yelp copies. The source domains
   are the only ones used to fit, compare or select. Do not read source
   test labels or open the Yelp member before finishing validation.

## Six fixed designs

* Words: one binary column for each word in at least two training rows.
* Words + triples: include the same words plus three-character windows
  within each word, after adding `^` and `$` at its boundaries. Count
  Unicode scalar values, not bytes. Prefix each triple with `~` to keep
  it distinct from whole words. Apply the same document-frequency rule
  independently to every feature, including triples of rare words.
  Sort the retained features by Rust string order. Keep empty rows.
* For each encoding: multinomial logistic regression, a single ReLU
  layer of width 32, and optional official XGBoost 3.4.1. The Rust models
  use 12 shuffled epochs of online AdaGrad, initial accumulator 0.01,
  rates 0.10 and 0.03 respectively. Use ReLU initialization fan-in 9
  for words and 48 with triples. Keep the earliest lowest validation
  log loss from logits. XGBoost uses CPU `hist`, `gbtree`, binary
  logistic, depth 6, eta 0.2, no subsampling, at most 200 rounds and
  patience 25 on validation log loss. Absent entries are missing for
  trees, zero for the Rust models. One CPU thread per fit.
* Ordered seeds 42, 7, 123. Lowest mean **validation log loss ↓** on
  reloaded predictions selects the design. Break ties by encoding
  (words first), then model order above. Use seed 42 for a single model.
  Freeze all designs and score both test splits once, with no further
  training or cross-seed averaging of probabilities. Compare also with
  the analytic training prior.

## Report separately for familiar sites and the new site

Primary metric: mean sentence log loss in nats, averaged over seed scores.
Use saved f32 probabilities widened to f64, true-class floor `1e-15`,
negative class first on ties. Also report accuracy ↑ and macro F1 ↑
(zero for an empty denominator), label counts and vocabulary coverage.
Compare triples minus words **within** each model and split. Compute
descriptive paired 95% intervals for loss differences using 20,000
whole-bag bootstrap draws, keeping all seeds together. These are not
intervals over new websites or over independent reviewers.

Record logical CSR and dense bytes, model sizes, wall time and peak
resident bytes in fresh processes. Document the timing boundaries.
Keep input texts and fitted models local; publish anonymous numeric
forecasts and counts with enough information for offline replay.
