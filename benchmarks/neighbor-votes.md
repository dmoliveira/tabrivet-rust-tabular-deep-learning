# Fixed evaluation plan · neighbor votes

The Letters validation split helped us pick a rule. Does it also help
on digits from writers the network has never seen? This plan fixes the
comparison before scoring the Digits test set.

| | Letters · exploratory | Digits · held out by writer |
| --- | ---: | ---: |
| Training rows and only source of votes | 12,136 | 3,054 |
| Validation rows for early stopping | 1,891 | 769 |
| Report on | 1,891 validation letters | 1,797 test digits |
| Classes | 26 | 10 |

1. Use the checked-in [Letters](../examples/letters/classifier.yaml)
   and [Digits](../examples/digits/classifier.yaml) recipes. Vary only
   the seed: 42, 7, 123. Use the best validation log loss in each fit.
   Do not refit on validation or choose a seed by test score.
2. Compare the network against an equal mixture of its probabilities
   and the class frequencies of the three closest training embeddings.
   Use exact cosine, with earlier rows first on ties. Also compare the
   same mixture **only when the network’s highest probability is strictly
   below 0.95**. Otherwise keep the original probabilities. Do not tune
   the rules on Digits.
3. The primary comparison is mean **natural log loss ↓** across the
   three paired seeds, full mixture versus network on Digits. Report
   the selective rule too. Show every seed, **Brier score ↓** (mean
   sum of squared errors over the classes), **accuracy ↑**, lookups,
   correct answers gained and lost, and changes between wrong answers.
   Scores describe these rows; three fits are not three independent
   samples of writers.
4. Include an XGBoost 3.4.1 CPU `gbtree` reference on the same fitted
   feature matrices, labels, seeds and splits. Use the repository
   [worker](native/trees.rs): histogram trees, `multi:softprob`, learning
   rate 0.05, at most 2,000 rounds, patience 50 on validation log loss.
   Report its quality separately. It has a different fit budget.
5. Time seed 42 for the three neural prediction paths in fresh release
   processes. Fix four CPU threads and 512-row batches. Exclude one
   warm-up per path. Run each of the six possible orders once. Record
   model load, index build, CSV prediction including writing probabilities,
   process wall time and peak resident bytes. Report medians and paired
   differences; check identical ordered results for every repetition of
   a method. A missing memory reading stays unavailable.

See [data preparation and licensing](../examples/README.md#handwritten-digits).
