# Key concepts

Imagine a library choosing two books for each reader. One CSV row describes
one candidate book on one visit. You need a rule for comparing books and
a way to tell whether that rule improves.

## 1. Name the decision

| You need | Choose | Example output |
| --- | --- | --- |
| A number | `regression` | 4.2 days until return |
| An expected count | `poisson` | 12.7 loans per day |
| A percentile | `quantile` | 90th percentile: 12 days |
| The chance of one event | `binary` | 0.78 probability of a loan |
| One of several classes | `multiclass` | Fiction, with probabilities for all classes |
| An order within a group | `ranking` | Book C before A before B |

**Features** are facts available at decision time. The **target** is the
answer you learn from. The **group** names the candidates that compete.
For example, comparing books from different visits can teach the wrong
preference. Keep the visit ID out of the features.

## 2. Split before fitting

| Split | Job | What can go wrong |
| --- | --- | --- |
| Train | Learn weights, numeric scales and category IDs | Fitting a scale on all rows leaks future information. |
| Validation | Pick the best epoch and settings | Choosing by training error rewards memorization. |
| [Calibration](calibration.md) (optional) | Choose the interval radius or class cutoff | Reusing validation rows can make regions too narrow. |
| Test | Estimate performance once decisions are fixed | Trying alternatives on test turns it into validation. |

Keep related records together. For future outcomes, use a time split.
For new customers, split by customer. For ranking, split by whole query.
TabRivet checks exact file duplicates and shared ranking queries. You know
which other columns could reveal the answer.

## 3. Read the training log

- A **batch** is the data behind one weight update. An **epoch** is one
  pass over the training file.
- A **loss** measures the error used to adjust the network. The **learning
  rate** sets the step size. Lower it when updates become unstable.
- A **metric** scores predictions on separate rows. For example, RMSE
  measures error in the target’s units. Lower is better. [Read other metrics](metrics.md).
- **Early stopping** ends a run after several epochs without improvement.
  A checkpoint stores the optimizer and next input position. The smaller
  best model holds the weights selected on validation.

## 4. Choose what to serve

A **prediction** answers the question for one row. A **ranking** orders
several scored rows. An **embedding** is a vector learned before the final
prediction layer. Use it to find similar rows, then check whether people
actually prefer those results.

To suggest several labels for one row, use a [class shortlist](classification.md#shortlist-three-letters).
To compare many rows for one visitor, use a [ranker](ranking.md).

Start with the [dataset recipes](recipes.md) or [configure a new table](config.md).
