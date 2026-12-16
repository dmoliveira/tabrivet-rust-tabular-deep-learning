# Can a movie review teach us about soup?

“This comedy **delights**” is a positive review. Now try “**Delightful**
soup.” A classifier that looks up whole words draws a blank. One that
also looks for familiar pieces of words gives it **94.01%** positive.

<img class="tr-cover" src="assets/reviews.webp" width="1200" height="400" alt="A film reel connects two bowls of soup, one smiling and one frowning.">

## Try a review

Switch from **Delightful soup** to **Disappointing soup**. What happens
to each bar? Turn off the adjective, leaving just **soup**. The buttons
also work with Tab and Space.

<div class="tr-response" data-reviews hidden role="region" aria-label="Edit a restaurant review and compare two models’ probabilities">
<template><!--
{{#include ../design/reviews.json}}
--></template>
</div>

Each number is the probability of **positive**, even when our label is
negative. Above 50% the model calls the review positive.

| Invented review | Our label | Words | Words + triples |
| --- | --- | ---: | ---: |
| Delightful soup | Positive | 50.37% | 94.01% |
| Disappointing soup | Negative | 50.37% | 3.14% |
| Excellent noodles | Positive | 82.11% | 97.12% |
| Terrible noodles | Negative | 17.42% | 1.46% |
| Slow service but excellent dumplings | Positive | 60.73% | 85.64% |
| Fast service but awful dumplings | Negative | 51.55% | 65.16% |

**Why are the soups tied?** Neither sentence contains a whole word from
training. Without any matches, the first model always returns its learned
starting probability, **50.37%**. The other model starts at **48.75%**.

It can also recognize three consecutive characters, called a **triple**.
`del`, `eli` and `lig` appear in both `delights` and `delightful`.
`disappointing` shares `app` with `disappoints`. The markers `^` and
`$` mean the start and end of a word. Each matching column switches on
once, however many times the letters occur.

Serving reviews as they arrive? [Score three in a row](messages.md#try-three-messages)
with one saved model and one Rust session.

## What tipped the balance?

Both models get **Fast service but awful dumplings** wrong. Remove
**Fast**. The probability falls to **25.26%** with words and **18.75%**
with triples. The training set praised a fast charger and a fast chase.
It never explained how to weigh service against food.

Now try **Slow service but excellent dumplings**. Only two whole words
match. Start from the complete review for each change:

| Remove | Words alone, after the edit | Effect of keeping the word |
| --- | ---: | ---: |
| `slow` | 82.11% | 60.73 − 82.11 = **−21.38 points** |
| `excellent` | 25.49% | 60.73 − 25.49 = **+35.24 points** |

The editor replays **80** combinations. Rust encoded each edited
sentence again and ran both saved models. This matters when a word
activates several columns. Removing just the `excellent` column leaves
its triples in place. Removing the word from the sentence removes any
triples that no other word supplies.

## Train both readers

```sh
cargo notebooks reviews
```

Open `dinner.svg` in the printed folder, or [work through lesson 30](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/reviews.ipynb)
cell by cell. In step 5, change `review` and rerun the cell. Try
repeating `awful`. Does it count twice?

The [46 sentences](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/tree/main/examples/reviews)
are invented. Each reader learns from **16 product** and **16 movie**
reviews, with eight positive and eight negative per topic. Four more
per topic choose the checkpoint. Both readers use logistic regression,
seed 42, AdaGrad with learning rate 0.10 and 12 shuffled passes. Each
keeps the earliest pass with the lowest validation log loss.

| Training features | Columns | Validation rows with a match | Best pass | Log loss ↓ |
| --- | ---: | ---: | ---: | ---: |
| Words | 84 | 6 / 8 | 12 | 0.431 |
| Words + triples | 433 | 8 / 8 | 12 | 0.256 |

Lower log loss means the model assigned more probability to the right
labels on average in log space. These eight reviews helped choose the
models. The six restaurant examples illustrate particular mistakes.
For a test on a separate site, [try 999 Yelp sentences](sentiment.md).

## Use your own sentences

Run from the checkout with new output paths:

```sh
cargo tabrivet text check examples/reviews/triples.yaml
cargo tabrivet text train examples/reviews/triples.yaml -o soup.safetensors
cargo tabrivet text inspect soup.safetensors
cargo tabrivet text predict soup.safetensors examples/reviews/new.csv -o soup.csv
cargo tabrivet text explain soup.safetensors examples/reviews/new.csv \
  --class positive -o columns.csv
```

In `soup.csv`, read `p_positive`. In `columns.csv`, compare the
original prediction with one **column** switched off. A `~` prefix
marks a triple. To remove a whole word, edit a copy of the input CSV
and predict again.

To see the raw class scores too, add `--with-embeddings` to
`text predict` and choose a new output file. [Compare the two scores
with the probabilities](text-pair.md#read-the-two-scores).

Here is the recipe. The CSV paths start beside the YAML file.

```yaml
{{#include ../examples/reviews/triples.yaml}}
```

Change `features` to `words` for the first reader. Increase `min_df`
to require matches in more training documents. The same setting applies
to [each word and each triple](features.md#recognize-part-of-a-new-word).
Use `text evaluate` for a [labeled file](classification.md#evaluate-labeled-text)
or [predict one document in Rust](predict.md#predict-one-document).
Add `--group-by focus` to [compare the four dish reviews with the two
that mention service](groups.md#six-reviews) in `grouped.csv`.
