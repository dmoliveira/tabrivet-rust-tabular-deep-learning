# Classification and alerts

[Atlas](atlas.md) · [Numeric targets](atlas-numbers.md) · [Ranking](atlas-ranking.md)

**Log loss ↓** rewards probability on the true class. The reference gives
everyone the **training class proportions**. **Accuracy ↑** is the fraction
of correct first guesses. **Macro F1 ↑** gives each class equal weight. Missing counts
are raw input cells. Times and RAM cover [one fresh process per fit](atlas.md#how-long-did-training-take).

## Iris

One flower, four measurements. Sort by source-line hash within each
species, then split **30 / 10 / 10 per species**. The counts below are
for the three species. The binary question combines the first two as
“other” and keeps virginica as the positive class: 30 of 90 training
flowers and 10 of 30 in each later split.

{{#include ../design/atlas-records.md:iris}}

Both models got **28 of 30** test flowers right. One different guess
would move accuracy by 3.33 percentage points. The two tasks ask
different questions, so use each model’s own reference.
[Train the three-class model](quickstart.md).

## Wine

One wine sample, 13 chemical measurements, three cultivars. Sort source
lines by hash within each cultivar. In each group of five, assign three
to training, one to validation and one to test.

{{#include ../design/atlas-records.md:wine}}

All **34** test guesses were correct, but log loss was above zero: the
model still put some probability on other cultivars. Its [learned vectors](embeddings.md#export-row-vectors)
reflect cultivar labels, not taste preferences.

## Digits

One handwritten digit, represented by an 8 × 8 grid of ink counts.
Use 80 of 100 grid-hash buckets from the original development file for
training and 20 for validation. Keep the original **13 test writers**
apart from the 30 development writers.

{{#include ../design/atlas-records.md:digits}}

Accuracy fell from **98.57% to 95.66%** with new writers. Validation
tests new grids, but writers can recur. [Try three neighbor votes](digit-votes.md)
on the same classification task.

## Letters

One distorted capital letter, 16 shape measurements and 26 possible
labels. Hash the inputs into 60 training, 10 validation, 15 calibration
and 15 test buckets. Keep **2,963 calibration rows** out of this comparison.

{{#include ../design/atlas-records.md:letters}}

On test, accuracy and macro F1 are within 0.001 on a 0–1 scale. This
doesn’t imply equal error rates for every letter. Inspect the
[three guesses per row](classification.md#shortlist-three-letters)
or [calibrate probabilities separately](confidence.md).

## Phone activities

One 2.56-second window from a waist-worn phone. Summarize nine signals
with the mean, population SD, minimum and maximum. Split by person:
**17 train / 4 validation / 9 test**. Label order: walk, upstairs,
downstairs, sit, stand, lie down.

{{#include ../design/atlas-records.md:motion}}

The best validation loss came after just **one epoch**. That checkpoint
scored 81.44% accuracy on validation and 77.71% on test. Windows overlap by
half, so 2,947 test rows still represent just nine new people.
[Explore the mistakes by person](motion.md#follow-a-window).

## Spambase

One message, **57 measurements**: percentages of 48 words and six
characters, plus three summaries of capital letters. The **4,601**
messages have **4,207 distinct input vectors**. Hash the whole vector
before splitting so that identical measurements always stay together.
Keep repeated messages and all three pairs with conflicting labels.
Class 1 means spam.

{{#include ../design/atlas-records.md:spam}}

The classifier missed **28 of 354** test spam messages and flagged
**34 of 501** other messages. A different question: if you can read only
85 messages, which come first? All **85** highest scores belonged to spam.
That still leaves **269** spam messages outside the queue.
[Try a review budget](recipes.md#review-one-message-in-ten).

## Bank Marketing

One scheduled contact. Predict a term deposit subscription (class 1)
**before** the call. Preserve the order of all **41,188 contacts**.
Remove call duration, count only earlier calls and use three numbers
and eight categorical inputs. A customer may appear more than once.
The source uses `unknown` as an explicit category.

{{#include ../design/atlas-records.md:bank}}

The subscription rate rose from **4.81%** in training to **11.07%**
on validation and **30.83%** on test. The model guessed “no” on every
row of both later periods. It beat the training prior on log loss in
both, but missed **all 2,540 test subscriptions** at the default cutoff.
[Compare the guesses and the ranking](recipes.md#score-later-calls).

## Banknotes

One banknote with four image-derived measurements and a binary class.
Group identical inputs by hash. Use 60 / 10 / 15 / 15 buckets for train,
validation, calibration and test. The **189 calibration notes** stay aside.

{{#include ../design/atlas-records.md:banknote}}

Every validation and test top guess was correct, yet log loss differed
by more than an order of magnitude. A [calibrated set of labels](calibration.md#predict-a-set-of-classes)
uses a different rule and can even be empty.

## Machine failures

One synthetic machine observation. In source order, reserve 6,000 rows
for training, 1,500 for validation, **1,250 for choosing an alert threshold**
and 1,250 for test. The atlas uses the default cutoff and leaves the
threshold rows aside. The failure indicator is class 1.

{{#include ../design/atlas-records.md:maintenance}}

Always guessing “no failure” would score **98.08%** on test. The network
reached **98.32%**. It caught **6 of 24 failures**, missed 18 and raised
three false alarms. [Try a different cutoff](decisions.md). The
target describes a current failure, not an advance warning.

## MSNBC clicks

One visitor’s first five news requests predict the sixth section.
Keep the 246,859 visitors with enough requests. Hash original visitor
positions into 70 / 15 / 15 buckets. Repeated paths are allowed.

{{#include ../design/atlas-records.md:msnbc}}

Test accuracy was **68.29%**; macro F1 was **0.6385**. The data covers
one day. Check [visitors who switch sections](clicks.md#compare-the-same-visitors)
before using this result to judge discovery. On validation, even a
[smoothed one-click history](suffix.md) cut log loss from **2.53116**
for the class prior to **1.33350**.
