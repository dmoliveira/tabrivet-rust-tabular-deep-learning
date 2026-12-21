# Can genres improve ratings for movies with no history?

The [24-factor model](scores.md) beat the scalar network overall but lost
to biases alone on the 36 ratings of unseen movies. Those 36 movies have
one test rating each, from just 15 users. Test a content fallback on a
larger, deliberately cold version of the **same known holdout**. Keep
the ordinary split as a separate check.

## Hold out whole movies

Start with the [MovieLens 100K split](protocol.md). Verify the archive,
the ordered CSVs and labels. Read only movie IDs and the 19 binary genre
flags in `ml-100k/u.item`, in `u.genre` order, including the `unknown`
flag. Require IDs 1–1,682 in order, one to six genres per movie and
2,893 assignments. No titles, dates, rating counts or test statistics.

For block `b`, **remove** every movie with original ID modulo 5 equal to
`b` from both fit and validation. Score just those movies on `u1.test`.
Keep the original row order within each partition. Each of the 20,000
test ratings appears exactly once per seed. No held-out movie contributes
to the fit mean, ID maps, updates, genre estimates or checkpoint choice.

| Block | Fit | Validation | Test | Fit movies | Test movies |
|---|---:|---:|---:|---:|---:|
| 0 | 54,369 | 9,551 | 3,916 | 1,300 | 277 |
| 1 | 54,316 | 9,645 | 3,930 | 1,296 | 273 |
| 2 | 54,660 | 9,656 | 4,013 | 1,300 | 285 |
| 3 | 53,460 | 9,366 | 4,318 | 1,299 | 289 |
| 4 | 55,195 | 9,782 | 3,823 | 1,293 | 286 |

Fit each block separately for seeds **42, 7, 123**, in that order.
Use all 943 fit users, ascending fit-only ID maps, 24 factors and the
[original optimizer](protocol.md#inputs-and-fit). Keep the earliest
minimum validation RMSE over 40 epochs. No refit or search. Validation
movies outside the fit map receive the ordinary user-only prediction.

## Three predictions from each fit

1. **User only:** `base(u) = fit mean + user bias`. This is the existing
   factor model's prediction for an unknown item.
2. **Global genres:** for every fit rating compute `rating − base(u)`.
   For each active genre `g`, add this residual once to its sum and one
   to its count. Let `G(g)` be the mean, or zero if unsupported. Add the
   average of the movie's `G(g)` values to `base(u)`.
3. **Personal genres:** collect the same sums `S(u,g)` and counts `N(u,g)`
   by user and genre. Replace `G(g)` in the prediction with
   `(S(u,g) + 10 × G(g)) / (N(u,g) + 10)`. No observations for this user
   and genre means exactly `G(g)`. Empty tag lists use the base alone.

Use float64 without clipping. Test multi-genre averaging, absent users,
unsupported genres, repeated observations, invalid tags, overflow,
restoration and memory limits before measurement. Check every selected
validation score and every test prediction against an independent
reconstruction from fit rows and saved parameters (absolute tolerance
`1e-10`). Require exact probe bytes.

## Decision

Compute **pooled RMSE** over all 20,000 out-of-block predictions per seed,
then average across seeds. Personal genres must lower this mean and win
on at least two of three matching seeds **against each control**. Also
require lower three-seed mean RMSE in at least four of five blocks against
each. Ties are not wins. Report all block RMSEs, pooled MAE, equal-movie
mean squared error and counts of users whose MSE improved or worsened.
The blocks share training rows and the seeds reuse ratings.

Then repeat with the original 68,000 / 12,000 / 20,000 rows. Require all
three selected models and ordinary predictions to match the [published
records](ratings.json). Apply the fallback only to the 36 cold ratings.
Report their RMSE separately and require unchanged predictions on the
other 19,964. This small slice cannot override the blocked result. Keep
the fallback opt-in. No claim about exposure, new users or catalogue rank.

## Resource and timing checks

Run one Rust release process at a time under the [pass guard](../cycles/README.md#replay).
Keep the 2 MiB numeric factor-fit budget and a separate 512 KiB budget
for the genre table and its scratch counts, excluding input rows. Report
whole fit time, factor and genre construction time, saved sizes and worker
peaks. Use the first complete run; discard interrupted measurements.

On the five held-out blocks compare the user-only factor model and the
standalone personal genre table in separate serving processes, alternating
which goes first by block plus zero-based seed position (user first when
even). Use the first 64 test queries and [the original timing schedule](protocol.md#cost).
Retain all 512 singles and 128 batches per process, including zero ticks.
Use nearest ranks, reject unresolved p95, and report load plus first call,
warm p95 and peak RSS with ranges. These timings start with mapped inputs.
Keep IDs, models, raw clocks and individual predictions private.
