# Does a number need more than one slope?

16 December 2026 (Sydney), `3d7c29f`. Frozen after checking training
counts and distinct quantiles, before implementing the encoder or
fitting these designs. All three splits have appeared in previous
studies. This is a comparison on reused historical data.

**Primary:** can validation choose a piecewise representation of
frequency that lowers held-out Airfoil row RMSE ↓ relative to both
the original scalar and an equally wide scalar control? Repeat with
shell weight on Abalone and age on Bank Marketing. Test XGBoost on
the same fitted inputs. Evaluate each dataset and engine separately.

## Numeric encoding

Allow a map `schema.piecewise_bins` of numeric names to 2–64 intervals
each, at most 32 names and 1,024 requested intervals in total. Empty
is the default. Fit on **observed training values only** without
labels, sampling or weights. Include zero-weight rows as for the
existing normalization. Never refit on validation, test, warm start
or resume. Fit anew inside each training fold.

For `n` sorted float32 observations and `B` requested intervals, take
the `B+1` type-7 quantiles at `j/B`, including both extremes. Use exact
integer quotient and remainder of `(n−1) × j` divided by `B`. Between
neighbors use float64 linear interpolation; keep equal neighbors exact.
Merge repeated edges, including both signs of zero. For each remaining
adjacent pair `a < b`, emit `clamp((x−a)/(b−a), 0, 1)` in float64,
rounded to float32. A constant column emits a single zero. Missing
values zero the entire span and set one flag. Reject an entirely
missing training column. Retain the existing z-score for other inputs.
Emit all value spans in schema order, one missing flag per source,
then the usual categorical blocks.

Keep at most 1,048,576 32-bit keys across numerical features. Spill
larger columns to temporary files and select exact ranks with bounded
histograms. Report file payload separately from peak RSS. Keep raw
numbers in the training shuffle. Check sorted-reference equivalence
with forced spills, clipping, ties, extremes, missing values, mixed
hashes, CSR, ranking, feature effects, fold/subset selection, model
round-trips, malformed metadata and exact restart. Verify scalar
compatibility against the earlier CLI. Run native training, inference
only, CPU LibTorch and executable Lean checks.

## Inputs and recipes

Use the committed [UCI splits and attribution](../examples/README.md)
at `3d7c29f` (CC BY 4.0), preserving record order. No extra transforms.
Move the chosen number **last** among numeric inputs in every design.
All numeric inputs in this comparison are observed.

| Dataset | Train / validation / test rows | Numeric order | Other inputs | Target |
| --- | --- | --- | --- | --- |
| [Airfoil](../examples/README.md#airfoil-self-noise) | 887 / 307 / 309 | `angle_deg, chord_m, velocity_m_s, displacement_m, frequency_hz` | None | `scaled_spl_db` |
| [Abalone](../examples/README.md#four-way-calibration-splits) | 2,440 / 453 / 664 | `length, diameter, height, whole, shucked, viscera, shell` | `sex` | `rings` |
| [Bank](../examples/README.md#bank-marketing) | 24,712 / 8,238 / 8,238 | `prior_calls, previous, age` | `job, marital, education, default, housing, loan, contact, poutcome` | `subscribed` |

Airfoil keeps full frequency sweeps together (64 / 21 / 21). Abalone
keeps repeated inputs together and leaves 620 calibration rows unused.
Bank uses later contacts in source order, excluding call duration.
Use exact categorical vocabularies at frequency one, fitted only on
training. Check source digests, actual edge counts and matrix identity.

1. **Scalar**: standardize each number using its training population SD.
2. **Pad 5**, **Pad 9**: retain every scalar. Append two or four numeric
   columns containing only `0`, giving four or eight extra zero channels
   including their missing flags. This matches the corresponding ramp
   model's input width, parameter count, first-layer initialization and
   downstream random stream. The untouched values and categorical slots
   keep identical positions. The extra parameters receive no signal.
   This controls shape and initialization, not the number of active
   weights, use of clipping or conditioning of the optimization.
3. **Ramp 5**, **Ramp 9**: replace only the last number with its five
   or nine channels. The chosen training columns have distinct quantiles
   at both resolutions. Verify this before fitting.

## Fixed training and selection

Use release Rust workers on one CPU thread. Run datasets in table
order. Within each dataset use seeds **42, 7, 123**. At 42 and 123 use
Scalar, Pad 5, Ramp 5, Pad 9, Ramp 9 in order; reverse at 7. Run
TabRivet first, then XGBoost for that design, skipping pads for trees.
Keep separate processes, checkpoints and outputs. No ensembling.

| TabRivet | Hidden width / blocks | Batch / shuffle batches | Max epochs / patience |
| --- | --- | --- | --- |
| Airfoil | 32 / 2 | 32 / 32 | 200 / 25 |
| Abalone | 32 / 1 | 64 / 16 | 40 / 8 |
| Bank | 32 / 1 | 128 / 16 | 40 / 6 |

AdamW at 0.003, decay 0.01, no dropout, loss weights, learning-rate
schedule or clipping. Minimize squared error on standardized targets
or binary cross-entropy. Save the earliest strict validation minimum
of RMSE or log loss. For XGBoost 3.4.1 use the official library from
Rust, `gbtree`, CPU `hist`, `nthread=1`, eta 0.05, `boost_from_average=1`,
`reg:squarederror` or `binary:logistic`, remaining tree defaults. Use
the earliest minimum of `rmse` or `logloss` reported by the binding
over up to 2,000 rounds with patience 50. Use the same fitted float32
inputs and original-unit labels. Save the selected tree prefix.

Choose among **Scalar, Ramp 5, Ramp 9** in that tie order for each
dataset and engine using the arithmetic mean of the three validation
scores from exported predictions. Pads are diagnostics only. Write and
check all choices before any test export. Report every design, with
individual seeds and paired differences. Use seed 42 for serving.

## Quality and cost

- Primary score on both regression datasets: RMSE ↓, with MAE ↓.
  Use the source decimal dB readings for Airfoil exports and also report
  equal-sweep RMSE ↓ (square root of mean per-sweep MSE). Epoch selection
  uses float32 CSV targets. Bank: binary log loss ↓ in nats, average
  precision ↑ with whole ties, ROC AUC ↑ with half credit for ties and
  Brier score ↓. Average scores, never predictions.
- Recommend a ramp for predictive quality only if chosen on validation,
  mean test primary loss at least **1% lower** than Scalar and lower on
  all three seeds, with no worse mean MAE (Bank: no lower mean AP).
  For TabRivet also require lower mean primary loss than the corresponding
  pad. Keep scalar as the library default. Show failures and costs even
  when a feature helps quality.
- Save settings, input and matrix hashes, realized dimensions, parameter
  counts, validation histories, selected epochs/rounds, bundle bytes and
  prediction traces. Record fresh fit and export wall time ↓ and peak
  resident bytes through exit ↓ (also MiB, unavailable stays null).
  Native fits include CSV scanning, preparation and checkpoint I/O;
  tree fits start from prepared float32 inputs. Exclude compilation,
  independent checks and building the extra pad columns. Report training
  buffers, temporary spill bytes and process peak separately.
- Time one **encoded** validation row at a time, cycling through the
  entire split, for each engine and design at seed 42. Three fresh
  processes each, in the design order above at rounds 1 and 3 and
  reversed at 2. For each design put TabRivet first on odd rounds and
  second on even rounds. Exclude model load, first call and 1,024
  warm-ups. Time 16,384 calls per process. Report median per-process
  nearest-rank p50/p95/p99 ↓, requests/s ↑ and exit peak RSS ↓. Include
  Rust result creation and fresh XGBoost DMatrix and result conversion;
  exclude preprocessing. Verify every validation prediction outside
  the clock. Do not interpret these as raw request latencies.
- Exercise out-of-core fitting separately: repeat the **training**
  Airfoil rows 1,200 times, preserving order, for 1,064,400 observations
  of frequency. Compare `check` on Scalar and Ramp 9 with the original
  validation file. Verify exact knots against a full sorted reference.
  One excluded pair and six measured pairs of fresh processes alternating
  first side, scalar first. Report wall time ↓, exit peak RSS ↓ and spill
  payload. No accuracy claims from repeated data.
