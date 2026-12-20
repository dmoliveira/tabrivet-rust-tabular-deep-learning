# Bench Atlas · image, paper and audio classification

Call `prepare_sensor(name, data, root / name)` for each name in `SENSORS`.
`data` is the local Atlas data root containing `raw/`; `root` is an existing
scratch directory. Each call verifies the receipt and archive against the
revision, byte count and SHA-256 from Atlas `docs/datasets/{cifar,arxiv,esc}/metadata.json`.
It creates a new task directory and returns the contents of `split.json`.
Prepare and evaluate one task at a time to limit disk use.

| ID | Fit / validation / test | Numeric features | Classes |
| --- | ---: | ---: | ---: |
| `cifar` | 42,500 / 7,500 / 10,000 | 192 | 10 |
| `arxiv` | 90,941 / 29,799 / 48,603 | 128 | 40 |
| `esc1` … `esc5` (each) | 1,200 / 400 / 400 | 192 | 50 |

Use the same [dense inputs](../bench-atlas-protocol.md) for TabRivet and
XGBoost. Fit each task independently, learn any further preprocessing on fit
only, select on validation and report **test accuracy ↑** (argmax, unweighted).
The adapters fit nothing. Class indices are zero-based throughout.

Each `fit`, `valid` and `test` CSV ends with integer `target`; its `.y` repeats
the labels as headerless little-endian float32. Source ordinals are disjoint
and exhaustive. Fit order is a NumPy `RandomState(42)` permutation of sorted
ordinals; validation and test retain source order. The manifest records CSV
hashes, ordered little-endian int64 ordinal hashes, class counts and predictor
row matches by pandas hash. Matches are retained; distinct IDs need not mean
distinct content. Keep archives, derived rows and predictions local.

## CIFAR-10 · pooled raw pixels

Read the five binary training batches in numeric order, then the official test
batch. Reserve 15% of training with stratified scikit-learn `train_test_split`
and seed 42. Average each non-overlapping 4×4 block in each 32×32 RGB plane.
Flatten the three 8×8 planes in R, G, B order, row-major, retaining the 0–255
scale. Pooling loses fine detail. No augmentation, channel normalization or
pretrained features. Labels 0–9: airplane, automobile, bird, cat, deer, dog,
frog, horse, ship, truck.

Credit [Alex Krizhevsky, Vinod Nair and Geoffrey Hinton, University of Toronto](https://www.cs.toronto.edu/~kriz/cifar.html);
see Krizhevsky, *Learning Multiple Layers of Features from Tiny Images* (2009).

## ogbn-arxiv · feature-only temporal classification

Use node indices from `split/time` unchanged in membership. Verify every year:
fit through 2017, validate in 2018, test from 2019. Use only the supplied
128-dimensional paper vectors, serialized with float32 round-trip decimals.
Year and node ID are checks, never predictors. The source graph has directed
citations; no edges, reverse edges, self-loops or neighborhood information
enter this comparison. The vectors are supplied representations, so this
does not evaluate fitting a text encoder on historical papers alone.
Despite disjoint node IDs, 96 test vectors match fit or validation vectors
by row hash, and 36 validation vectors match fit vectors. Keep these nodes
in their official partitions.

`node-label` retains the archive's `mapping/labelidx2arxivcategeory.csv.gz`
order. Read each suffix below as `cs.<suffix>`:

```text
 0– 9  NA MM LO CY CR DC HC CE NI CC
10–19  AI MA GL NE SC AR CV GR ET SY
20–29  CG OH PL SE LG SD SI RO IT PF
30–39  CL IR MS FL DS OS GT DB DL DM
```

Credit [Open Graph Benchmark, Stanford SNAP](https://ogb.stanford.edu/docs/nodeprop/),
Hu et al., *Open Graph Benchmark* (2020), and Microsoft Academic Graph.

## ESC-50 · five official test folds

For `escN`, test on fold N, validate on the next whole fold (5 wraps to 1)
and fit the other three. Every clip is tested once. Report all five accuracies,
their mean and spread; training sets overlap across runs. Use metadata row
ordinals and `meta/esc50.csv` targets, eight clips per class per fold.

**Recording overlap:** the pinned metadata has 1,524 distinct `src_file` IDs.
Two IDs occur in folds 2 and 3 and two in folds 4 and 5.
These cross-category exceptions prevent recording-disjoint
evaluation with all official memberships intact. The adapter checks filenames
against metadata, checks the exception counts and records pairwise
`shared_recording_counts` in each manifest. Interpret scores as held-out clip
accuracy, not evidence of performance on entirely unseen recordings. The
[training percentile study](percentiles/protocol.md) also checks the
1,991 test clips whose recording IDs are absent from fit and validation.

Decode five-second mono 44.1 kHz signed 16-bit PCM, divide by 32768 and take
complete 1,024-sample symmetric Hann windows at hop 512 without padding.
For each window, average squared real-FFT magnitudes in 64 consecutive
eight-bin bands (exclude DC, include Nyquist), then take natural `log1p`.
Concatenate per-band time means, population standard deviations and maxima.
This discards event order. Neither filenames nor metadata enter the features.

```text
 0– 9  dog rooster pig cow frog cat hen insects sheep crow
10–19  rain sea_waves crackling_fire crickets chirping_birds water_drops wind pouring_water toilet_flush thunderstorm
20–29  crying_baby sneezing clapping breathing coughing footsteps laughing brushing_teeth snoring drinking_sipping
30–39  door_wood_knock mouse_click keyboard_typing door_wood_creaks can_opening washing_machine vacuum_cleaner clock_alarm clock_tick glass_breaking
40–49  helicopter chainsaw siren car_horn engine train church_bells airplane fireworks hand_saw
```

Credit Karol J. Piczak, [*ESC: Dataset for Environmental Sound Classification*](https://doi.org/10.1145/2733373.2806390)
(2015), and the original Freesound contributors. Follow the
[ESC-50 non-commercial collection license](https://github.com/karolpiczak/ESC-50#license)
and individual recording licenses and attribution requirements.
