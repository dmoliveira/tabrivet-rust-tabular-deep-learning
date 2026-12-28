# TabRivet development plan

**Roadmap · 20 December 2026**

The public alpha covers six supervised objectives on one machine. Start
with the [43 Rust notebooks](notebooks.md) or [20 bundled datasets](recipes.md).
The strongest evidence is for local training, evaluation and recovery.
Recommendations cover new diners, [repeat purchases and discovery](repeats.md),
[repeat probabilities with hashed keys](hash-buckets.md),
[time-weighted purchases](decay.md), [top-ten training weights](rank-weighting.md),
[MAP for external predictions](rank-map.md),
[variety within a list](diversity.md), [available products](hybrid-stock.md),
[dense search for active products](dense-filter.md), [sparse cosine search](csr-cosine.md),
[inverted product lists](inverted-cosine.md) with [bounded caller memory](inverted-cosine.md#reuse-32-product-sums),
[event-only histories](retail.md#work-from-events-alone), [streamed purchase files](purchase-csv.md),
[buyer BM25 and first-time matches](buyer-bm25.md#follow-shopper-2738),
[direct sparse ranking reports](sparse-reports.md),
[on-demand shopper profiles](live-profiles.md), [hidden visits](msweb.md)
and [next-section prediction](clicks.md) with [smoothed histories](suffix.md)
or [section weights](sections.md).

## Coverage and gaps

| Area | Available now | Next improvement |
| --- | --- | --- |
| Classification | [Binary and multiclass reports](classification.md), [scores by group](groups.md), [review budgets](classification.md#how-many-rows-can-you-review), [selective neighbor votes](classification.md#search-only-when-confidence-is-low), temperature scaling for [one network](confidence.md) and [shared predictions](shared-temperature.md), [row and class weights](row-weights.md), [alert thresholds](decisions.md), top-k, ROC AUC, AP, class sets | Validate rare events and calibration on real logs across time windows. |
| Regression | Continuous values, [piecewise numeric inputs](piecewise.md), [Huber loss and label errors](robust.md), [robust target scaling](scaling.md), [cutoffs in original units](tuning.md#keep-the-cutoff-at-one-ring), quantiles, [adaptive intervals](calibration.md), [rolling time splits](time-folds.md) and Poisson counts | Add Poisson exposure offsets and evaluate multiple forecast horizons. |
| Ranking | [RankNet and shortlist metrics](ranking.md#compare-shortlist-lengths), [NDCG swap weights](ranking.md#weight-the-first-ten-results), [averaging ranking scores](rank-ensemble.md), [catalog coverage](ranking.md#how-much-of-the-catalog-appeared), [sampled alternatives](ranking.md#sample-training-alternatives), diner ratings, [purchases](retail.md), [similar shoppers](shoppers.md) and [web visits](msweb.md) | Test larger graded search logs and new-item splits. |
| Retrieval | [Exact batch and item-to-item search](embeddings.md#find-neighbors-for-many-rows), [int8 search](compact-index.md), [sparse batches](csr-cosine.md#stream-a-group-of-shoppers), [learned vs input features](letter-neighbors.md), [two-stage ranking](candidates.md), [shared-buyer graphs](related.md), [hybrid retrieval across time](hybrid.md), [parallel index reuse](indexing.md) and [small batches of new shoppers](requests.md) | Compare scoring every eligible item to methods that can safely skip more rows. Measure queueing under concurrent requests. |
| Tuning | [Paired seeds and feature sets](tuning.md), [shared member counts](tuning.md#compare-one-network-with-three-shared-members), [budgeted random search](tuning.md#put-a-budget-on-a-search), [search recovery](tuning.md#finish-a-search-in-stages), [growing a sample](tuning.md#grow-a-completed-search), [whole-group fits and pooled scores](tuning.md#read-a-cross-validation-report), AdamW, dropout, label smoothing, clipping, warmup, cosine decay and early stopping | Compare fixed budgets with successive halving on the same validation splits. |
| Explanation | [Masking and permutation](embeddings.md#shuffle-one-feature-at-a-time), [joint shuffles](embeddings.md#shuffle-related-inputs-together), paired repeats, within-query comparisons and [exact sparse column deletions](reviews.md#what-tipped-the-balance) | Check explanation stability across seeds and extend per-row effects to mixed tables. |
| Text | [Word and character features](reviews.md), direct sparse logistic and ReLU models, [exported probability reports](classification.md#score-another-classifier), [cross-site evaluation](sentiment.md), [CSV timings](latency.md#how-much-does-word-lookup-cost), [reusable sessions](messages.md), [probabilities and vectors in one pass](text-pair.md), [BM25 and TF-IDF retrieval](story-search.md#find-the-same-story), [saved indexes](story-search.md#when-does-saving-pay-off) and [per-query candidate lists](story-search.md#search-only-available-titles) | Measure latency under concurrent requests and compare lexical and learned ranking on the same documents. |
| Data and scale | Streaming CSV, [Parquet projection and resume](scale.md#read-selected-parquet-columns), [portable dataset roots](config.md#use-an-external-drive), [correlations](analysis.md), [raw and encoded category shifts](analysis.md#plot-category-shift), [dense and sparse feature engineering](features.md), TF-IDF, bounded vocabularies, [direct sparse classification](headlines.md), CPU threads and [checkpoint replay](scale.md) | Measure large sharded inputs on shared storage. Verify CUDA on hardware. |
| Deployment | [Rust batch and single-row inference](predict.md), [prediction averaging](ensemble.md), [sparse CPU scoring](sparse-inputs.md), [embedding reuse](embedding-reuse.md), [streamed sparse files and v1 checks](bundles.md), unlabeled input comparisons and an inference-only build | Test upgrades across releases, monitor changes over time and measure service-level tail latency. |

[Lesson 36](cross-validation.md#count-windows-or-folds) compares phone
activity predictions per window, per person and per fold. A useful next
experiment is to compare those summaries across several group assignments
while keeping the model seed fixed.

Keep XGBoost boosted decision trees in each model comparison. Use the
same inputs and seeds, then report quality, p50, p95, p99, throughput and
memory together. The [inference protocol](latency.md#native-rust-and-xgboost)
defines the measurements for the current CPU builds.

The default Rust library and CLI handle training, restart and prediction.
LibTorch is an optional accelerator backend.

## What should make someone switch?

Suppose a researcher has a folder of Parquet files, one laptop and a few hours
on a rented GPU. They want to know what will fit, stop a run without losing their
work, compare scores, then give an application one model it can use on a CPU.
Every step should use the same feature definitions and require no notebook.

The first release should earn trust with **one reproducible recovery test**.
Train a small network for 20 updates. In a second process, stop after update
7, restart from disk and perform the remaining 13. Check the input row IDs,
optimizer state, final predictions and metrics against the continuous run.
Repeat the exercise after interrupting a checkpoint write. Recover the last
complete generation and identify exactly how much work was replayed.

The 7 + 13 test passes on [Linux, macOS and Windows CPUs](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/actions/workflows/ci.yml)
and on an Apple GPU using MPS. The test suite also stops a worker without
calling its interrupt handler, simulates a failed write and checks recovery
after corrupting the latest generation. The large CPU trial covers a
mid-epoch restart on generated data. Storage failures on network volumes
and accelerator changes still need broader testing.

### Why start here?

- We ran native Rust tensor operations and a gradient on Apple Silicon. The
  [Rust bindings](https://github.com/LaurentMazare/tch-rs) work on this machine.
  Their [optimizer API](https://docs.rs/tch/0.27.0/tch/nn/struct.Optimizer.html)
  lacks public optimizer save and restore methods. The alpha manages
  AdamW moments directly and compares them with a PyTorch reference.
- In a local validation trial on [UCI Bike Sharing](https://archive.ics.uci.edu/dataset/275/bike-sharing-dataset),
  CatBoost scored 70.27 RMSE, XGBoost 77.39, a longer-trained scikit-learn
  neural network 79.10 and LightGBM 88.48. Lower is better. We used one
  chronological split and unequal default training budgets. These are
  reference measurements. We reserved the final three months for the
  [separate comparison](evaluation.md#native-regression-results).
- The [tabular ResNet study](https://arxiv.org/abs/2106.11959) and
  [TabArena](https://papers.neurips.cc/paper_files/paper/2025/hash/1697e3fb412da11dc9488249f9e7bbc9-Abstract-Datasets_and_Benchmarks_Track.html)
  give good reasons to compare several model families and compute budgets.
  A small residual network makes a practical baseline. [Averaging three
  fits](ensemble.md) helped on Digits and Spambase under our quality
  rule. [Sharing hidden weights](shared-ensemble.md) cut the deployed
  bytes by over 64% versus three fits, but missed a quality limit on
  each dataset. Compare time and memory before deploying either design.

## What to borrow

Use these links to find a workflow you know. The last column marks where
the Rust implementation differs or still needs work. A shared task does
not imply the same algorithm, API or model format.

| Familiar workflow | In TabRivet today | Boundary |
| --- | --- | --- |
| [XGBoost external memory](https://xgboost.readthedocs.io/en/stable/tutorials/external_memory.html) | [Stream a CSV](scale.md) through bounded shuffle blocks and replay a saved position. | One local training CSV. No distributed shards. |
| [XGBoost model I/O](https://xgboost.readthedocs.io/en/stable/tutorials/saving_model.html) | [Check a v1 file](bundles.md) before loading it. Compare model IDs across two builds. | The sparse storage study checks two revisions. It does not promise future compatibility. |
| [XGBoost learning to rank](https://xgboost.readthedocs.io/en/stable/tutorials/learning_to_rank.html) | [Give larger swaps more weight](ranking.md#weight-the-first-ten-results) and compare validation NDCG on whole queries. | Neural RankNet with a fixed cutoff of ten and its own sampling and normalization. XGBoost uses boosted trees and different pair construction. |
| [CatBoost snapshots](https://catboost.ai/docs/en/features/snapshots) | [Resume a fit](training.md) with optimizer state and a saved row position. [Resume a search](tuning.md#finish-a-search-in-stages) with verified per-fit results. | Local TabRivet runs only. Checkpoints require the same inputs and compatible training backend. |
| [CatBoost row weights](https://catboost.ai/docs/en/concepts/python-reference_pool) | [Set a training CSV column](row-weights.md) and multiply by optional class weights. | Normalized per optimizer batch. Preprocessing and validation are unweighted. Ranking supports pair weights only. |
| [LightGBM early stopping](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.early_stopping.html) | [Set patience and an absolute `min_delta`](training.md#how-much-improvement-counts) or [compare rules on a saved log](stopping.md#replay-a-saved-run). | One validation file and one objective-specific selection score. Replay needs the history through each decision. |
| [PyTorch Tabular](https://pytorch-tabular.readthedocs.io/en/latest/gs_usage/) | [Configure mixed inputs](config.md), fit a residual network and score a CSV. | Numeric inputs and learned category embeddings. No interchangeable attention backbones. |
| [scikit-learn 1.8 temperature scaling](https://scikit-learn.org/1.8/modules/generated/sklearn.calibration.CalibratedClassifierCV.html) | [Compare fitted temperatures](shared-temperature.md#compare-with-scikit-learn) on frozen binary and multiclass probabilities. | TabRivet fits one scalar on a separate CSV, bounds T to 0.25–4 and preserves zero probabilities. |
| [TabM MiniEnsemble](https://arxiv.org/abs/2410.24210) | [Train several members in one model](ensemble.md#train-three-members-together) with different input factors and output layers. [Choose the count](tuning.md#run-the-six-fits) using the same seeds and validation rows. | TabRivet residual network on native CPU for point regression and classification. Separate model format and training recipe. |
| [scikit-learn ParameterSampler](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.ParameterSampler.html) | [Sample distinct settings](tuning.md#put-a-budget-on-a-search) from lists, then run the same model seeds for each. [Raise the trial budget](tuning.md#grow-a-completed-search) without repeating completed fits. | Finite lists only. TabRivet uses its own seeded shuffle and validation split. |
| [scikit-learn GroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html) | [Keep a customer or query together](folds.md) with `group-folds` or `data::GroupFolds`. [Run all fits](tuning.md#read-a-cross-validation-report) with `cross-validate` or `cross_validate`. | TabRivet balances by row count with its own tie rules. Fitting needs a separate selection CSV; no nested tuning or stratification. |
| [scikit-learn TimeSeriesSplit](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html) | [Expand or cap history](time-folds.md) with `time-folds` or `data::TimeSplit`. All 871 tested two-way windows matched 1.8.0. [Fit all windows](time-folds.md#fit-and-score-all-five-weeks) with `backtest` or `CsvTimeFolds::backtest`. | Row counts, one ordered series. Each fit needs a selection window. Only the later test rows receive predictions. |
| [scikit-learn cross_val_predict](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.cross_val_predict.html) | [Export one held-out prediction per training row](tuning.md#save-held-out-predictions-in-source-order) with `cross-validate --out-of-fold` or `FoldOptions::run_with`. [Rescore the CSV](score-folds.md) with `score-folds` or `FoldExport`. | Whole-group folds with independent checkpoint selection. Returns a source-ordered CSV; no automatic stacking or refit. |
| [scikit-learn sample weights](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.accuracy_score.html) | [Score a saved model or predictions](weighted-evaluation.md) with `--weight-column` or `WeightedScores`. | Global normalization across batches. Summary scores for five objectives. Ranking gives each eligible query one vote. |
| [scikit-learn soft voting](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.VotingClassifier.html) | [Average class probabilities](ensemble-review.md) from separately trained models. Evaluate one list or separate review queues directly from the mean. | Equal weights, distinct TabRivet fits with a matching profile. No voting across arbitrary estimators. |
| [Fairlearn MetricFrame](https://fairlearn.org/v0.15/api_reference/generated/fairlearn.metrics.MetricFrame.html) | [Score a classifier overall and by group](groups.md) with `--group-by` or `GroupedClassificationScores`. | One exact key per row, fixed metrics. No automatic disparity tests or bootstrap intervals. |
| [skrub TableVectorizer](https://skrub-data.org/stable/reference/generated/skrub.TableVectorizer.html) | [Suggest input types](config.md#create-the-config) and pool rare categories. | The recipe chooses the encoding. The number of distinct values does not select an encoder. |
| [TorchRec sharding](https://docs.pytorch.org/tutorials/advanced/sharding.html) | [Reuse a local recommendation index](indexing.md) across CPU workers. | No distribution of embedding tables across devices. |
| [Tantivy](https://docs.rs/tantivy/0.27.0/tantivy/) and [`bm25`](https://docs.rs/bm25/2.3.2/bm25/) | [Compare the top ten](story-engines.md#follow-one-title) from the same documents, query words and BM25 parameters. | Single-field lexical retrieval. The engines can round scores differently and use different index formats. |
| [Elasticsearch Boolean filter](https://www.elastic.co/guide/en/elasticsearch/reference/current/query-dsl-bool-query.html) | Supply a [sorted list of IDs](story-search.md#search-only-available-titles) and rank just those titles with the original BM25 or TF-IDF weights. [Compare filtering before and after selection](story-filter.md#fill-the-empty-places). | The caller chooses the IDs. There is no query language or distributed index. |

The library trains neural networks and [sparse logistic regression](features.md#train-directly-on-sparse-rows). Tree libraries
belong in the comparison suite. Gradient boosting itself would be a different
algorithm and would add a growing chain of models to inference.

## Delivery cycles

Each row ends with a demonstration that a contributor can reproduce. The
numbers describe proposed acceptance tests.

| Cycle | What a user gains | Evidence needed to advance |
| --- | --- | --- |
| **0 · Native runtime** | Inspect the runtime, validate TOML and run a tiny numeric regression on CPU. | A fresh process loads the correct LibTorch, reports device errors cleanly, passes the 7 + 13 test and rejects a corrupt artifact. No Python interpreter is involved at runtime. |
| **1 · First useful CLI** | Train, evaluate, resume and predict on CSV for binary classification and regression. JSON logs, early stopping, best and latest state, an offline example and a real dataset recipe. | A clean install beats a constant predictor on fixed fixtures, handles missing numbers and produces matching predictions after reload. Verify Linux, macOS and Windows CPU separately. |
| **2 · Mixed tables and experiments** | Support multiclass output, categorical embeddings, sample weights, guided config creation, tuning and fine-tuning. | Train-only transforms pass leakage tests. Cross-validation and parameter search work. CLI and Rust agree on probabilities, label order and missing values. |
| **3 · Larger data and GPUs** | Stream Arrow and Parquet, cap prefetch and vocabulary memory, resume within an epoch and select CPU, CUDA or Apple MPS. | On a fixed schema, increase a scan from 1M to 10M rows without proportional RAM growth. Train and restart on HIGGS. Publish throughput, memory and tolerances for each tested device. |
| **4 · Learning to rank** | Train a query-aware pairwise scorer, predict scores and order results per query. | No query crosses splits or workers. Verify tie handling and NDCG@10 on hand-worked examples and a fixed Microsoft ranking fold. |
| **5 · Production inference** | Load a validated model directly in Rust, in a batch job or through a bounded HTTP service. | Batch, web and CLI predictions agree. Publish cold start and p50/p95/p99 by batch size, reject overload and demonstrate a rollback. |
| **6 · Cloud and research** | Read immutable object-store shards, resume preempted jobs, then evaluate multiple devices and nodes. | Demonstrate 100M then 1B rows with documented width, passes, budget, quality and recovery. Test worker loss. Scale beyond that only with repeatable evidence. |

**Suggested cut for v0.1** — cycles 0 and 1. Keep the command names and file
formats experimental until the recovery and migration tests are repeatable.
Begin publishing the manual with the first usable CLI. Maintain a per-platform
support table from the first release.

### Original implementation sequence

| Commit subject | Test or review |
| --- | --- |
| `build: pin the native Rust and LibTorch toolchain` | A clean runner builds through Cargo. |
| `feat: inspect runtime and validate training config` | Unknown keys and unavailable devices fail before data access. |
| `feat: stream numeric batches into a regression model` | A fixed CPU fixture learns a signal and tails are included once. |
| `feat: checkpoint and resume optimizer updates` | A process restart preserves data order, counters and predictions. |
| `test: recover from partial and corrupt checkpoints` | A fault at each write stage preserves the previous good generation. |
| `docs: publish the first repeatable CLI walkthrough` | The same commands run in CI and in the rendered manual. |

## Decisions to review

1. **Package names** — [TabRivet's source](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning) uses
   `tabrivet` for the command and Rust crate. Recheck registry availability
   before packaging the crate or a Python distribution.
2. **Project license** — Apache-2.0 is the proposed default. Review native
   runtime redistribution, third-party notices and dataset terms separately
   before shipping binaries or examples.
3. **First public promise** — a dependable local workflow. Hold performance,
   billion-row, security and platform claims to the published evidence.

## Beyond the first release

The [paired quantile example](calibration.md#vary-the-width-by-row) measures
coverage and interval width on Abalone. [Training-quantile ramps](piecewise.md)
test one form of [numerical embedding](https://arxiv.org/abs/2203.05556).
For [shared members](shared-ensemble.md), the Digits results suggest
testing probability calibration on a separate split before deployment.
Consider a Transformer, multi-label outputs, survival analysis
or a forecasting module only with suitable datasets, splits and evaluation
rules. Prediction with time-ordered features alone does not establish
forecasting accuracy.
