//! Train, resume and evaluate tabular neural networks in Rust.
//!
//! # Start a run and recover its best model
//!
//! This example uses the small CSV files in the source checkout. Each run
//! owns a fresh directory. A checkpoint records the exact next batch along
//! with the model, optimizer state, validation history and input hashes.
//!
//! ```no_run
//! # #[cfg(not(feature = "train"))]
//! # fn main() {}
//! # #[cfg(feature = "train")]
//! fn main() -> anyhow::Result<()> {
//!     use anyhow::Context;
//!     use std::path::Path;
//!     use tabrivet::{
//!         Predictor, config::Config, device::Backend,
//!         train::{self, Options, Status},
//!     };
//!
//!     let config = Config::load(Path::new("examples/iris/multiclass.toml"))?;
//!     let run = Path::new("runs/flowers");
//!     let opts = Options { max_steps: Some(7), ..Default::default() };
//!     let paused = train::train(&config, run, None, opts)?;
//!     assert_eq!(paused.status, Status::Paused);
//!
//!     let report = train::resume(run, None, Options::default())?;
//!     let best = report.best_model.context("no validation result yet")?;
//!     let model = Predictor::load(&best, Backend::Cpu)?;
//!     let scores = model.evaluate(Path::new("examples/iris/test.csv"), 512)?;
//!     println!("{scores:?}");
//!     Ok(())
//! }
//! ```
//!
//! # Choose an entry point
//!
//! - [`config::Config::load`] resolves CSV paths beside the YAML or TOML file.
//!   Use [`config::dataset_path`] for `@data/` paths on an external drive.
//! - [`StoppingGrid::preview`] compares checkpoint choices from a saved log.
//!   Use [`config::Training::preview_stopping`] for a sequence of validation losses.
//! - With `train`, `Grid::plan` previews the settings and fit count for
//!   `tune`. Use `Grid::shared_members` to compare one network with a
//!   shared ensemble, or `TrialSample` to cap the search with paired seeds.
//!   `Grid::run_with` accepts `TuningOptions` to pause and resume that plan.
//!   Use `Grid::with_trials` and `Grid::extend_from` to grow a completed sample.
//! - [`data::describe`] compares incoming features with the training distribution.
//! - [`data::baseline`] scores a constant prediction or a random ordering before training.
//! - [`data::CsvFolds`] splits a training CSV by customer, subject or query.
//!   Use [`data::GroupFolds`] for your own group IDs and row counts.
//!   With `train`, `FoldOptions::run_with` can export every held-out
//!   prediction in source order for scoring with `RankingCsv` or `PredictionCsv`.
//! - [`data::TimeSplit`] plans expanding or rolling training windows.
//!   [`data::CsvTimeFolds`] checks forecast origins against earlier labels
//!   and writes separate training, checkpoint-selection and evaluation files.
//!   With `train`, `CsvTimeFolds::backtest_with` trains and scores all
//!   windows and can export the test predictions in chronological order.
//! - [`data::LabelAudit`] counts delayed and missing binary outcomes
//!   at two time cutoffs, even when labels arrive out of order.
//! - [`FoldExport`] checks and rescores a saved grouped or chronological
//!   export directly against the original CSV, even without `train`.
//! - [`data::inspect`] validates both inputs and fits a training profile.
//!   With the default `train` feature, training runs this scan automatically.
//!   Set [`config::Training::weight_column`] to weight the training loss
//!   per row and inspect the distribution in [`data::RowWeights`].
//! - [`Schema::hash_buckets`] bounds selected categorical vocabularies.
//!   [`data::category_bucket`] shows which raw values collide before pooling.
//! - [`Schema::piecewise_bins`] fits clipped numeric ramps at training quantiles.
//!   [`data::Profile::numeric_inputs`] maps each number to its channels and flag.
//!   [`data::Profile::audit_ramps`] counts incoming rows outside the saved ranges.
//!   Prefer [`Schema::new`] and [`data::inspect`] to full struct literals. Existing
//!   literals need empty `piecewise_bins` (schema) and `piecewise_edges` (profile)
//!   for scalar models. Older recipes and bundles omit both.
//! - [`features::History`] and [`features::Transitions`] describe event sequences.
//! - [`features::PriorEvents`] summarizes earlier values per key, excluding timestamp ties.
//! - [`features::Associations`] measures support, confidence and lift for item pairs.
//! - [`ClassificationScores`] accepts [logits](ClassificationScores::push_logits)
//!   or probabilities in [`f32`](ClassificationScores::push_probabilities)
//!   or [`f64`](ClassificationScores::push_probabilities_f64).
//!   [`GroupedClassificationScores`] reports by group and across all rows.
//! - [`Predictor::evaluate_weighted`] gives each row an explicit evaluation
//!   weight. Use [`WeightedScores`] for individual predictions or
//!   [`PredictionCsv`] for exported values, including class probabilities.
//! - [`Predictor::fit_temperature`] adjusts classifier confidence on a separate split.
//!   [`TemperatureScaled`] scores raw rows, fitted dense or CSR batches and CSVs.
//!   With shared members it adjusts the mean probabilities after averaging.
//! - [`artifact::inspect`] verifies a tabular bundle and returns its identity.
//!   [`text::inspect`] checks a text model without retaining its weights.
//! - [`text::Session`] reuses encoding and prediction buffers across messages.
//! - [`text::SearchIndex`] finds matching documents with BM25 or TF-IDF.
//!   [Save](text::SearchIndex::save) and [reopen](text::SearchIndex::load)
//!   the postings between processes without rereading the catalog.
//!   [Rank only available titles](text::SearchSession::search_within)
//!   without refitting the vocabulary or removing hits after selection.
//!   [`matrix::SparseSearch`] accepts your own sparse query weights.
//! - [`matrix`] combines sparse interactions with text or embeddings and retrieves
//!   the [top positive scores](matrix::CsrMatrix::mul_sparse_top_k) per row.
//! - [`matrix::CsrMatrix::presence_neighbors`] finds items with similar buyers.
//! - [`matrix::CsrMatrix::bm25_neighbors`] weights shared buyers by repeat
//!   counts, how many products they bought and each product's total demand.
//! - [`matrix::CsrMatrix::peer_votes`] shares each buyer's vote among other items.
//! - [`matrix::CsrMatrix::fuse_ranks`] combines differently scaled retrieval scores.
//! - [`matrix::HybridIndex`] reuses text and neighbor indexes for parallel search.
//! - [`matrix::HybridSession`] serves individual histories with reusable buffers.
//! - [`matrix::HybridIndex::search_within`] limits both lists to available
//!   items before they vote, without changing any shopper's history.
//! - [`ranking::SparseCosineIndex`] keeps catalog rows sparse and reuses
//!   a [bounded workspace](ranking::SparseCosineIndex::session) for each
//!   caller. [Stream queries](ranking::SparseCosineSession::search_each_within)
//!   at the same precision as dense search, including zero and negative matches.
//!   [Explain one score](ranking::SparseCosineSession::explain) by shared feature.
//!   [Invert the index](ranking::SparseCosineIndex::into_inverted) to visit
//!   [posting lists](ranking::InvertedCosineIndex::posting_lists) for query
//!   features with the same search and explanation API. [Tile the products](ranking::InvertedCosineIndex::tiled_session)
//!   to cap per-caller sums and [inspect the work](ranking::InvertedCosineIndex::posting_tiles_within).
//! - [`ranking::ratings`] predicts explicit ratings with user and item biases
//!   and optional latent factors. Unknown IDs use the available biases.
//! - [`ranking::sample_unseen`] draws reproducible training alternatives for a query.
//! - [`ranking::ranknet_pairs`] shows which pair weights the current scores produce.
//! - [`Predictor::rank_session`] scores one complete query at a time and
//!   returns the best rows without storing every candidate's prediction.
//! - Set [`config::Model::shared_members`] to train a shared ensemble on native
//!   CPU. [`Predictor::predict_mixed_batch`] returns its mean. Inspect one
//!   member with `predict_member_batch` or `predict_member_csv`. Evaluate
//!   the mean with [`Predictor::classification_report`] or
//!   [`Predictor::grouped_classification_report`].
//! - [`Ensemble::classification_report`] scores mean probabilities from
//!   independent fits. [`Ensemble::grouped_classification_report`] includes
//!   per-group results and optional binary review budgets.
//! - [`Ensemble::ranking_report`] evaluates averaged candidate scores.
//!   [`Ensemble::recommend_csv`] writes one stable shortlist per group.
//!   [`Ensemble::rank_session`] reuses one workspace across resident rankers.
//! - [`Ensemble::top_classes_batch`] ranks classes after averaging all
//!   probabilities. [`Ensemble::top_classes_csv`] exports one list per row.
//! - [`Predictor::class_session`] and [`Ensemble::class_session`] reuse a
//!   single workspace for repeated shortlists. [Consume a sparse batch](ClassSession::for_each_sparse)
//!   without keeping every row's guesses in memory.
//! - [`RankingScores`] and [`RankingCsv`] score another ranker's predictions
//!   at multiple cutoffs, including MAP and graded NDCG.
//! - [`ranking::report_recommendations`] checks relevance and catalog coverage together.
//! - [`ranking::report_shortlists_by_query`] returns the scores of individual buyers.
//! - [`matrix::CsrMatrix::report_discovery`] evaluates sparse scores directly,
//!   including first-time and repeat hits, exposure and graded ranking metrics.
//! - [`ranking::Diversifier`] spreads similar items apart using features or embeddings.
//! - [`baskets::PurchaseHistory`] indexes event counts without a feature
//!   matrix. [List products sold](baskets::PurchaseHistory::purchased_items)
//!   in a date range or [borrow one shopper's counts](baskets::HistorySession::row).
//! - [`baskets::PurchaseHistoryBuilder`] accepts individual purchases with
//!   an input limit. [Read a CSV](baskets::PurchaseHistory::from_csv) in one pass.
//! - [`baskets::PurchaseLog::before_with_decay`] discounts older purchase days.
//! - [`baskets::Snapshot::into_history`] takes shopper IDs and sparse counts
//!   out of a snapshot without copying either buffer.
//! - [`baskets::Snapshot::rerank`] scores retrieved products directly in memory.
//! - [`Predictor`] reuses a trained model for individual rows, batches or CSV.
//! - [`Predictor::transform_batch`] extracts fitted values, missing flags
//!   and category channels before the first network layer.
//! - [`Predictor::transform_sparse`] writes the same channels directly to CSR
//!   for [`Predictor::predict_sparse`] and [`Predictor::embed_sparse`] on CPU.
//! - [`Predictor::predict_embeddings`] and [`Predictor::top_classes_embeddings`]
//!   reuse the last hidden layer when you need both vectors and scores.
//! - [`Predictor::neighbor_classifier`] blends probabilities with a vote
//!   from the closest labeled training examples in that same hidden layer.
//! - [`ranking::CosineIndex::quantized`] trades precision for a smaller
//!   catalog. Use [`IndexPrecision::Int8`] for CSV search or neighbor voting.
//! - [`ranking::CosineIndex::search_within`] scores only the eligible rows
//!   of either index. Share the IDs across queries with
//!   [`ranking::CosineIndex::search_each_within`].
//! - [`features::BinaryVocabulary`] encodes short texts as sparse rows.
//!   [`matrix::classifier`] fits a logistic or ReLU model directly on them.
//! - [`text::Predictor`] streams probabilities, embeddings or feature effects
//!   from a saved text classifier to CSV. Use [`text::Predictor::evaluate_csv`]
//!   for labeled documents, calibration diagnostics and binary review budgets.
//!
//! Inputs must remain immutable throughout each run. Pass trusted local
//! paths. The Rust CPU backend keeps a local thread pool. The optional `torch`
//! feature instead sets the LibTorch thread count process-wide during training.

pub mod artifact;
pub mod baskets;
pub mod config;
#[cfg(feature = "train")]
pub mod cross_validation;
pub mod data;
pub mod device;
pub mod features;
pub mod matrix;
mod memory;
pub mod metrics;
mod model;
mod order;
pub mod ordinal;
mod predict;
pub mod pu;
pub mod ranking;
mod stopping;
mod storage;
mod svg;
pub mod text;
#[cfg(feature = "train")]
pub mod train;
#[cfg(feature = "train")]
pub mod tuning;
pub use config::{
    Config, RankWeighting, Schema, SelectionMetric, TargetScaling, TargetTransform, Task,
};
#[cfg(feature = "train")]
pub use cross_validation::{
    BacktestFold, BacktestOptions, BacktestReport, FoldOptions, FoldOutputs, FoldReport,
    FoldResult, WeightedFolds, cross_validate,
};
pub use data::{FoldExport, FoldPredictions};
pub use device::Backend;
pub use matrix::DenseMatrix as Embeddings;
pub use memory::ProcessMemory;
pub use metrics::{
    ClassCurve, ClassMetrics, ClassificationGroup, ClassificationOptions, ClassificationReport,
    ClassificationScores, ConfidenceBin, CurveMean, EqualGroupReport, GroupedClassificationReport,
    GroupedClassificationScores, GroupedPermutationImportance, GroupedRegressionReport,
    GroupedRegressionScores, Metrics, OneVsRest, PermutationEffect, PermutationGroupEffect,
    PermutationImportance, PermutationOptions, PositiveBin, PositiveReliability, Prediction,
    PredictionColumns, PredictionCsv, PredictionCsvReport, RegressionReport, RegressionScores,
    ReviewAtPercent, ReviewReport, ReviewTie, TopKAccuracy, WeightedBinaryReport,
    WeightedBinaryScores, WeightedReport, WeightedScores,
};
pub use predict::{
    Benchmark, BinaryDecision, BinaryThreshold, Calibrated, Calibration, ClassScore, ClassSession,
    Coverage, DecisionMetrics, DecisionReport, Ensemble, EnsembleRankSession, ErrorCosts,
    NeighborClassifier, NeighborComparison, NeighborMetrics, NeighborOptions, Predictor,
    RankSession, RankedRow, ReferenceSupport, Region, RetrievalOptions, RetrievalReport, Row,
    Temperature, TemperatureFit, TemperatureScaled, Thresholded,
};
pub use ranking::{
    ExposureAtK, IndexPrecision, RankingAtK, RankingCsv, RankingCsvReport, RankingReport,
    RankingScores, RecommendationReport,
};
pub use stopping::{StoppingGrid, StoppingOutcome, StoppingReport, StoppingTrial};
#[cfg(feature = "train")]
pub use train::fit;
#[cfg(feature = "train")]
pub use tuning::{
    FitRecovery, Grid, PlannedTrial, SamplingSummary, TrialSample, TuningOptions, TuningOutcome,
    TuningPause, TuningPlan, TuningReport, tune,
};
