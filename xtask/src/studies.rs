//! Benchmarks sharing the CLI executable on Windows. Keep each group a
//! sibling in `Action` so the debug parser releases one frame before the next.
use crate::compare::{self, paired};
use anyhow::Result;
use clap::Subcommand;
use std::path::PathBuf;

#[derive(Subcommand)]
pub(crate) enum Retrieval {
    /// Compare exact neighbors in standardized and learned Letter Recognition features.
    LetterNeighbors(compare::letter_neighbors::Args),
    /// Compare network, full and selective voting on letters and writer-held-out digits.
    NeighborVotes(compare::neighbor_votes::Args),
    /// Compare float32 and int8 search and voting on validation letters and digits.
    CompactIndex(compare::neighbor_votes::compact::Args),
    /// Compare smoothed histories, a network and their blend on MSNBC validation visitors.
    Suffix(compare::suffix::Args),
    /// Compare two release CLIs exporting the same predictions, including all CSV bytes.
    Exports(compare::suffix::exports::Args),
    /// Check identical training outputs and compare packed shuffle memory with an older CLI.
    PackedTraining(compare::packed_training::Args),
    /// Compare RankNet traversal, including cross-version checkpoint recovery.
    RankPairs(compare::rank_pairs::Args),
    /// Compare uniform and NDCG-weighted RankNet with optional grouped XGBoost.
    RankWeighting(paired::ranking::Args),
    /// Replay MAP at four cutoffs or measure scoring the 54 original exported CSVs.
    RankMap(paired::ranking::map::Args),
    /// Compare ranking a mean of three scores with serving the first model.
    RankEnsemble(paired::ranking::ensemble::Args),
    /// Compare ranking ID checks in two builds, from CSV and already decoded rows.
    RankIds(paired::ranking::ids::Args),
    /// Compare one CPU ranking session with batch scoring and stable top-k.
    RankSession(compare::rank_session::Args),
    /// Compare scoring and sorting a batch with one shared session for three rankers.
    EnsembleSession(compare::rank_session::Args),
    /// Compare two CPU projection kernels on matched batch and session queries.
    RankProjection(compare::rank_session::projection::Args),
    /// Compare ranking sessions on original and wider categorical inputs.
    RankInputs(compare::rank_session::inputs::Args),
    /// Compare CPU builds on the same 32-wide regression and classification models.
    RowProjection(paired::piecewise::inference::Args),
    /// Compare raw, precomputed and single-fit ensemble requests across CPU builds.
    EnsembleInputs(paired::piecewise::inference::Args),
    /// Compare distance and cuisine on held-out restaurant validation diners.
    Dining(compare::dining::Args),
    /// Compare similar-shopper RankNet features across paired seeds and serving pools.
    Shoppers(compare::shoppers::Args),
    /// Time two release rerankers with the same similar-shopper model.
    ShopperSpeed(compare::shoppers::speed::Args),
}

#[derive(Subcommand)]
pub(crate) enum Evaluation {
    /// Profile labeled splits, fit bundled recipes and measure their scores, time and RAM.
    Atlas(compare::atlas::Args),
    /// Compare three paired seeds on appliance forecasts and phone activities.
    Signals(paired::Args),
    /// Compare expanding and four-week training on the same five later weeks.
    TimeFolds(paired::time_folds::Args),
    /// Run six native backtests and verify every export against the five-week archive.
    Backtest(paired::time_folds::backtest::Args),
    /// Audit whole-group folds and compare phone activity predictions by row and person.
    Folds(paired::folds::Args),
    /// Fit five grouped complements and verify pooled and equal-fold scoring.
    CrossValidation(paired::folds::cv::Args),
    /// Compare automatic equal-person weights with an explicit CSV column on Motion.
    EqualGroups(paired::folds::cv::equal::Args),
    /// Time source-ordered held-out exports and check each prediction against the original folds.
    OutOfFold(paired::folds::cv::out_of_fold::Args),
    /// Rebuild and rescore fifteen saved exports without fitting or loading any model.
    ScoreFolds(paired::score_folds::Args),
    /// Measure early stopping against an absolute margin on the same grouped folds.
    MinDelta(paired::folds::cv::min_delta::Args),
    /// Measure four stopping previews separately and together on two saved curves.
    StoppingReplay(compare::stopping_replay::Args),
    /// Compare a four-trial search against all twelve restaurant settings.
    SearchBudget(compare::search_budget::Args),
    /// Compare finishing a half-complete search with starting over.
    SearchRecovery(compare::search_budget::recovery::Args),
    /// Add two restaurant trials to a finished four-trial search.
    SearchExtension(compare::search_budget::extension::Args),
    /// Balance current MSNBC sections, then compare section and visitor log loss.
    Sections(paired::sections::Args),
    /// Compare raw and externally bucketed repeat-purchase inputs with a no-key control.
    HashBuckets(paired::buckets::Args),
    /// Test training-quantile ramps against scalars and equal-width controls on three UCI splits.
    Piecewise(paired::piecewise::Args),
}

#[derive(Subcommand)]
pub(crate) enum Ensembles {
    /// Compare a single fit and a three-seed prediction mean, including RAM and CSV times.
    Ensemble(paired::ensemble::Args),
    /// Compare one network, three independent fits and three jointly trained members.
    SharedEnsemble(paired::ensemble::shared::Args),
    /// Fit one temperature after averaging shared members on Spambase and Digits.
    SharedTemperature(paired::ensemble::temperature::Args),
    /// Fit the three seed 42 models and two temperatures for shared CPU inference studies.
    SharedFixtures {
        /// New directory for models, input CSVs and models.json.
        directory: PathBuf,
        /// Fit only the two calibrated classifiers, skipping Airfoil regression.
        #[arg(long)]
        classifiers_only: bool,
    },
    /// Compare heap use and verify exact answers for 55 shared CPU workloads.
    SharedScratch(paired::ensemble::scratch::Args),
    /// Compare dense input scratch and active categorical IDs on 39 shared CPU requests.
    SharedCategories(paired::ensemble::scratch::Args),
    /// Verify and time 55 shared CPU workloads in two inference-only executables.
    SharedSpeed(paired::ensemble::speed::Args),
    /// Compare generic and fixed residuals. Put shared_alloc beside each shared_calls.
    ResidualSpeed(paired::ensemble::speed::Args),
    /// Check heap requests, timing and RAM for two ensemble CSV builds.
    EnsembleCsv(paired::ensemble::shared::csv_costs::Args),
    /// Compare owned and borrowed class shortlists on 80 matched CPU workloads.
    ClassSession(compare::class_session::Args),
    /// Verify and time owned versus borrowed class shortlists on a single CPU.
    ClassSpeed(paired::ensemble::class_speed::Args),
    /// Check retained class lists for repeated dense and CSR inputs.
    RowGroups(compare::class_session::groups::Args),
    /// Score equal sweeps and classes versus equal rows on the frozen ensemble predictions.
    WeightedEvaluation(paired::ensemble::weighted::Args),
    /// Compare detailed and grouped evaluation, including a binary external sort.
    GroupCosts(compare::group_costs::Args),
    /// Compare two evaluation CLIs just below and above the binary sort limit.
    ReportSpeed(compare::group_costs::speed::Args),
    /// Compare CSV scans and detailed reports on identical inputs in two builds.
    CsvSpeed(compare::group_costs::speed::Args),
}

#[derive(Subcommand)]
pub(crate) enum Applications {
    /// Compare sparse headline classifiers on chronological UCI News windows.
    Topics(compare::topics::Args),
    /// Compare words and character triples on product, film and restaurant reviews.
    Sentiment(compare::sentiment::Args),
    /// Compare model loading, frozen text encoding and streaming prediction in two builds.
    TextSpeed(compare::text_speed::Args),
    /// Time individual messages, check prediction bits and count warmed allocations.
    TextCalls(compare::text_speed::calls::Args),
    /// Compare a single text prediction and embedding pass with two borrowed calls.
    TextPair(compare::text_speed::calls::pair::PairArgs),
    /// Find titles about the same story with TF-IDF and BM25 on two UCI news archives.
    StorySearch(compare::story_search::Args),
    /// Compare saving, rebuilding and reopening a lexical index for 64 queries.
    StoryIndex(compare::story_search::index::Args),
    /// Compare lexical index builds, heap requests and saved results across two builds.
    StoryBuild(compare::story_search::build::Args),
    /// Compare excluding unavailable titles with ranking only eligible IDs.
    StoryFilter(compare::story_search::filter::Args),
    /// Compare TabRivet, Tantivy and bm25 on the same titles and timed query batches.
    StoryEngines(compare::story_search::engines::Args),
    /// Compare sparse model saves and loads across two builds, then verify streaming inspection.
    Bundles(compare::bundles::Args),
    /// Compare raw and logged airfoil inputs on complete frequency sweeps.
    Noise(paired::Args),
    /// Compare four airfoil input designs on validation only, three seeds each.
    NoiseGrid {
        /// Verify saved validation predictions instead of fitting.
        #[arg(long, num_args = 0..=1, default_missing_value = "benchmarks/results")]
        archive: Option<PathBuf>,
    },
    /// Compare three paired seeds on Spambase and chronological Bank Marketing.
    Review(paired::Args),
    /// Replay six validation designs per binary dataset, three seeds each.
    ReviewGrid {
        /// Verify saved validation predictions instead of fitting.
        #[arg(long, num_args = 0..=1, default_missing_value = "benchmarks/results")]
        archive: Option<PathBuf>,
    },
    /// Fit temperatures on Banknote and Letters and compare held-out quality, time and RAM.
    Confidence(compare::confidence::Args),
    /// Compare squared error and Huber loss on clean and altered training labels.
    Robust(compare::robust::Args),
    /// Measure standard and robust target fitting near the temporary-file boundary.
    Quartiles(compare::quartiles::Args),
    /// Check validation shuffles against the playbook and measure time and peak RAM.
    Shuffles(compare::shuffles::Args),
    /// Compare peer votes with the original Web ranker and retail cosine retrieval.
    Votes(compare::votes::Args),
}

impl Retrieval {
    pub fn run(self) -> Result<()> {
        match self {
            Self::LetterNeighbors(args) => compare::letter_neighbors::run(args),
            Self::NeighborVotes(args) => compare::neighbor_votes::run(args),
            Self::CompactIndex(args) => compare::neighbor_votes::compact::run(args),
            Self::Suffix(args) => compare::suffix::run(args),
            Self::Exports(args) => compare::suffix::exports::run(args),
            Self::PackedTraining(args) => compare::packed_training::run(args),
            Self::RankPairs(args) => compare::rank_pairs::run(args),
            Self::RankWeighting(args) => paired::ranking::run(args),
            Self::RankMap(args) => paired::ranking::map::run(args),
            Self::RankEnsemble(args) => paired::ranking::ensemble::run(args),
            Self::RankIds(args) => paired::ranking::ids::run(args),
            Self::RankSession(args) => compare::rank_session::run(args),
            Self::EnsembleSession(args) => compare::rank_session::ensemble::run(args),
            Self::RankProjection(args) => compare::rank_session::projection::run(args),
            Self::RankInputs(args) => compare::rank_session::inputs::run(args),
            Self::RowProjection(args) => paired::piecewise::inference::PROJECTION.run(args),
            Self::EnsembleInputs(args) => paired::piecewise::inference::ENSEMBLE.run(args),
            Self::Dining(args) => compare::dining::run(args),
            Self::Shoppers(args) => compare::shoppers::run(args),
            Self::ShopperSpeed(args) => compare::shoppers::speed::run(args),
        }
    }
}

impl Evaluation {
    pub fn run(self) -> Result<()> {
        match self {
            Self::Atlas(args) => compare::atlas::run(args),
            Self::Signals(args) => paired::run(args, paired::SIGNALS),
            Self::Folds(args) => paired::folds::run(args),
            Self::TimeFolds(args) => paired::time_folds::run(args),
            Self::Backtest(args) => paired::time_folds::backtest::run(args),
            Self::CrossValidation(args) => paired::folds::cv::run(args),
            Self::EqualGroups(args) => paired::folds::cv::equal::run(args),
            Self::OutOfFold(args) => paired::folds::cv::out_of_fold::run(args),
            Self::ScoreFolds(args) => paired::score_folds::run(args),
            Self::MinDelta(args) => paired::folds::cv::min_delta::run(args),
            Self::StoppingReplay(args) => compare::stopping_replay::run(args),
            Self::SearchBudget(args) => compare::search_budget::run(args),
            Self::SearchRecovery(args) => compare::search_budget::recovery::run(args),
            Self::SearchExtension(args) => compare::search_budget::extension::run(args),
            Self::Sections(args) => paired::sections::run(args),
            Self::HashBuckets(args) => paired::buckets::run(args),
            Self::Piecewise(args) => paired::piecewise::run(args),
        }
    }
}

impl Ensembles {
    pub fn run(self) -> Result<()> {
        match self {
            Self::Ensemble(args) => paired::ensemble::run(args),
            Self::SharedEnsemble(args) => paired::ensemble::shared::run(args),
            Self::SharedTemperature(args) => paired::ensemble::temperature::run(args),
            Self::SharedFixtures {
                directory,
                classifiers_only,
            } => paired::ensemble::temperature::prepare(&directory, classifiers_only),
            Self::SharedScratch(args) => paired::ensemble::scratch::run(args),
            Self::SharedCategories(args) => paired::ensemble::categories::run(args),
            Self::SharedSpeed(args) => paired::ensemble::speed::run(args),
            Self::ResidualSpeed(args) => paired::ensemble::speed::residual(args),
            Self::EnsembleCsv(args) => paired::ensemble::shared::csv_costs::run(args),
            Self::ClassSession(args) => compare::class_session::run(args),
            Self::ClassSpeed(args) => paired::ensemble::class_speed::run(args),
            Self::RowGroups(args) => compare::class_session::groups::run(args),
            Self::WeightedEvaluation(args) => paired::ensemble::weighted::run(args),
            Self::GroupCosts(args) => compare::group_costs::run(args),
            Self::ReportSpeed(args) => compare::group_costs::speed::run(args),
            Self::CsvSpeed(args) => compare::group_costs::speed::csv::run(args),
        }
    }
}

impl Applications {
    pub fn run(self) -> Result<()> {
        match self {
            Self::Topics(args) => compare::topics::run(args),
            Self::Sentiment(args) => compare::sentiment::run(args),
            Self::TextSpeed(args) => compare::text_speed::run(args),
            Self::TextCalls(args) => compare::text_speed::calls::run(args),
            Self::TextPair(args) => compare::text_speed::calls::pair::run(args),
            Self::StorySearch(args) => compare::story_search::run(args),
            Self::StoryIndex(args) => compare::story_search::index::run(args),
            Self::StoryBuild(args) => compare::story_search::build::run(args),
            Self::StoryFilter(args) => compare::story_search::filter::run(args),
            Self::StoryEngines(args) => compare::story_search::engines::run(args),
            Self::Bundles(args) => compare::bundles::run(args),
            Self::Noise(args) => paired::run(args, paired::noise::PAIRED),
            Self::NoiseGrid { archive } => paired::grid::compare(archive, paired::noise::GRID),
            Self::Review(args) => paired::run(args, paired::REVIEW),
            Self::ReviewGrid { archive } => paired::grid::compare(archive, paired::grid::GRID),
            Self::Confidence(args) => compare::confidence::run(args),
            Self::Robust(args) => compare::robust::run(args),
            Self::Quartiles(args) => compare::quartiles::run(args),
            Self::Shuffles(args) => compare::shuffles::run(args),
            Self::Votes(args) => compare::votes::run(args),
        }
    }
}
