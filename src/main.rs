mod ensemble_cli;
mod history_cli;
mod multi_binary_cli;
mod report_cli;
mod text_cli;
mod time_cli;
mod wizard;
use anyhow::{Context, Result, ensure};
use clap::{Args, Parser, Subcommand};
use serde_json::json;
use std::path::{Path, PathBuf};
#[cfg(feature = "train")]
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use tabrivet::{
    BinaryThreshold, Calibrated, Calibration, ErrorCosts, IndexPrecision, NeighborOptions,
    Predictor, RetrievalOptions, Temperature, artifact, config::Config, data, device::Backend,
};
#[cfg(feature = "train")]
use tabrivet::{
    device,
    train::{self, Options},
};

#[derive(Parser)]
#[command(
    name = "tabrivet",
    version,
    after_help = "For recipe and input CSV paths, @data/ refers to the existing absolute directory in TABRIVET_DATA_ROOT."
)]
#[cfg_attr(
    not(feature = "train"),
    command(about = "Verify, evaluate and predict with tabular neural networks on CPU")
)]
#[cfg_attr(
    feature = "train",
    command(
        about = "Train and apply tabular neural networks in Rust",
        long_about = "Train, resume and evaluate neural networks on CSV files with YAML or TOML.\nResults go to stdout as JSON. Training progress goes to stderr."
    )
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[cfg(feature = "train")]
#[derive(Args)]
struct RunArgs {
    /// Override the configured device.
    #[arg(long, value_enum)]
    device: Option<Backend>,
    /// Pause after this many additional optimizer updates.
    #[arg(long)]
    max_steps: Option<u64>,
    /// Suppress training progress on stderr.
    #[arg(long, short)]
    quiet: bool,
}

#[cfg(feature = "train")]
impl RunArgs {
    fn options<'a>(&self, stop: &'a AtomicBool) -> Options<'a> {
        Options {
            device: self.device,
            max_steps: self.max_steps,
            interrupt: Some(stop),
            verbose: !self.quiet,
        }
    }
}

fn input_path() -> impl clap::builder::TypedValueParser<Value = PathBuf> {
    use clap::builder::{PathBufValueParser, TypedValueParser};
    PathBufValueParser::new().try_map(tabrivet::config::dataset_path)
}

#[derive(Args)]
struct Scoring {
    /// Path to best.safetensors or a checkpoint with current weights.
    model: PathBuf,
    /// Input CSV with a header. Use @data/ for paths under TABRIVET_DATA_ROOT.
    #[arg(value_parser = input_path())]
    input: PathBuf,
    #[arg(long, value_enum, default_value = "cpu")]
    device: Backend,
    #[arg(long, default_value_t = 512)]
    batch_size: usize,
    /// CPU compute threads. Match training for repeatable evaluation.
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(i32).range(1..=256))]
    threads: i32,
}

impl Scoring {
    fn predictor(&self) -> Result<Predictor> {
        // A fresh scoring process would otherwise inherit the host's thread count.
        // Keep process-wide settings out of library calls.
        #[cfg(feature = "torch")]
        {
            tch::set_num_threads(self.threads);
            Predictor::load(&self.model, self.device)
        }
        #[cfg(not(feature = "torch"))]
        Predictor::load(&self.model, self.device)?.with_threads(self.threads as usize)
    }

    fn upper(&self, path: &Path, lower: &Predictor) -> Result<Predictor> {
        let upper = Predictor::load(path, self.device)?;
        #[cfg(not(feature = "torch"))]
        let upper = upper.with_shared_threads(lower);
        #[cfg(feature = "torch")]
        let _ = lower; // LibTorch uses a process-wide thread budget.
        Ok(upper)
    }

    fn search_threads(&self) -> Option<usize> {
        // Native scoring already has a private pool. Torch only sets its
        // own thread count, so CPU search needs an explicit budget.
        cfg!(feature = "torch").then_some(self.threads as usize)
    }
}

fn index_limit(mib: usize) -> Result<usize> {
    mib.checked_mul(1 << 20).context("index budget overflow")
}

#[derive(Args)]
struct Retrieval {
    #[command(flatten)]
    scoring: Scoring,
    /// Optional catalog ID column. Indices are always included.
    #[arg(long)]
    item: Option<String>,
    /// Maximum matches per query.
    #[arg(long, default_value_t = 10)]
    top_k: usize,
    /// Logical limit for catalog embeddings, norms and IDs, in MiB.
    #[arg(long, default_value_t = 256)]
    max_index_mib: usize,
    /// Store coordinates as float32 or use approximate int8 cosines.
    #[arg(long, value_enum, default_value = "f32")]
    index_precision: IndexPrecision,
    /// New CSV file for matches in query and rank order.
    #[arg(long, short)]
    output: PathBuf,
}

impl Retrieval {
    fn run(self, queries: Option<(&Path, Option<&str>)>) -> Result<()> {
        let s = self.scoring;
        let options = RetrievalOptions {
            k: self.top_k,
            batch_size: s.batch_size,
            item: self.item.as_deref(),
            max_index_bytes: index_limit(self.max_index_mib)?,
            search_threads: s.search_threads(),
        };
        let start = std::time::Instant::now();
        let predictor = s.predictor()?;
        let report = match queries {
            Some((path, id)) => predictor.neighbors_batch_csv_with_precision(
                path,
                &s.input,
                &self.output,
                id,
                options,
                self.index_precision,
            )?,
            None => predictor.related_csv_with_precision(
                &s.input,
                &self.output,
                options,
                self.index_precision,
            )?,
        };
        let mut result = serde_json::to_value(report)?;
        result["index_precision"] = json!(self.index_precision);
        result["output"] = json!(self.output);
        result["model_content_sha256"] = json!(predictor.content_sha256());
        print_measured(result, start)
    }
}

#[derive(Args)]
struct ClassifyNeighbors {
    #[command(flatten)]
    scoring: Scoring,
    /// Labeled training CSV. Keep the query rows out of this file.
    #[arg(long, value_parser = input_path())]
    reference: PathBuf,
    /// Closest training rows to vote, capped at the reference size.
    #[arg(long, default_value_t = 3)]
    neighbors: usize,
    /// Fraction of probability mass from neighbors (0 = network, 1 = votes).
    #[arg(long, default_value_t = 0.5)]
    weight: f64,
    /// Search only when the network's top probability is below this value (0–1).
    #[arg(long)]
    search_below: Option<f64>,
    /// Keep network mass for classes missing from the entire reference.
    #[arg(long)]
    preserve_unrepresented: bool,
    /// Logical limit for reference embeddings, norms and labels, in MiB.
    #[arg(long, default_value_t = 256)]
    max_index_mib: usize,
    /// Use float32 or approximate int8 neighbors. The network stays full precision.
    #[arg(long, value_enum, default_value = "f32")]
    index_precision: IndexPrecision,
    /// Compare the network and blend on the same labeled query rows.
    #[arg(long, conflicts_with = "output")]
    compare: bool,
    /// New predictions CSV for labeled or unlabeled queries.
    #[arg(long, short, required_unless_present = "compare")]
    output: Option<PathBuf>,
}

impl ClassifyNeighbors {
    fn run(self) -> Result<()> {
        let s = self.scoring;
        let options = NeighborOptions {
            k: self.neighbors,
            weight: self.weight,
            batch_size: s.batch_size,
            max_index_bytes: index_limit(self.max_index_mib)?,
            search_threads: s.search_threads(),
        };
        let start = std::time::Instant::now();
        let predictor = s.predictor()?;
        let mut classifier = predictor.neighbor_classifier_with_precision(
            &self.reference,
            options,
            self.index_precision,
        )?;
        if let Some(cutoff) = self.search_below {
            classifier = classifier.with_search_below(cutoff)?;
        }
        if self.preserve_unrepresented {
            classifier = classifier.preserve_unrepresented();
        }
        let mut result = if let Some(output) = self.output {
            let rows = classifier.predict_csv(&s.input, &output)?;
            json!({ "rows": rows, "output": output })
        } else {
            serde_json::to_value(classifier.compare_csv(&s.input)?)?
        };
        result["model_content_sha256"] = json!(predictor.content_sha256());
        result["reference_sha256"] = json!(classifier.reference_sha256());
        result["reference_rows"] = json!(classifier.reference_rows());
        result["index_bytes"] = json!(classifier.index_bytes());
        result["index_precision"] = json!(classifier.index_precision());
        result["neighbors"] = json!(options.k);
        result["effective_neighbors"] = json!(options.k.min(classifier.reference_rows()));
        result["weight"] = json!(options.weight);
        result["search_below"] = json!(self.search_below);
        if self.preserve_unrepresented {
            result["preserve_unrepresented"] = json!(true);
            result["reference_support"] = json!(classifier.reference_support().flags());
            result["represented_classes"] = json!(classifier.reference_support().represented());
        }
        print_measured(result, start)
    }
}

#[derive(Args)]
struct Regions {
    /// Apply a saved calibration JSON for intervals or class sets.
    #[arg(long)]
    calibration: Option<PathBuf>,
    /// For paired intervals, supply the same upper quantile model used to calibrate.
    #[arg(long, requires = "calibration")]
    upper_model: Option<PathBuf>,
}

impl Regions {
    fn apply<T>(
        &self,
        scoring: &Scoring,
        model: &Predictor,
        path: &Path,
        action: impl FnOnce(Calibrated<'_>) -> Result<T>,
    ) -> Result<T> {
        let cutoff = Calibration::load(path)?;
        if let Some(file) = &self.upper_model {
            let upper = scoring.upper(file, model)?;
            action(model.calibrated_quantiles(&upper, &cutoff)?)
        } else {
            action(model.calibrated(&cutoff)?)
        }
    }
}

// Clap builds each derived enum in one stack frame in debug builds. Keep
// these groups separate for Windows' 1 MiB main stack, but expose flat names.
#[derive(Subcommand)]
enum Command {
    /// Fit or apply independent binary outputs with observation masks.
    #[command(subcommand)]
    MultiBinary(multi_binary_cli::Command),
    /// Create a YAML or TOML template, optionally with guided prompts.
    Init(wizard::Init),
    #[command(flatten)]
    Preparation(Preparation),
    #[cfg(feature = "train")]
    #[command(flatten)]
    Training(Training),
    #[command(flatten)]
    Assessment(Assessment),
    #[command(flatten)]
    Serving(Serving),
}

#[derive(Subcommand)]
enum Preparation {
    /// Plan chronological splits or write one window with optional checkpoint selection.
    TimeFolds(time_cli::Args),
    /// Count visible, delayed and missing binary labels at two time cutoffs.
    AuditLabels(time_cli::AuditLabels),
    /// Plan whole-group validation folds or write one training/validation split.
    GroupFolds {
        /// YAML or TOML recipe. Only data.train is required under data.
        #[arg(required_unless_present = "input", conflicts_with = "input")]
        config: Option<PathBuf>,
        /// Alternatively, split a raw CSV without a recipe.
        #[arg(long, requires = "group", value_parser = input_path())]
        input: Option<PathBuf>,
        /// Customer, subject or query ID. Defaults to the configured ranking group.
        #[arg(long)]
        group: Option<String>,
        /// Number of disjoint validation folds (2–1024).
        #[arg(long, default_value_t = 5)]
        folds: usize,
        /// Break ties among equal-size groups.
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Zero-based validation fold. Omit to preview all fold sizes.
        #[arg(long, requires = "output")]
        holdout: Option<usize>,
        /// New directory for train.csv, validation.csv and, for a recipe, config.yaml.
        #[arg(short, long, requires = "holdout")]
        output: Option<PathBuf>,
    },
    /// Probe the selected runtime with a forward and backward pass.
    #[cfg(feature = "train")]
    Doctor {
        #[arg(long, value_enum, default_value = "auto")]
        device: Backend,
    },
    /// Validate the YAML or TOML config and both CSV files without training.
    Check {
        config: PathBuf,
        /// Validate a fine-tuning split using this model's original preprocessing.
        #[arg(long)]
        from: Option<PathBuf>,
        /// Show zero-based training row IDs for this physical batch (1-based, ungrouped).
        #[arg(long, group = "preview")]
        preview_batch: Option<u64>,
        /// Show this ranking update's query, grades and ordered pairs (1-based).
        #[arg(long, group = "preview")]
        preview_query: Option<u64>,
        /// Epoch for --preview-batch or --preview-query (1-based; default 1).
        #[arg(long, requires = "preview")]
        epoch: Option<u32>,
    },
    /// Summarize training data and compare incoming features without fitting a model.
    Describe {
        config: PathBuf,
        /// Scan only the training vocabulary and report where an exact limit is crossed.
        #[arg(long, conflicts_with_all = ["compare", "correlate", "heatmap", "category_shift"])]
        vocabulary: bool,
        /// Compare this CSV instead of validation. Only feature columns are needed.
        #[arg(long, value_parser = input_path())]
        compare: Option<PathBuf>,
        /// Pearson correlations on training rows only (2–32 numeric names).
        #[arg(long, value_delimiter = ',', value_name = "COLUMNS")]
        correlate: Vec<String>,
        /// Write a new standalone SVG of the training correlations.
        #[arg(long, requires = "correlate", value_name = "FILE.svg")]
        heatmap: Option<PathBuf>,
        /// Plot categorical shifts before/after pooling and unseen shares (by bucket for hashed inputs).
        #[arg(long, value_name = "FILE.svg")]
        category_shift: Option<PathBuf>,
    },
    /// Score a training-only constant or a random ordering on labeled data.
    Baseline {
        config: PathBuf,
        /// Use this labeled CSV instead of validation.
        #[arg(long, value_parser = input_path())]
        compare: Option<PathBuf>,
    },
}

#[cfg(feature = "train")]
#[derive(Subcommand)]
enum Training {
    /// Start a new run with a YAML or TOML config.
    Train {
        config: PathBuf,
        /// New directory for model, checkpoints and logs. @run/ uses TABRIVET_RUN_ROOT.
        #[arg(long)]
        run: PathBuf,
        /// Fine-tune compatible weights and preprocessing with a fresh optimizer.
        #[arg(long)]
        from: Option<PathBuf>,
        #[command(flatten)]
        options: RunArgs,
    },
    /// Compare a full or sampled grid using the same model seeds for every trial.
    Tune {
        /// Base training recipe. The grid cannot change the splits or objective.
        config: PathBuf,
        /// YAML or TOML grid of settings and seeds. Accepts @data/ paths.
        #[arg(long)]
        grid: PathBuf,
        /// Override sample.trials while retaining the search seed and axes.
        #[arg(long)]
        trials: Option<usize>,
        /// Import a completed smaller sample into a new --run directory.
        #[arg(long, conflicts_with_all = ["dry_run", "resume"])]
        extend_from: Option<PathBuf>,
        /// Print the selected settings and fit count without training or writing files.
        #[arg(long, conflicts_with_all = ["run", "max_fits", "resume"])]
        dry_run: bool,
        /// Continue the identical unfinished search in --run.
        #[arg(long)]
        resume: bool,
        /// Pause after completing this many additional fits, without choosing a winner.
        #[arg(long)]
        max_fits: Option<usize>,
        /// Search directory. @run/ uses TABRIVET_RUN_ROOT. Must be new unless --resume is specified.
        #[arg(long, required_unless_present = "dry_run")]
        run: Option<PathBuf>,
    },
    /// Fit and score every time window, selecting each checkpoint on an earlier window.
    Backtest(time_cli::Backtest),
    /// Fit on whole-group complements; select epochs on the original validation CSV.
    CrossValidate {
        /// Fixed YAML or TOML training recipe. Only train is split.
        config: PathBuf,
        /// ID in both files. Ranking defaults to the configured query column.
        #[arg(long)]
        group: Option<String>,
        /// Number of sequential fits and held-out partitions (2–1024).
        #[arg(long, default_value_t = 5)]
        folds: usize,
        /// Order equal-size groups. The recipe sets the model seed.
        #[arg(long, default_value_t = 42)]
        split_seed: u64,
        /// Also weight held-out scores by this column (non-ranking only).
        #[arg(long)]
        weight_column: Option<String>,
        /// Also score with total weight one per held-out group (non-ranking only).
        #[arg(long, conflicts_with = "weight_column")]
        equal_groups: bool,
        /// Save out-of-fold.csv in source order, with one prediction per training row.
        #[arg(long)]
        out_of_fold: bool,
        /// New directory for splits, models and the complete report.
        #[arg(long)]
        run: PathBuf,
    },
    /// Continue a run using its saved optimizer, data order and counters.
    Resume {
        /// Existing run directory. @run/ uses TABRIVET_RUN_ROOT.
        run: PathBuf,
        /// Extend the total epoch limit.
        #[arg(long)]
        epochs: Option<u32>,
        #[command(flatten)]
        options: RunArgs,
    },
}

#[derive(Subcommand)]
enum Assessment {
    /// Compare up to 256 stopping rules on a saved run without retraining.
    PreviewStopping(report_cli::PreviewStopping),
    /// Score exported values or class probabilities, optionally with row weights.
    ScorePredictions(report_cli::ScorePredictions),
    /// Score exported ranking predictions at several cutoffs, including MAP and NDCG.
    ScoreRanking(report_cli::ScoreRanking),
    /// Rescore a saved backtest or grouped export against the original training CSV.
    ScoreFolds(report_cli::ScoreFolds),
    /// Score a labeled CSV in bounded batches. Classifier charts and --group-by imply --detailed.
    #[command(group(clap::ArgGroup::new("other_metrics")
        .args(["calibration", "threshold", "top_k"])
        .conflicts_with("Diagnostics")))]
    Evaluate {
        #[command(flatten)]
        scoring: Scoring,
        #[command(flatten)]
        regions: Regions,
        /// Add classifier diagnostics or ranking metrics at k = 1, 3, 5 and 10.
        #[arg(long, conflicts_with = "calibration")]
        detailed: bool,
        #[command(flatten)]
        diagnostics: report_cli::Diagnostics,
        /// Weight summary metrics by a separate CSV column (non-ranking only).
        #[arg(long, value_name = "COLUMN", conflicts_with_all = [
            "other_metrics", "Diagnostics", "detailed", "temperature"
        ])]
        weight_column: Option<String>,
        /// Ranking only: report up to 64 list sizes in one pass (e.g. 1,5,20).
        #[arg(long, value_delimiter = ',', conflicts_with_all = ["calibration", "threshold"])]
        top_k: Vec<usize>,
        /// Compare a saved binary decision rule with the default on fresh rows.
        #[arg(long, conflicts_with_all = ["calibration", "detailed"])]
        threshold: Option<PathBuf>,
        /// Evaluate a temperature-scaled classifier, optionally with --detailed.
        #[arg(long, conflicts_with_all = ["calibration", "threshold", "top_k"])]
        temperature: Option<PathBuf>,
    },
    /// Blend class probabilities with labels from the closest training embeddings.
    ClassifyNeighbors(ClassifyNeighbors),
    /// Search text, classify messages, export embeddings and explain predictions.
    #[command(subcommand)]
    Text(text_cli::Action),
    /// Fit sparse next-event counts using a classifier recipe's training CSV.
    FitHistory(history_cli::Fit),
    /// Predict next events from saved counts, optionally mixed with a network.
    PredictHistory(history_cli::Predict),
    /// Fit a temperature on a separate labeled CSV. Shared classifiers scale the mean.
    Temperature {
        #[command(flatten)]
        scoring: Scoring,
        /// New temperature JSON bound to the exact classifier.
        #[arg(long, short)]
        output: PathBuf,
    },
    /// Select a binary decision rule on labeled rows, reserving test data.
    Threshold {
        #[command(flatten)]
        scoring: Scoring,
        /// Cost per false alarm, in the same units as a miss.
        #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..))]
        false_positive_cost: u32,
        /// Cost per missed positive.
        #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..))]
        false_negative_cost: u32,
        /// New JSON rule bound to this binary model.
        #[arg(long, short)]
        output: PathBuf,
    },
    /// Fit intervals or class sets using a separate labeled calibration CSV.
    Calibrate {
        #[command(flatten)]
        scoring: Scoring,
        /// Requested coverage as a whole percentage (1–99).
        #[arg(long, default_value_t = 90, value_parser = clap::value_parser!(u8).range(1..=99))]
        coverage: u8,
        /// Learn a variable-width interval. The positional model must be the lower quantile.
        #[arg(long)]
        upper_model: Option<PathBuf>,
        /// New calibration JSON bound to the exact model or pair.
        #[arg(long, short)]
        output: PathBuf,
    },
    /// Measure scoring latency, end-to-end CSV throughput and peak process RAM.
    Benchmark {
        #[command(flatten)]
        scoring: Scoring,
        /// Whole-file passes (1–1000). Percentiles include every timed batch.
        #[arg(long, default_value_t = 1)]
        passes: usize,
        /// Include temperature scaling when decoding classifier probabilities.
        #[arg(long)]
        temperature: Option<PathBuf>,
    },
    /// Measure the validation loss change when each input is masked or shuffled.
    Importance {
        #[command(flatten)]
        scoring: Scoring,
        /// Shuffle each feature or requested group this many times (1–100) instead of masking.
        #[arg(long)]
        permutations: Option<usize>,
        /// Test only these inputs together, e.g. weight,horsepower. Repeat to compare groups.
        #[arg(long, requires = "permutations", value_name = "COLUMNS")]
        shuffle_group: Vec<String>,
        /// Row sampling and shuffle seed (default 42).
        #[arg(long, requires = "permutations")]
        seed: Option<u64>,
        /// Maximum rows in the uniform sample. Ranking uses every query.
        #[arg(long, requires = "permutations")]
        sample_rows: Option<usize>,
    },
}

#[derive(Subcommand)]
enum Serving {
    /// Write a new CSV of predictions in input order.
    Predict {
        #[command(flatten)]
        scoring: Scoring,
        #[command(flatten)]
        regions: Regions,
        /// Classifier only: write the k highest-scoring class IDs and their probabilities.
        #[arg(long, conflicts_with = "calibration")]
        top_k: Option<usize>,
        /// Apply a saved binary decision rule, keeping the model probabilities.
        #[arg(long, conflicts_with_all = ["calibration", "top_k"])]
        threshold: Option<PathBuf>,
        /// Scale class probabilities with a saved temperature, including for --top-k.
        #[arg(long, conflicts_with_all = ["calibration", "threshold"])]
        temperature: Option<PathBuf>,
        /// Export one zero-based shared member instead of the combined prediction.
        #[cfg(not(feature = "torch"))]
        #[arg(long, conflicts_with_all = ["calibration", "threshold", "temperature", "top_k"])]
        member: Option<usize>,
        /// Output CSV, must not exist.
        #[arg(long, short)]
        output: PathBuf,
    },
    /// Average CPU predictions from independent fits. Omit -o to evaluate labeled rows.
    Ensemble(ensemble_cli::Options),
    /// Write fitted input features before the network to a new CSV.
    Transform {
        #[command(flatten)]
        scoring: Scoring,
        #[arg(long, short)]
        output: PathBuf,
    },
    /// Write last-hidden-layer embeddings in input order.
    Embed {
        #[command(flatten)]
        scoring: Scoring,
        #[arg(long, short)]
        output: PathBuf,
    },
    /// Find the closest candidate rows to a single query by embedding cosine.
    Neighbors {
        #[command(flatten)]
        scoring: Scoring,
        /// One-row CSV using the model's feature columns.
        #[arg(long, value_parser = input_path())]
        query: PathBuf,
        /// Candidate ID column in the input CSV.
        #[arg(long)]
        item: String,
        #[arg(long, default_value_t = 10)]
        top_k: usize,
    },
    /// Index the input catalog once and stream matches for a CSV of queries.
    NeighborsBatch {
        #[command(flatten)]
        retrieval: Retrieval,
        /// One or more rows with the model's feature columns.
        #[arg(long, value_parser = input_path())]
        query: PathBuf,
        /// Optional ID column in the query CSV.
        #[arg(long)]
        query_id: Option<String>,
    },
    /// Find the closest other rows for each catalog item by embedding cosine.
    Related(Retrieval),
    /// Rank candidate items within each sorted query or user group.
    #[command(visible_alias = "rank")]
    Recommend {
        #[command(flatten)]
        scoring: Scoring,
        /// Group column. Defaults to the fitted ranking query column.
        #[arg(long)]
        group: Option<String>,
        /// Column identifying each candidate.
        #[arg(long)]
        item: String,
        #[arg(long, default_value_t = 10)]
        top_k: usize,
        #[arg(long, short)]
        output: PathBuf,
    },
    /// Verify a tabular model and display its profile and any training state. For text use `text inspect`.
    Inspect { model: PathBuf },
    /// Count incoming values clipped by a model's fitted numeric ramps, without labels.
    AuditRamps {
        /// Tabular prediction bundle or training checkpoint.
        model: PathBuf,
        /// Feature CSV with a header. Use @data/ for paths under TABRIVET_DATA_ROOT.
        #[arg(value_parser = input_path())]
        input: PathBuf,
    },
}

#[cfg(feature = "train")]
fn interrupt_flag() -> Result<Arc<AtomicBool>> {
    let stop = Arc::new(AtomicBool::new(false));
    let signal = Arc::clone(&stop);
    ctrlc::set_handler(move || signal.store(true, Ordering::Relaxed))?;
    Ok(stop)
}

fn print_json(value: &impl serde::Serialize) -> Result<()> {
    use std::io::Write;
    // Large grouped reports can contain a million confusion cells. Stream
    // completed reports instead of keeping a second, formatted copy in RAM.
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    serde_json::to_writer_pretty(&mut out, value)?;
    writeln!(out)?;
    out.flush()?;
    Ok(())
}

// Validate chart destinations before a potentially large scan. Each SVG
// also uses a no-clobber atomic write in case the destination changes.
fn chart_output(path: &Path) -> Result<PathBuf> {
    ensure!(
        !path.try_exists()?,
        "{} exists, choose a new output",
        path.display()
    );
    let dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let name = path.file_name().context("expected a chart filename")?;
    let parent = dir
        .canonicalize()
        .with_context(|| format!("opening chart directory {}", dir.display()))?;
    ensure!(parent.is_dir(), "expected a directory: {}", dir.display());
    Ok(parent.join(name))
}

fn print_measured(report: impl serde::Serialize, start: std::time::Instant) -> Result<()> {
    #[derive(serde::Serialize)]
    struct Summary<T> {
        #[serde(flatten)]
        report: T,
        elapsed_seconds: f64,
        #[serde(flatten)]
        memory: tabrivet::ProcessMemory,
    }
    print_json(&Summary {
        report,
        elapsed_seconds: start.elapsed().as_secs_f64(),
        memory: tabrivet::ProcessMemory::capture(),
    })
}

// Derive positions instead of persisting a second copy in the model.
fn piecewise_layout(profile: &data::Profile) -> Option<serde_json::Value> {
    if profile.piecewise_edges.is_empty() {
        return None;
    }
    let columns: Vec<_> = profile
        .numeric_inputs()
        .filter(|n| n.edges.is_some())
        .map(|n| {
            json!({
                "name": n.name, "requested": profile.schema.piecewise_bins[n.name],
                "start": n.values.start, "width": n.values.len(), "missing": n.missing
            })
        })
        .collect();
    Some(json!({
        "inputs": profile.inputs(), "parameters": profile.parameter_count(), "columns": columns
    }))
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Command::MultiBinary(command) => command.run(),
        Command::Init(options) => print_json(&options.write()?),
        Command::Preparation(command) => prepare(command),
        #[cfg(feature = "train")]
        Command::Training(command) => fit(command),
        Command::Assessment(command) => assess(command),
        Command::Serving(command) => serve(command),
    }
}

fn prepare(command: Preparation) -> Result<()> {
    match command {
        Preparation::TimeFolds(args) => args.run(),
        Preparation::AuditLabels(args) => args.run(),
        Preparation::GroupFolds {
            config,
            input,
            group,
            folds,
            seed,
            holdout,
            output,
        } => {
            let start = std::time::Instant::now();
            let plan = if let Some(path) = config {
                data::CsvFolds::from_recipe(path, group.as_deref(), folds, seed)?
            } else {
                data::CsvFolds::from_csv(
                    &input.context("missing --input")?,
                    &group.context("missing --group")?,
                    folds,
                    seed,
                )?
            };
            let mut report = serde_json::to_value(plan.summary())?;
            if let (Some(id), Some(dir)) = (holdout, output) {
                plan.write(id, &dir)?;
                report["holdout"] = json!(id);
                report["output"] = json!(dir);
            }
            print_measured(report, start)
        }
        #[cfg(feature = "train")]
        Preparation::Doctor { device } => print_json(&device::doctor(device)?),
        Preparation::Check {
            config,
            from,
            preview_batch,
            preview_query,
            epoch,
        } => {
            let config = Config::load(&config)?;
            let start = std::time::Instant::now();
            let inspection = if let Some(path) = from {
                data::inspect_from(&config, &artifact::inspect(&path)?.header.profile)?
            } else {
                data::inspect(&config)?
            };
            #[derive(serde::Serialize)]
            #[serde(untagged)]
            enum Preview {
                Batch(data::BatchPreview),
                Query(data::QueryPreview),
            }
            #[derive(serde::Serialize)]
            struct Check {
                #[serde(flatten)]
                inspection: data::Inspection,
                #[serde(skip_serializing_if = "Option::is_none")]
                piecewise_layout: Option<serde_json::Value>,
                #[serde(skip_serializing_if = "Option::is_none")]
                preview: Option<Preview>,
            }
            let epoch = epoch.unwrap_or(1);
            let preview = if let Some(query) = preview_query {
                Some(Preview::Query(
                    inspection.preview_query(&config, epoch, query)?,
                ))
            } else {
                preview_batch
                    .map(|batch| {
                        inspection
                            .preview_batch(&config.training, epoch, batch)
                            .map(Preview::Batch)
                    })
                    .transpose()?
            };
            print_measured(
                Check {
                    piecewise_layout: piecewise_layout(&inspection.profile),
                    inspection,
                    preview,
                },
                start,
            )
        }
        Preparation::Describe {
            config,
            vocabulary,
            compare,
            correlate,
            heatmap,
            category_shift,
        } => {
            if vocabulary {
                let start = std::time::Instant::now();
                return match data::VocabularyReport::from_recipe(&config) {
                    Ok(report) => print_measured(report, start),
                    Err(error) => {
                        if let Some(limit) = error.downcast_ref::<data::VocabularyBudgetExceeded>()
                        {
                            print_measured(limit, start)?;
                        }
                        Err(error)
                    }
                };
            }
            let config = Config::load(&config)?;
            ensure!(
                category_shift.is_none() || !config.schema.categorical.is_empty(),
                "category shift chart needs a categorical input"
            );
            let heatmap = heatmap.as_deref().map(chart_output).transpose()?;
            let category_shift = category_shift.as_deref().map(chart_output).transpose()?;
            ensure!(
                heatmap.is_none() || heatmap != category_shift,
                "choose distinct chart paths"
            );
            let names = correlate.iter().map(String::as_str).collect::<Vec<_>>();
            let start = std::time::Instant::now();
            let report = data::describe_csv(
                &config.schema,
                &config.data.train,
                compare.as_deref().unwrap_or(&config.data.validation),
                &names,
            )?;
            if let Some(path) = heatmap {
                report.save_heatmap(&path)?;
            }
            if let Some(path) = category_shift {
                report.save_category_shift(&path)?;
            }
            print_measured(report, start)
        }
        Preparation::Baseline { config, compare } => {
            let mut config = Config::load(&config)?;
            if let Some(path) = compare {
                config.data.validation = path;
            }
            let start = std::time::Instant::now();
            print_measured(data::baseline(&config)?, start)
        }
    }
}

#[cfg(feature = "train")]
fn fit(command: Training) -> Result<()> {
    let result = match command {
        Training::Train {
            config,
            run,
            from,
            options,
        } => serde_json::to_value(train::train(
            &Config::load(&config)?,
            &run,
            from.as_deref(),
            options.options(interrupt_flag()?.as_ref()),
        )?)?,
        Training::Tune {
            config,
            grid,
            trials,
            extend_from,
            run,
            resume,
            max_fits,
            ..
        } => {
            let mut grid = tabrivet::Grid::load(&grid)?;
            if let Some(n) = trials {
                grid = grid.with_trials(n)?;
            }
            let base = Config::load(&config)?;
            let Some(run) = run else {
                return print_json(&grid.plan(&base)?);
            };
            let stop = interrupt_flag()?;
            let options = tabrivet::TuningOptions {
                resume,
                max_fits,
                interrupt: Some(&stop),
            };
            let result = match extend_from {
                Some(source) => grid.extend_from(&base, &source, &run, options)?,
                None => grid.run_with(&base, &run, options)?,
            };
            return print_json(&result);
        }
        Training::Backtest(args) => return args.run(),
        Training::CrossValidate {
            config,
            group,
            folds,
            split_seed,
            weight_column,
            equal_groups,
            out_of_fold,
            run,
        } => {
            let options = tabrivet::FoldOptions {
                group: group.as_deref(),
                folds,
                split_seed,
                weight_column: weight_column.as_deref(),
            };
            let recipe = Config::load(&config)?;
            let outputs = tabrivet::FoldOutputs {
                equal_groups,
                out_of_fold,
            };
            let report =
                options.run_with(&recipe, &run, outputs, Some(interrupt_flag()?.as_ref()))?;
            return print_json(&report);
        }
        Training::Resume {
            run,
            epochs,
            options,
        } => serde_json::to_value(train::resume(
            &run,
            epochs,
            options.options(interrupt_flag()?.as_ref()),
        )?)?,
    };
    print_json(&result)
}

fn assess(command: Assessment) -> Result<()> {
    let result = match command {
        Assessment::PreviewStopping(options) => return options.run(),
        Assessment::ScorePredictions(options) => return options.run(),
        Assessment::ScoreRanking(options) => return options.run(),
        Assessment::ScoreFolds(options) => return options.run(),
        Assessment::ClassifyNeighbors(options) => return options.run(),
        Assessment::Text(options) => return options.run(),
        Assessment::FitHistory(options) => return options.run(),
        Assessment::PredictHistory(options) => return options.run(),
        Assessment::Evaluate {
            scoring: s,
            regions,
            detailed,
            diagnostics,
            weight_column,
            mut top_k,
            threshold,
            temperature,
        } => {
            let diagnostics = diagnostics.prepare()?;
            let predictor = s.predictor()?;
            if let Some(column) = weight_column {
                let start = std::time::Instant::now();
                let mut result = serde_json::to_value(predictor.evaluate_weighted(
                    &s.input,
                    &column,
                    s.batch_size,
                )?)?;
                result["weight_column"] = json!(column);
                result["model_content_sha256"] = json!(predictor.content_sha256());
                return print_measured(result, start);
            }
            let task = predictor.profile().schema.task;
            let review_percent = diagnostics.percentages();
            ensure!(
                review_percent.is_empty() || task == tabrivet::Task::Binary,
                "review budgets require a binary classifier"
            );
            if let Some(column) = diagnostics.group_by.as_deref() {
                let report = if let Some(path) = temperature {
                    let fitted = Temperature::load(&path)?;
                    predictor
                        .temperature_scaled(&fitted)?
                        .grouped_classification_report(
                            &s.input,
                            column,
                            s.batch_size,
                            review_percent,
                        )?
                } else {
                    predictor.grouped_classification_report(
                        &s.input,
                        column,
                        s.batch_size,
                        review_percent,
                    )?
                };
                diagnostics.save_grouped(&report)?;
                return print_json(&report);
            }
            ensure!(
                !diagnostics.requested() || task.is_classification(),
                "reliability chart requires a binary or multiclass classifier"
            );
            let detailed = detailed || diagnostics.requested();
            let classifier = |report: tabrivet::ClassificationReport| -> Result<_> {
                diagnostics.save(&report)?;
                Ok(serde_json::to_value(report)?)
            };
            if let Some(path) = threshold {
                let rule = BinaryThreshold::load(&path)?;
                return print_json(
                    &predictor
                        .thresholded(&rule)?
                        .evaluate(&s.input, s.batch_size)?,
                );
            } else if let Some(path) = temperature {
                let fitted = Temperature::load(&path)?;
                let scaled = predictor.temperature_scaled(&fitted)?;
                if detailed {
                    classifier(scaled.classification_report_with_review(
                        &s.input,
                        s.batch_size,
                        review_percent,
                    )?)?
                } else {
                    serde_json::to_value(scaled.evaluate(&s.input, s.batch_size)?)?
                }
            } else if let Some(path) = &regions.calibration {
                serde_json::to_value(regions.apply(&s, &predictor, path, |view| {
                    view.evaluate(&s.input, s.batch_size)
                })?)?
            } else if !top_k.is_empty() || detailed && task == tabrivet::Task::Ranking {
                if top_k.is_empty() {
                    top_k.extend_from_slice(tabrivet::RankingReport::DEFAULT_CUTOFFS);
                }
                serde_json::to_value(predictor.ranking_report(&s.input, s.batch_size, &top_k)?)?
            } else if detailed {
                classifier(predictor.classification_report_with_review(
                    &s.input,
                    s.batch_size,
                    review_percent,
                )?)?
            } else {
                serde_json::to_value(predictor.evaluate(&s.input, s.batch_size)?)?
            }
        }
        Assessment::Temperature { scoring: s, output } => {
            let model = s.predictor()?;
            let start = std::time::Instant::now();
            let (temperature, fit) = model.fit_temperature(&s.input, s.batch_size)?;
            let elapsed_seconds = start.elapsed().as_secs_f64();
            temperature.save(&output)?;
            let memory = tabrivet::ProcessMemory::capture();
            json!({
                "output": output, "temperature": temperature, "fit": fit,
                "elapsed_seconds": elapsed_seconds, "peak_rss_bytes": memory.peak_rss_bytes,
                "peak_rss_mib": memory.peak_rss_mib,
            })
        }
        Assessment::Threshold {
            scoring: s,
            false_positive_cost,
            false_negative_cost,
            output,
        } => {
            let costs = ErrorCosts {
                false_positive: false_positive_cost,
                false_negative: false_negative_cost,
            };
            let (rule, selection) =
                s.predictor()?
                    .select_threshold(&s.input, s.batch_size, costs)?;
            rule.save(&output)?;
            // Serialize directly: exact total costs can exceed Value's u64.
            #[derive(serde::Serialize)]
            struct Selected {
                output: PathBuf,
                threshold: BinaryThreshold,
                selection: tabrivet::DecisionReport,
            }
            return print_json(&Selected {
                output,
                threshold: rule,
                selection,
            });
        }
        Assessment::Calibrate {
            scoring: s,
            coverage,
            upper_model,
            output,
        } => {
            let model = s.predictor()?;
            let calibration = if let Some(file) = upper_model {
                let upper = s.upper(&file, &model)?;
                model.calibrate_quantiles(&upper, &s.input, s.batch_size, coverage)?
            } else {
                model.calibrate(&s.input, s.batch_size, coverage)?
            };
            calibration.save(&output)?;
            json!({"output":output, "calibration":calibration})
        }
        Assessment::Benchmark {
            scoring: s,
            passes,
            temperature,
        } => {
            let start = std::time::Instant::now();
            let predictor = s.predictor()?;
            let fitted = temperature.as_deref().map(Temperature::load).transpose()?;
            let scaled = fitted
                .as_ref()
                .map(|t| predictor.temperature_scaled(t))
                .transpose()?;
            let load_us = start.elapsed().as_secs_f64() * 1e6;
            let timings = if let Some(view) = scaled {
                view.benchmark(&s.input, s.batch_size, passes)?
            } else {
                predictor.benchmark(&s.input, s.batch_size, passes)?
            };
            let mut result = json!({
                "engine": if cfg!(feature = "torch") { "torch" } else { "rust" },
                "device": s.device.resolve()?, "threads": s.threads,
                "content_sha256": predictor.content_sha256(),
                "model_bytes": s.model.metadata()?.len(), "load_us": load_us,
                "timings": timings
            });
            if let (Some(path), Some(t)) = (temperature, fitted) {
                result["temperature"] = t.value().into();
                result["temperature_bytes"] = path.metadata()?.len().into();
            }
            result
        }
        Assessment::Importance {
            scoring: s,
            permutations,
            shuffle_group,
            seed,
            sample_rows,
        } => {
            let model = s.predictor()?;
            if let Some(repeats) = permutations {
                let options = tabrivet::PermutationOptions {
                    repeats,
                    seed: seed.unwrap_or(42),
                    sample_rows,
                };
                if shuffle_group.is_empty() {
                    serde_json::to_value(model.permutation_importance(
                        &s.input,
                        s.batch_size,
                        options,
                    )?)?
                } else {
                    let groups = shuffle_group
                        .iter()
                        .map(|spec| spec.split(',').map(str::trim).collect::<Vec<_>>())
                        .collect::<Vec<_>>();
                    let groups = groups.iter().map(Vec::as_slice).collect::<Vec<_>>();
                    serde_json::to_value(model.grouped_permutation_importance(
                        &s.input,
                        s.batch_size,
                        options,
                        &groups,
                    )?)?
                }
            } else {
                serde_json::to_value(model.importance(&s.input, s.batch_size)?)?
            }
        }
    };
    print_json(&result)
}

fn serve(command: Serving) -> Result<()> {
    let result = match command {
        Serving::AuditRamps { model, input } => {
            let start = std::time::Instant::now();
            let info = artifact::inspect(&model)?;
            let mut report = serde_json::to_value(info.header.profile.audit_ramps(&input)?)?;
            report["content_sha256"] = info.content_sha256.into();
            return print_measured(report, start);
        }
        Serving::Inspect { model } => {
            let info = artifact::inspect(&model)?;
            let layout = piecewise_layout(&info.header.profile);
            let mut report = serde_json::to_value(info)?;
            if let Some(layout) = layout {
                report["piecewise_layout"] = layout;
            }
            report
        }
        Serving::Predict {
            scoring: s,
            output,
            regions,
            top_k,
            threshold,
            temperature,
            #[cfg(not(feature = "torch"))]
            member,
        } => {
            let start = std::time::Instant::now();
            let predictor = s.predictor()?;
            let load = start.elapsed().as_secs_f64();
            let begin = std::time::Instant::now();
            let rows = if let Some(path) = threshold {
                let rule = BinaryThreshold::load(&path)?;
                predictor
                    .thresholded(&rule)?
                    .predict_csv(&s.input, &output, s.batch_size)?
            } else if let Some(path) = temperature {
                let fitted = Temperature::load(&path)?;
                let scaled = predictor.temperature_scaled(&fitted)?;
                if let Some(k) = top_k {
                    scaled.top_classes_csv(&s.input, &output, s.batch_size, k)?
                } else {
                    scaled.predict_csv(&s.input, &output, s.batch_size)?
                }
            } else if let Some(path) = &regions.calibration {
                regions.apply(&s, &predictor, path, |view| {
                    view.predict_csv(&s.input, &output, s.batch_size)
                })?
            } else if let Some(k) = top_k {
                predictor.top_classes_csv(&s.input, &output, s.batch_size, k)?
            } else {
                #[cfg(not(feature = "torch"))]
                if let Some(j) = member {
                    predictor.predict_member_csv(j, &s.input, &output, s.batch_size)?
                } else {
                    predictor.predict_csv(&s.input, &output, s.batch_size)?
                }
                #[cfg(feature = "torch")]
                {
                    predictor.predict_csv(&s.input, &output, s.batch_size)?
                }
            };
            let predict = begin.elapsed().as_secs_f64();
            let mut report = json!({
                "rows": rows, "output": output, "load_seconds": load, "predict_seconds": predict,
                "model_content_sha256": predictor.content_sha256(),
                "batch_size": s.batch_size, "threads": s.threads,
            });
            if predictor.profile().model.shared_members > 1 {
                report["shared_members"] = json!(predictor.profile().model.shared_members);
                #[cfg(not(feature = "torch"))]
                if let Some(j) = member {
                    report["member"] = json!(j);
                }
            }
            return print_measured(report, start);
        }
        Serving::Ensemble(options) => return options.run(),
        Serving::Transform { scoring: s, output } => {
            let predictor = s.predictor()?;
            let start = std::time::Instant::now();
            let rows = predictor.transform_csv(&s.input, &output, s.batch_size)?;
            let elapsed = start.elapsed().as_secs_f64();
            let memory = tabrivet::ProcessMemory::capture();
            json!({
                "rows": rows, "dimensions": predictor.profile().inputs(), "output": output,
                "model_content_sha256": predictor.content_sha256(), "elapsed_seconds": elapsed,
                "peak_rss_bytes": memory.peak_rss_bytes, "peak_rss_mib": memory.peak_rss_mib,
            })
        }
        Serving::Embed { scoring: s, output } => {
            let predictor = s.predictor()?;
            let rows = predictor.embed_csv(&s.input, &output, s.batch_size)?;
            json!({"rows":rows,"dimensions":predictor.profile().model.width,"output":output})
        }
        Serving::Neighbors {
            scoring: s,
            query,
            item,
            top_k,
        } => {
            let hits =
                s.predictor()?
                    .neighbors_csv(&query, &s.input, &item, top_k, s.batch_size)?;
            json!({"neighbors": hits})
        }
        Serving::NeighborsBatch {
            retrieval,
            query,
            query_id,
        } => {
            return retrieval.run(Some((&query, query_id.as_deref())));
        }
        Serving::Related(retrieval) => return retrieval.run(None),
        Serving::Recommend {
            scoring: s,
            group,
            item,
            top_k,
            output,
        } => {
            let predictor = s.predictor()?;
            let group = group
                .as_deref()
                .or(predictor.profile().schema.group.as_deref())
                .ok_or_else(|| anyhow::anyhow!("provide --group for a non-ranking model"))?;
            let rows =
                predictor.recommend_csv(&s.input, &output, s.batch_size, group, &item, top_k)?;
            json!({"rows":rows,"output":output})
        }
    };
    print_json(&result)
}

#[test]
fn debug_parser_leaves_room_on_a_windows_main_stack() {
    // Leave headroom for the runtime and main. Parsing any subcommand
    // constructs the entire tree, including the nested text commands.
    std::thread::Builder::new()
        .stack_size(768 * 1024)
        .spawn(|| {
            Cli::try_parse_from(["tabrivet", "inspect", "model.safetensors"]).unwrap();
        })
        .unwrap()
        .join()
        .unwrap();
}
