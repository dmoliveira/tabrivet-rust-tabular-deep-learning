//! Cargo entry point for repository workflows. The library has no dependency
//! on these downloads, documentation tools or benchmark drivers.
mod candidates;
mod cgroup;
mod compare;
mod datasets;
mod install;
mod manual;
mod replay;
mod scan;

use anyhow::{Context, Result, ensure};
use clap::{CommandFactory, Parser, Subcommand};
use serde_json::Value;
use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
};

#[derive(Parser)]
#[command(name = "cargo xtask", about = "TabRivet repository tools")]
struct Args {
    #[command(subcommand)]
    action: Action,
}

#[derive(Subcommand)]
enum Action {
    /// Check formatting, Clippy, training, inference and the benchmark evidence.
    Check,
    /// Test the installed optional backend, including the Windows release ABI.
    TestTorch,
    /// Check the lockfile with cargo-audit on PATH or in .deps/bin.
    Audit,
    /// Show the Cargo shortcuts and available Rust workflows.
    Targets,
    /// Fit and score one bundled Iris classifier.
    Demo,
    /// Run the translated quickstart commands and check their results offline.
    Guide,
    /// Prepare the verified UCI Bike Sharing splits and training recipes.
    Bike {
        #[arg(default_value = "data/bike")]
        directory: PathBuf,
    },
    /// Rebuild the four-way Abalone and Banknote splits from verified UCI archives.
    CalibrationData {
        #[arg(default_value = "data/calibration")]
        directory: PathBuf,
    },
    /// Rebuild or verify the four UCI Letter Recognition splits.
    Letters {
        #[arg(default_value = "data/recognition")]
        directory: PathBuf,
    },
    /// Rebuild UCI handwritten digits, retaining the original writer-held-out test set.
    Digits {
        #[arg(default_value = "data/recognition")]
        directory: PathBuf,
    },
    /// Prepare one-hour-ahead forecasts from the UCI appliance meter.
    Energy {
        #[arg(default_value = "data/signals")]
        directory: PathBuf,
    },
    /// Rebuild or verify UCI Airfoil Self-Noise, keeping each frequency sweep intact.
    Airfoil {
        #[arg(default_value = "data/acoustics")]
        directory: PathBuf,
    },
    /// Summarize UCI smartphone sensor windows and hold out whole people.
    Motion {
        #[arg(default_value = "data/signals")]
        directory: PathBuf,
    },
    /// Prepare UCI News headlines in time order, excluding earlier stories and near copies.
    News {
        #[arg(default_value = "data/text")]
        directory: PathBuf,
        /// Also decode the July–August 2014 test period.
        #[arg(long)]
        include_test: bool,
    },
    /// Group movie and product review sentences by their bag of words.
    Sentences {
        #[arg(default_value = "data/text")]
        directory: PathBuf,
        /// Also decode held-out source labels and the Yelp target domain.
        #[arg(long)]
        include_test: bool,
    },
    /// Group equal UCI Spambase message features before splitting.
    Spam {
        #[arg(default_value = "data/review")]
        directory: PathBuf,
    },
    /// Preserve call order and remove post-call fields from UCI Bank Marketing.
    Bank {
        #[arg(default_value = "data/review")]
        directory: PathBuf,
    },
    /// Prepare or verify chronological daily rental counts for Poisson regression.
    DailyBikes {
        #[arg(default_value = "data/daily")]
        directory: PathBuf,
    },
    /// Rebuild or verify UCI restaurant ratings split by diner.
    Restaurants {
        #[arg(default_value = "data/dining")]
        directory: PathBuf,
    },
    /// Rebuild the Online Retail product catalog and purchase history.
    Retail {
        #[arg(default_value = "data/shopping")]
        directory: PathBuf,
        /// Keep every product with a known description before April in retail-full/.
        #[arg(long)]
        all_items: bool,
    },
    /// Rebuild or verify next-section predictions from the UCI MSNBC click log.
    Msnbc {
        #[arg(default_value = "data/clicks")]
        directory: PathBuf,
    },
    /// Rebuild or verify the UCI Microsoft Web hidden-area recommendation task.
    Msweb {
        #[arg(default_value = "data/web")]
        directory: PathBuf,
    },
    /// Prepare the ordered AI4I rare-event splits without IDs or failure modes.
    Maintenance {
        #[arg(default_value = "data/industry")]
        directory: PathBuf,
    },
    /// Compare interrupted and continuous training on generated data.
    Replay(replay::Args),
    /// Measure CSV analysis with and without training correlations in fresh processes.
    Scan {
        /// A training recipe with labeled training and validation splits.
        config: PathBuf,
        /// Choose 2–32 numeric columns, e.g. horsepower,weight,year,mpg.
        #[arg(long, value_name = "COLUMNS")]
        correlate: String,
    },
    /// Check dense, streamed and sparse retail shortlists in fresh processes.
    Candidates {
        /// Prepared catalog and events. Use data/shopping/retail-full after retail --all-items.
        #[arg(default_value = "examples/retail")]
        directory: PathBuf,
    },
    /// Compare dense and sparse co-purchase graphs with 10 and 50 neighbors.
    Related {
        /// Prepared catalog and events. Use data/shopping/retail-full after retail --all-items.
        #[arg(default_value = "examples/retail")]
        directory: PathBuf,
    },
    /// Compare text, shared buyers and hybrid recommendations in three time windows.
    Hybrid {
        /// Prepared catalog and events. Use data/shopping/retail-full after retail --all-items.
        #[arg(default_value = "examples/retail")]
        directory: PathBuf,
    },
    /// Compare reusable hybrid retrieval with separate matrices, one and four threads.
    Index {
        /// Prepared catalog and events. Use data/shopping/retail-full after retail --all-items.
        #[arg(default_value = "examples/retail")]
        directory: PathBuf,
    },
    /// Time warm hybrid requests for 1, 4 and 16 shoppers unseen by the graph.
    Requests(compare::requests::Args),
    /// Compare two release hybrid indexes on the same Retail-full validation requests.
    RequestSpeed(compare::requests::speed::Args),
    /// Compare dense and CSR prediction and embedding with the lesson 10 classifier.
    SparseInputs(compare::sparse_inputs::Args),
    /// Compare two network passes with scoring the same learned vectors in lesson 10.
    EmbeddingReuse(compare::sparse_inputs::Args),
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
    RankWeighting(compare::paired::ranking::Args),
    /// Compare one CPU ranking session with batch scoring and stable top-k.
    RankSession(compare::rank_session::Args),
    /// Compare two CPU projection kernels on matched batch and session queries.
    RankProjection(compare::rank_session::projection::Args),
    /// Compare CPU builds on the same 32-wide regression and classification models.
    RowProjection(compare::paired::piecewise::inference::Args),
    /// Compare raw, precomputed and single-fit ensemble requests across CPU builds.
    EnsembleInputs(compare::paired::piecewise::inference::Args),
    /// Compare distance and cuisine on held-out restaurant validation diners.
    Dining(compare::dining::Args),
    /// Compare similar-shopper RankNet features across paired seeds and serving pools.
    Shoppers(compare::shoppers::Args),
    /// Time two release rerankers with the same similar-shopper model.
    ShopperSpeed(compare::shoppers::speed::Args),
    /// Profile labeled splits, fit bundled recipes and measure their scores, time and RAM.
    Atlas(compare::atlas::Args),
    /// Compare three paired seeds on appliance forecasts and phone activities.
    Signals(compare::paired::Args),
    /// Audit whole-group folds and compare phone activity predictions by row and person.
    Folds(compare::paired::folds::Args),
    /// Balance current MSNBC sections, then compare section and visitor log loss.
    Sections(compare::paired::sections::Args),
    /// Compare raw and externally bucketed repeat-purchase inputs with a no-key control.
    HashBuckets(compare::paired::buckets::Args),
    /// Test training-quantile ramps against scalars and equal-width controls on three UCI splits.
    Piecewise(compare::paired::piecewise::Args),
    /// Compare a single fit and a three-seed prediction mean, including RAM and CSV times.
    Ensemble(compare::paired::ensemble::Args),
    /// Compare detailed and grouped evaluation, including a binary external sort.
    GroupCosts(compare::group_costs::Args),
    /// Compare two evaluation CLIs just below and above the binary sort limit.
    ReportSpeed(compare::group_costs::speed::Args),
    /// Compare CSV scans and detailed reports on identical inputs in two builds.
    CsvSpeed(compare::group_costs::speed::Args),
    /// Compare sparse headline classifiers on chronological UCI News windows.
    Topics(compare::topics::Args),
    /// Compare words and character triples on product, film and restaurant reviews.
    Sentiment(compare::sentiment::Args),
    /// Compare model loading, frozen text encoding and streaming prediction in two builds.
    TextSpeed(compare::text_speed::Args),
    /// Time individual messages, check prediction bits and count warmed allocations.
    TextCalls(compare::text_speed::calls::Args),
    /// Compare sparse model saves and loads across two builds, then verify streaming inspection.
    Bundles(compare::bundles::Args),
    /// Compare raw and logged airfoil inputs on complete frequency sweeps.
    Noise(compare::paired::Args),
    /// Compare four airfoil input designs on validation only, three seeds each.
    NoiseGrid {
        /// Verify saved validation predictions instead of fitting.
        #[arg(long, num_args = 0..=1, default_missing_value = "benchmarks/results")]
        archive: Option<PathBuf>,
    },
    /// Compare three paired seeds on Spambase and chronological Bank Marketing.
    Review(compare::paired::Args),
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
    /// Compare seven peer-graph sizes on the same Web validation visitors.
    PeerLinks(compare::links::Args),
    /// Compare five retail link limits by rebuilding or trimming the previous graph.
    GraphSweep(compare::sweep::Args),
    /// Choose a repeat bonus on earlier purchases and measure first-time hits.
    Repeats(compare::repeats::Args),
    /// Compare purchase-day decay with counts and a shopper-level scale control.
    Decay(compare::decay::Args),
    /// Compare recent purchases in the text and shared-buyer queries of a fixed index.
    HybridAge(compare::hybrid_age::Args),
    /// Compare two release builds preparing identical purchase histories and labels.
    HistorySpeed(compare::history_speed::Args),
    /// Compare separate and shared RankNet scoring of three overlapping pools.
    PoolReuse(compare::pools::Args),
    /// Compare variety and relevance with direct, cached and parallel reranking.
    Diversity(compare::diversity::Args),
    /// Compare CSV, direct and sparse-text RankNet scoring in fresh processes.
    Rerank {
        /// Retail best.safetensors, e.g. from `cargo notebooks candidates`.
        model: PathBuf,
        /// Prepared catalog and events used for this model.
        #[arg(long, default_value = "examples/retail")]
        data: PathBuf,
    },
    /// Run validation benchmarks, optionally against a live XGBoost library.
    Compare(compare::Args),
    /// Verify published benchmark records, or all raw timings in a local run.
    Verify { directory: Option<PathBuf> },
    /// Check the benchmark figures against the published measurements.
    Charts {
        /// Regenerate the SVGs for the README and playbook.
        #[arg(long)]
        write: bool,
    },
    #[command(hide = true)]
    Measure {
        #[arg(long)]
        cgroup: Option<PathBuf>,
        #[arg(trailing_var_arg = true, required = true)]
        command: Vec<std::ffi::OsString>,
    },
    /// Build the searchable multilingual playbook and validate its links.
    Docs {
        /// Compare the built chapters, designs and assets with the live Pages site.
        #[arg(long)]
        verify_published: bool,
    },
    /// Fetch the pinned Lean toolchain for the executable proofs.
    InstallLean,
    /// Install the optional accelerator runtime and prepare MSVC if needed.
    InstallTorch,
    /// Execute the Lean specifications against the Rust implementation.
    Proof,
}

fn cargo() -> Command {
    Command::new(env::var_os("CARGO").unwrap_or_else(|| "cargo".into()))
}

fn ram_mib(bytes: &Value) -> String {
    match bytes.as_f64() {
        Some(n) if n > 0. => format!("{:.2} MiB", n / 1_048_576.),
        _ => "unavailable".into(),
    }
}

fn run(command: &mut Command) -> Result<()> {
    let result = command
        .status()
        .with_context(|| format!("starting {command:?}"))?;
    ensure!(result.success(), "{command:?} failed ({result})");
    Ok(())
}

/// Use Cargo's artifact paths, including custom target directories and .exe.
fn build(name: &str, release: bool) -> Result<PathBuf> {
    artifact(name, if release { &["--release"] } else { &[] })
}

fn artifact(name: &str, flags: &[&str]) -> Result<PathBuf> {
    let mut cmd = cargo();
    cmd.args([
        "build",
        "--locked",
        "--message-format=json-render-diagnostics",
    ]);
    cmd.args(flags);
    cmd.args([
        if matches!(name, "tabrivet" | "xtask") {
            "--bin"
        } else {
            "--example"
        },
        name,
    ]);
    let output = cmd.stderr(std::process::Stdio::inherit()).output()?;
    ensure!(output.status.success(), "cannot build {name}");
    for line in output
        .stdout
        .split(|&c| c == b'\n')
        .filter(|s| !s.is_empty())
    {
        let record: Value = serde_json::from_slice(line)?;
        if record["target"]["name"] == name
            && let Some(path) = record["executable"].as_str()
        {
            return Ok(path.into());
        }
    }
    anyhow::bail!("missing Cargo artifact for {name}")
}

fn output_dir(prefix: &str) -> Result<PathBuf> {
    fs::create_dir_all("runs")?;
    Ok(tempfile::Builder::new()
        .prefix(prefix)
        .tempdir_in("runs")?
        .keep())
}

fn demo() -> Result<()> {
    let bin = build("tabrivet", false)?;
    let dir = output_dir("iris.")?;
    let model = dir.join("model/best.safetensors");
    let test = "examples/iris/test.csv";
    run(Command::new(&bin)
        .args(["train", "examples/iris/multiclass.toml", "--quiet", "--run"])
        .arg(dir.join("model")))?;
    run(Command::new(&bin).arg("evaluate").arg(&model).arg(test))?;
    run(Command::new(&bin)
        .arg("predict")
        .arg(model)
        .args([test, "--output"])
        .arg(dir.join("predictions.csv")))
}

fn with_path(dir: &Path) -> Result<Command> {
    let paths = env::var_os("PATH").unwrap_or_default();
    let path = env::join_paths(
        std::iter::once(env::current_dir()?.join(dir)).chain(env::split_paths(&paths)),
    )?;
    let mut cmd = cargo();
    cmd.env("PATH", path);
    Ok(cmd)
}

fn check() -> Result<()> {
    run(cargo().args(["fmt", "--all", "--", "--check"]))?;
    compare::charts::published(false)?;
    // Feature variants share executable paths, so finish each CLI test
    // suite before switching builds.
    for flag in ["--no-default-features", "--workspace"] {
        run(cargo().args([
            "clippy",
            "--locked",
            flag,
            "--all-targets",
            "--",
            "-D",
            "warnings",
        ]))?;
        run(cargo().args(["test", "--locked", flag]))?;
    }
    run(&mut Command::new(artifact(
        "verify",
        &["--no-default-features"],
    )?))
}

fn test_torch() -> Result<()> {
    if cfg!(windows) {
        let lib = Path::new(".deps/libtorch/lib");
        for action in ["test", "run"] {
            let mut cmd = with_path(lib)?;
            cmd.args([
                "--config",
                "scripts/windows.toml",
                action,
                "--locked",
                "--release",
                "--features",
                "torch",
            ]);
            if action == "run" {
                cmd.args(["--", "doctor", "--device", "cpu"]);
            }
            run(&mut cmd)?;
        }
        return Ok(());
    }
    run(cargo().args([
        "clippy",
        "--locked",
        "--all-targets",
        "--features",
        "torch",
        "--",
        "-D",
        "warnings",
    ]))?;
    run(cargo().args(["test", "--locked", "--features", "torch"]))
}

// Cargo releases its build lock before integration tests finish using
// CARGO_BIN_EXE_tabrivet. A concurrent feature build can replace that file
// between e.g. a train and a resume. Guard the whole CLI workflow.
fn cli_lock() -> Result<fs::File> {
    let file = fs::File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(env::current_exe()?.with_file_name(".tabrivet-cli.lock"))?;
    match file.try_lock() {
        Ok(()) => {}
        Err(fs::TryLockError::WouldBlock) => {
            eprintln!("Waiting for another xtask to finish using the CLI executable");
            file.lock()?;
        }
        Err(fs::TryLockError::Error(error)) => return Err(error.into()),
    }
    Ok(file)
}

fn main() -> Result<()> {
    env::set_current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap())?;
    let action = Args::parse().action;
    let shares_cli = matches!(
        action,
        Action::Check | Action::TestTorch | Action::Demo | Action::Guide
    ) || cfg!(windows)
        && matches!(
            action,
            Action::Replay(_)
                | Action::Scan { .. }
                | Action::Confidence(_)
                | Action::LetterNeighbors(_)
                | Action::NeighborVotes(_)
                | Action::CompactIndex(_)
                | Action::Suffix(_)
                | Action::Exports(_)
                | Action::PackedTraining(_)
                | Action::RankPairs(_)
                | Action::RankWeighting(_)
                | Action::RankSession(_)
                | Action::RankProjection(_)
                | Action::RowProjection(_)
                | Action::EnsembleInputs(_)
                | Action::Dining(_)
                | Action::Shoppers(_)
                | Action::ShopperSpeed(_)
                | Action::Atlas(_)
                | Action::Signals(_)
                | Action::Folds(_)
                | Action::Sections(_)
                | Action::HashBuckets(_)
                | Action::Piecewise(_)
                | Action::Ensemble(_)
                | Action::GroupCosts(_)
                | Action::ReportSpeed(_)
                | Action::CsvSpeed(_)
                | Action::Topics(_)
                | Action::Sentiment(_)
                | Action::TextSpeed(_)
                | Action::TextCalls(_)
                | Action::Bundles(_)
                | Action::Noise(_)
                | Action::NoiseGrid { .. }
                | Action::Review(_)
                | Action::ReviewGrid { .. }
                | Action::Robust(_)
                | Action::Quartiles(_)
                | Action::Shuffles(_)
                | Action::Votes(_)
        );
    let _guard = shares_cli.then(cli_lock).transpose()?;
    match action {
        Action::Check => check(),
        Action::TestTorch => test_torch(),
        Action::Audit => run(with_path(Path::new(".deps/bin"))?.arg("audit")),
        Action::Targets => {
            println!(
                "cargo tabrivet --help   Run the native CLI\ncargo playbook          Fit all bundled recipes\ncargo notebooks         Run all Rust notebooks\n"
            );
            Ok(Args::command().bin_name("cargo xtask").print_help()?)
        }
        Action::Demo => demo(),
        Action::Guide => manual::guide(),
        Action::Bike { directory } => install::bike(&directory),
        Action::CalibrationData { directory } => datasets::prepare(&directory),
        Action::Letters { directory } => datasets::letters(&directory),
        Action::Digits { directory } => datasets::digits(&directory),
        Action::Energy { directory } => datasets::energy(&directory),
        Action::Airfoil { directory } => datasets::airfoil(&directory),
        Action::Motion { directory } => datasets::motion(&directory),
        Action::News {
            directory,
            include_test,
        } => {
            println!("{:#}", datasets::news::prepare(&directory, include_test)?);
            Ok(())
        }
        Action::Sentences {
            directory,
            include_test,
        } => {
            println!(
                "{:#}",
                datasets::sentences::prepare(&directory, include_test)?
            );
            Ok(())
        }
        Action::Spam { directory } => datasets::spam(&directory),
        Action::Bank { directory } => datasets::bank(&directory),
        Action::DailyBikes { directory } => datasets::daily_bikes(&directory),
        Action::Restaurants { directory } => datasets::restaurants(&directory),
        Action::Retail {
            directory,
            all_items,
        } => datasets::retail(&directory, all_items),
        Action::Msnbc { directory } => datasets::msnbc(&directory),
        Action::Msweb { directory } => datasets::msweb(&directory),
        Action::Maintenance { directory } => datasets::maintenance(&directory),
        Action::Replay(args) => replay::run(args),
        Action::Scan { config, correlate } => scan::run(&config, &correlate),
        Action::Candidates { directory } => candidates::run(&directory, candidates::Job::Search),
        Action::Related { directory } => candidates::run(&directory, candidates::Job::Graph),
        Action::Hybrid { directory } => candidates::run(&directory, candidates::Job::Hybrid),
        Action::Index { directory } => candidates::run(&directory, candidates::Job::Index),
        Action::Requests(args) => compare::requests::run(args),
        Action::RequestSpeed(args) => compare::requests::speed::run(args),
        Action::SparseInputs(args) => compare::sparse_inputs::run(args),
        Action::EmbeddingReuse(args) => compare::sparse_inputs::reuse::run(args),
        Action::LetterNeighbors(args) => compare::letter_neighbors::run(args),
        Action::NeighborVotes(args) => compare::neighbor_votes::run(args),
        Action::CompactIndex(args) => compare::neighbor_votes::compact::run(args),
        Action::Suffix(args) => compare::suffix::run(args),
        Action::Exports(args) => compare::suffix::exports::run(args),
        Action::PackedTraining(args) => compare::packed_training::run(args),
        Action::RankPairs(args) => compare::rank_pairs::run(args),
        Action::RankWeighting(args) => compare::paired::ranking::run(args),
        Action::RankSession(args) => compare::rank_session::run(args),
        Action::RankProjection(args) => compare::rank_session::projection::run(args),
        Action::RowProjection(args) => compare::paired::piecewise::inference::PROJECTION.run(args),
        Action::EnsembleInputs(args) => compare::paired::piecewise::inference::ENSEMBLE.run(args),
        Action::Dining(args) => compare::dining::run(args),
        Action::Shoppers(args) => compare::shoppers::run(args),
        Action::ShopperSpeed(args) => compare::shoppers::speed::run(args),
        Action::Atlas(args) => compare::atlas::run(args),
        Action::Signals(args) => compare::paired::run(args, compare::paired::SIGNALS),
        Action::Folds(args) => compare::paired::folds::run(args),
        Action::Sections(args) => compare::paired::sections::run(args),
        Action::HashBuckets(args) => compare::paired::buckets::run(args),
        Action::Piecewise(args) => compare::paired::piecewise::run(args),
        Action::Ensemble(args) => compare::paired::ensemble::run(args),
        Action::GroupCosts(args) => compare::group_costs::run(args),
        Action::ReportSpeed(args) => compare::group_costs::speed::run(args),
        Action::CsvSpeed(args) => compare::group_costs::speed::csv::run(args),
        Action::Topics(args) => compare::topics::run(args),
        Action::Sentiment(args) => compare::sentiment::run(args),
        Action::TextSpeed(args) => compare::text_speed::run(args),
        Action::TextCalls(args) => compare::text_speed::calls::run(args),
        Action::Bundles(args) => compare::bundles::run(args),
        Action::Noise(args) => compare::paired::run(args, compare::paired::noise::PAIRED),
        Action::NoiseGrid { archive } => {
            compare::paired::grid::compare(archive, compare::paired::noise::GRID)
        }
        Action::Review(args) => compare::paired::run(args, compare::paired::REVIEW),
        Action::ReviewGrid { archive } => {
            compare::paired::grid::compare(archive, compare::paired::grid::GRID)
        }
        Action::Confidence(args) => compare::confidence::run(args),
        Action::Robust(args) => compare::robust::run(args),
        Action::Quartiles(args) => compare::quartiles::run(args),
        Action::Shuffles(args) => compare::shuffles::run(args),
        Action::Votes(args) => compare::votes::run(args),
        Action::PeerLinks(args) => compare::links::run(args),
        Action::GraphSweep(args) => compare::sweep::run(args),
        Action::Repeats(args) => compare::repeats::run(args),
        Action::Decay(args) => compare::decay::run(args),
        Action::HybridAge(args) => compare::hybrid_age::run(args),
        Action::HistorySpeed(args) => compare::history_speed::run(args),
        Action::PoolReuse(args) => compare::pools::run(args),
        Action::Diversity(args) => compare::diversity::run(args),
        Action::Rerank { model, data } => candidates::run(&data, candidates::Job::Rank(&model)),
        Action::Compare(args) => compare::run(args),
        Action::Verify { directory } => {
            if directory.is_none() {
                compare::charts::published(false)?;
            }
            run(Command::new(artifact("verify", &["--no-default-features"])?).args(directory))
        }
        Action::Charts { write } => compare::charts::published(write),
        Action::Measure { command, cgroup } => {
            if let Some(dir) = cgroup {
                cgroup::join(&dir)?;
            }
            replay::measure(&command)
        }
        Action::Docs { verify_published } => manual::build(verify_published),
        Action::InstallLean => install::lean(),
        Action::InstallTorch => install::torch(),
        Action::Proof => run(with_path(Path::new(".deps/lean/bin"))?.args([
            "test",
            "--locked",
            "--lib",
            "lean_",
            "--",
            "--ignored",
        ])),
    }
}
