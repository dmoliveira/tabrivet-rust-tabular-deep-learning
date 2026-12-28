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
mod studies;

use anyhow::{Context, Result, ensure};
use clap::{CommandFactory, Parser, Subcommand};
use serde_json::Value;
use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
};

#[derive(Parser)]
#[command(
    name = "cargo xtask",
    about = "TabRivet repository tools",
    after_help = "Set TABRIVET_DATA_ROOT to an existing absolute directory to replace data/ for dataset preparation. Explicit directories take precedence."
)]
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
    /// Print the directory used for prepared datasets (default: data).
    DataRoot,
    /// Fit and score one bundled Iris classifier.
    Demo,
    /// Run the translated quickstart commands and check their results offline.
    Guide,
    #[command(flatten)]
    Prepare(Prepare),
    #[command(flatten)]
    Experiment(Experiment),
    #[command(flatten)]
    Retrieval(studies::Retrieval),
    #[command(flatten)]
    Evaluation(studies::Evaluation),
    #[command(flatten)]
    Ensembles(studies::Ensembles),
    #[command(flatten)]
    Applications(studies::Applications),
    #[command(flatten)]
    Reports(Reports),
}

// Sibling groups have independent stack frames. Nesting would keep
// multiple clap builders live while parsing.
#[derive(Subcommand)]
enum Prepare {
    /// Prepare the verified UCI Bike Sharing splits and training recipes.
    Bike {
        /// Override the bike directory under the dataset root.
        directory: Option<PathBuf>,
    },
    /// Rebuild the four-way Abalone and Banknote splits from verified UCI archives.
    CalibrationData {
        /// Override the calibration directory under the dataset root.
        directory: Option<PathBuf>,
    },
    /// Rebuild or verify the four UCI Letter Recognition splits.
    Letters {
        /// Override the recognition directory under the dataset root.
        directory: Option<PathBuf>,
    },
    /// Rebuild UCI handwritten digits, retaining the original writer-held-out test set.
    Digits {
        /// Override the recognition directory under the dataset root.
        directory: Option<PathBuf>,
    },
    /// Prepare one-hour-ahead forecasts from the UCI appliance meter.
    Energy {
        /// Override the signals directory under the dataset root.
        directory: Option<PathBuf>,
    },
    /// Rebuild or verify UCI Airfoil Self-Noise, keeping each frequency sweep intact.
    Airfoil {
        /// Override the acoustics directory under the dataset root.
        directory: Option<PathBuf>,
    },
    /// Summarize UCI smartphone sensor windows and hold out whole people.
    Motion {
        /// Override the signals directory under the dataset root.
        directory: Option<PathBuf>,
    },
    /// Prepare UCI News headlines in time order, excluding earlier stories and near copies.
    News {
        /// Override the text directory under the dataset root.
        directory: Option<PathBuf>,
        /// Also decode the July–August 2014 test period.
        #[arg(long)]
        include_test: bool,
    },
    /// Group movie and product review sentences by their bag of words.
    Sentences {
        /// Override the text directory under the dataset root.
        directory: Option<PathBuf>,
        /// Also decode held-out source labels and the Yelp target domain.
        #[arg(long)]
        include_test: bool,
    },
    /// Group equal UCI Spambase message features before splitting.
    Spam {
        /// Override the review directory under the dataset root.
        directory: Option<PathBuf>,
    },
    /// Preserve call order and remove post-call fields from UCI Bank Marketing.
    Bank {
        /// Override the review directory under the dataset root.
        directory: Option<PathBuf>,
    },
    /// Prepare or verify chronological daily rental counts for Poisson regression.
    DailyBikes {
        /// Override the daily directory under the dataset root.
        directory: Option<PathBuf>,
    },
    /// Rebuild or verify UCI restaurant ratings split by diner.
    Restaurants {
        /// Override the dining directory under the dataset root.
        directory: Option<PathBuf>,
    },
    /// Rebuild the Online Retail product catalog and purchase history.
    Retail {
        /// Override the shopping directory under the dataset root.
        directory: Option<PathBuf>,
        /// Keep every product with a known description before April in retail-full/.
        #[arg(long)]
        all_items: bool,
    },
    /// Rebuild or verify next-section predictions from the UCI MSNBC click log.
    Msnbc {
        /// Override the clicks directory under the dataset root.
        directory: Option<PathBuf>,
    },
    /// Rebuild or verify the UCI Microsoft Web hidden-area recommendation task.
    Msweb {
        /// Override the web directory under the dataset root.
        directory: Option<PathBuf>,
    },
    /// Prepare the ordered AI4I rare-event splits without IDs or failure modes.
    Maintenance {
        /// Override the industry directory under the dataset root.
        directory: Option<PathBuf>,
    },
}

#[derive(Subcommand)]
enum Experiment {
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
        #[arg(default_value = "examples/retail", value_parser = datasets::input_path())]
        directory: PathBuf,
    },
    /// Compare dense and sparse co-purchase graphs with 10 and 50 neighbors.
    Related {
        /// Prepared catalog and events. Use data/shopping/retail-full after retail --all-items.
        #[arg(default_value = "examples/retail", value_parser = datasets::input_path())]
        directory: PathBuf,
    },
    /// Compare text, shared buyers and hybrid recommendations in three time windows.
    Hybrid {
        /// Prepared catalog and events. Use data/shopping/retail-full after retail --all-items.
        #[arg(default_value = "examples/retail", value_parser = datasets::input_path())]
        directory: PathBuf,
    },
    /// Compare reusable hybrid retrieval with separate matrices, one and four threads.
    Index {
        /// Prepared catalog and events. Use data/shopping/retail-full after retail --all-items.
        #[arg(default_value = "examples/retail", value_parser = datasets::input_path())]
        directory: PathBuf,
    },
    /// Time warm hybrid requests for 1, 4 and 16 shoppers unseen by the graph.
    Requests(compare::requests::Args),
    /// Offer four-shopper requests on a fixed schedule and measure queues and drops.
    RequestQueue(compare::requests::queue::Args),
    /// Compare two release hybrid indexes on the same Retail-full validation requests.
    RequestSpeed(compare::requests::speed::Args),
    /// Compare dense and CSR prediction and embedding with the lesson 10 classifier.
    SparseInputs(compare::sparse_inputs::Args),
    /// Compare two network passes with scoring the same learned vectors in lesson 10.
    EmbeddingReuse(compare::sparse_inputs::Args),
}

#[derive(Subcommand)]
enum Reports {
    /// Compare seven peer-graph sizes on the same Web validation visitors.
    PeerLinks(compare::links::Args),
    /// Compare five retail link limits by rebuilding or trimming the previous graph.
    GraphSweep(compare::sweep::Args),
    /// Compare BM25 product links with buyer cosine, peer votes and two text hybrids.
    BuyerBm25(compare::buyer_bm25::Args),
    /// Choose a repeat bonus on earlier purchases and measure first-time hits.
    Repeats(compare::repeats::Args),
    /// Compare purchase-day decay with counts and a shopper-level scale control.
    Decay(compare::decay::Args),
    /// Compare recent purchases in the text and shared-buyer queries of a fixed index.
    HybridAge(compare::hybrid_age::Args),
    /// Compare filtering after voting with restricting both searches to available products.
    HybridStock(compare::hybrid_stock::Args),
    /// Compare Float32 and Int8 cosine shortlists for active, unseen products.
    DenseFilter(compare::dense_filter::Args),
    /// Compare dense and sparse cosine serving with identical ranked results.
    CsrCosine(compare::retail::Args),
    /// Compare sparse product rows and feature posting lists with the same cosines.
    InvertedCosine(compare::retail::Args),
    /// Evaluate top-ten rankings and discovery from short or uncapped CSR scores.
    #[command(name = "prefix-reports")]
    PrefixEvaluation(compare::retail::Args),
    /// Compare fresh snapshots with direct purchase counts for selected shopper IDs.
    SelectedHistory(compare::retail::Args),
    /// Build and search a shopper profile on demand, with owned or borrowed rows.
    LiveProfiles(compare::retail::Args),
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
        #[arg(long, default_value = "examples/retail", value_parser = datasets::input_path())]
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
        if matches!(name, "tabrivet" | "xtask" | "story-engines") {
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
    // Training and resume set LibTorch's process-wide thread count. Keep
    // independent cases from reconfiguring it during another fit. Each
    // case still exercises its own configured compute threads.
    const HARNESS: [&str; 2] = ["--", "--test-threads=1"];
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
            if action == "test" {
                cmd.args(HARNESS);
            } else {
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
    run(cargo()
        .args(["test", "--locked", "--features", "torch"])
        .args(HARNESS))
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
            Action::Experiment(Experiment::Replay(_) | Experiment::Scan { .. })
                | Action::Retrieval(_)
                | Action::Evaluation(_)
                | Action::Ensembles(_)
                | Action::Applications(_)
        );
    let _guard = shares_cli.then(cli_lock).transpose()?;
    match action {
        Action::Check => check(),
        Action::TestTorch => test_torch(),
        Action::DataRoot => {
            println!("{}", env::current_dir()?.join(datasets::root()?).display());
            Ok(())
        }
        Action::Audit => run(with_path(Path::new(".deps/bin"))?.arg("audit")),
        Action::Targets => {
            println!(
                "cargo tabrivet --help   Run the native CLI\ncargo playbook          Fit all bundled recipes\ncargo notebooks         Run all Rust notebooks\n"
            );
            Ok(Args::command().bin_name("cargo xtask").print_help()?)
        }
        Action::Demo => demo(),
        Action::Guide => manual::guide(),
        Action::Prepare(command) => prepare(command),
        Action::Experiment(command) => experiment(command),
        Action::Retrieval(study) => study.run(),
        Action::Evaluation(study) => study.run(),
        Action::Ensembles(study) => study.run(),
        Action::Applications(study) => study.run(),
        Action::Reports(command) => report(command),
    }
}

fn prepare(command: Prepare) -> Result<()> {
    use datasets::directory as dest;
    match command {
        Prepare::Bike { directory } => install::bike(&dest(directory, "bike")?),
        Prepare::CalibrationData { directory } => {
            datasets::prepare(&dest(directory, "calibration")?)
        }
        Prepare::Letters { directory } => datasets::letters(&dest(directory, "recognition")?),
        Prepare::Digits { directory } => datasets::digits(&dest(directory, "recognition")?),
        Prepare::Energy { directory } => datasets::energy(&dest(directory, "signals")?),
        Prepare::Airfoil { directory } => datasets::airfoil(&dest(directory, "acoustics")?),
        Prepare::Motion { directory } => datasets::motion(&dest(directory, "signals")?),
        Prepare::News {
            directory,
            include_test,
        } => {
            println!(
                "{:#}",
                datasets::news::prepare(&dest(directory, "text")?, include_test)?
            );
            Ok(())
        }
        Prepare::Sentences {
            directory,
            include_test,
        } => {
            println!(
                "{:#}",
                datasets::sentences::prepare(&dest(directory, "text")?, include_test)?
            );
            Ok(())
        }
        Prepare::Spam { directory } => datasets::spam(&dest(directory, "review")?),
        Prepare::Bank { directory } => datasets::bank(&dest(directory, "review")?),
        Prepare::DailyBikes { directory } => datasets::daily_bikes(&dest(directory, "daily")?),
        Prepare::Restaurants { directory } => datasets::restaurants(&dest(directory, "dining")?),
        Prepare::Retail {
            directory,
            all_items,
        } => datasets::retail(&dest(directory, "shopping")?, all_items),
        Prepare::Msnbc { directory } => datasets::msnbc(&dest(directory, "clicks")?),
        Prepare::Msweb { directory } => datasets::msweb(&dest(directory, "web")?),
        Prepare::Maintenance { directory } => datasets::maintenance(&dest(directory, "industry")?),
    }
}

fn experiment(command: Experiment) -> Result<()> {
    match command {
        Experiment::Replay(args) => replay::run(args),
        Experiment::Scan { config, correlate } => scan::run(&config, &correlate),
        Experiment::Candidates { directory } => {
            candidates::run(&directory, candidates::Job::Search)
        }
        Experiment::Related { directory } => candidates::run(&directory, candidates::Job::Graph),
        Experiment::Hybrid { directory } => candidates::run(&directory, candidates::Job::Hybrid),
        Experiment::Index { directory } => candidates::run(&directory, candidates::Job::Index),
        Experiment::Requests(args) => compare::requests::run(args),
        Experiment::RequestQueue(args) => compare::requests::queue::run(args),
        Experiment::RequestSpeed(args) => compare::requests::speed::run(args),
        Experiment::SparseInputs(args) => compare::sparse_inputs::run(args),
        Experiment::EmbeddingReuse(args) => compare::sparse_inputs::reuse::run(args),
    }
}

fn report(command: Reports) -> Result<()> {
    match command {
        Reports::PeerLinks(args) => compare::links::run(args),
        Reports::GraphSweep(args) => compare::sweep::run(args),
        Reports::BuyerBm25(args) => compare::buyer_bm25::run(args),
        Reports::Repeats(args) => compare::repeats::run(args),
        Reports::Decay(args) => compare::decay::run(args),
        Reports::HybridAge(args) => compare::hybrid_age::run(args),
        Reports::HybridStock(args) => compare::hybrid_stock::run(args),
        Reports::DenseFilter(args) => compare::dense_filter::run(args),
        Reports::CsrCosine(args) => compare::csr_cosine::run(args),
        Reports::InvertedCosine(args) => compare::inverted_cosine::run(args),
        Reports::PrefixEvaluation(args) => compare::prefix_reports::run(args),
        Reports::SelectedHistory(args) => compare::selected_history::run(args),
        Reports::LiveProfiles(args) => compare::live_profiles::run(args),
        Reports::HistorySpeed(args) => compare::history_speed::run(args),
        Reports::PoolReuse(args) => compare::pools::run(args),
        Reports::Diversity(args) => compare::diversity::run(args),
        Reports::Rerank { model, data } => candidates::run(&data, candidates::Job::Rank(&model)),
        Reports::Compare(args) => compare::run(args),
        Reports::Verify { directory } => {
            if directory.is_none() {
                compare::charts::published(false)?;
            }
            run(Command::new(artifact("verify", &["--no-default-features"])?).args(directory))
        }
        Reports::Charts { write } => compare::charts::published(write),
        Reports::Measure { command, cgroup } => {
            if let Some(dir) = cgroup {
                cgroup::join(&dir)?;
            }
            replay::measure(&command)
        }
        Reports::Docs { verify_published } => manual::build(verify_published),
        Reports::InstallLean => install::lean(),
        Reports::InstallTorch => install::torch(),
        Reports::Proof => run(with_path(Path::new(".deps/lean/bin"))?.args([
            "test",
            "--locked",
            "--lib",
            "lean_",
            "--",
            "--ignored",
        ])),
    }
}

#[test]
fn json_reports_cannot_start_fresh_benchmarks() {
    // clap waives `requires = "archive"` when another argument excludes
    // the archive. Test complete fresh commands, not only incomplete ones.
    for (study, fresh) in [
        ("rank-session", &["--ranking", "data"][..]),
        ("ensemble-session", &["--ranking", "data"]),
        ("text-pair", &["--sentiment", "reviews", "--topics", "news"]),
        ("story-search", &["--news", "data/text/news"]),
        ("story-index", &["--news", "data/text/news"]),
        (
            "story-build",
            &["--news", "data/text/news", "--previous", "bin"],
        ),
        ("story-filter", &["--news", "data/text/news"]),
        ("story-engines", &["--news", "data/text/news"]),
        ("hybrid-stock", &["--full", "data/shopping/retail-full"]),
        ("buyer-bm25", &[]),
        ("buyer-bm25", &["--check-lock", "study"]),
        ("buyer-bm25", &["--score", "study"]),
        ("buyer-bm25", &["--time", "study"]),
        ("dense-filter", &["--full", "data/shopping/retail-full"]),
        (
            "dense-filter",
            &["--full", "data/shopping/retail-full", "--quality-only"],
        ),
        ("csr-cosine", &["--full", "data/shopping/retail-full"]),
        ("inverted-cosine", &["--full", "data/shopping/retail-full"]),
        ("prefix-reports", &["--full", "data/shopping/retail-full"]),
        ("selected-history", &["--full", "data/shopping/retail-full"]),
        ("live-profiles", &["--full", "data/shopping/retail-full"]),
        ("rank-map", &["--ranking", "data"]),
        ("rank-ensemble", &["--ranking", "data"]),
        ("rank-ids", &["--ranking", "data", "--previous", "bin"]),
        ("cross-validation", &[]),
        ("equal-groups", &[]),
        ("out-of-fold", &[]),
        ("time-folds", &["--xgboost", "lib"]),
        ("backtest", &["--guard-builds"]),
        ("score-folds", &["--prepare", "runs/exports"]),
        ("score-folds", &["--guard-builds"]),
        ("min-delta", &[]),
        ("stopping-replay", &[]),
        ("search-budget", &[]),
        ("search-recovery", &[]),
        ("search-extension", &[]),
        ("weighted-evaluation", &["--ensemble", "data"]),
        (
            "rank-projection",
            &["--ranking", "data", "--previous", "bin"],
        ),
        ("rank-inputs", &["--prepare", "data"]),
        ("rank-inputs", &["--fixtures", "data", "--previous", "bin"]),
        (
            "row-projection",
            &["--piecewise", "data", "--previous", "bin"],
        ),
        (
            "ensemble-inputs",
            &["--piecewise", "data", "--previous", "bin"],
        ),
        ("piecewise", &["--include-test"]),
        ("piecewise", &["--xgboost", "lib"]),
        ("ensemble", &["--include-test"]),
        ("ensemble", &["--xgboost", "lib"]),
        ("shared-ensemble", &["--include-test"]),
        ("shared-temperature", &["--measure"]),
        ("shared-temperature", &["--include-test"]),
        (
            "shared-scratch",
            &[
                "--models",
                "models",
                "--previous",
                "old",
                "--current",
                "new",
            ],
        ),
        (
            "shared-categories",
            &[
                "--models",
                "models",
                "--previous",
                "old",
                "--current",
                "new",
            ],
        ),
        (
            "shared-speed",
            &[
                "--models",
                "models",
                "--previous",
                "old",
                "--current",
                "new",
                "--cli",
                "cli",
            ],
        ),
        (
            "residual-speed",
            &[
                "--models",
                "models",
                "--previous",
                "generic",
                "--current",
                "fixed",
                "--cli",
                "cli",
            ],
        ),
        (
            "class-session",
            &["--models", "models", "--worker", "worker"],
        ),
        ("row-groups", &["--models", "models", "--worker", "worker"]),
        (
            "class-speed",
            &["--models", "models", "--cli", "cli", "--worker", "worker"],
        ),
        (
            "ensemble-csv",
            &[
                "--models",
                "models",
                "--previous",
                "old",
                "--current",
                "new",
            ],
        ),
    ] {
        let parse = |args: &[&str]| {
            Args::try_parse_from(["xtask", study].into_iter().chain(args.iter().copied()))
        };
        parse(fresh).unwrap();
        parse(&["--archive", "--json"]).unwrap();
        if fresh.contains(&"--quality-only") {
            parse(&["--archive", "--quality-only", "--json"]).unwrap();
            parse(&["--archive", "runs/windows", "--quality-only"]).unwrap();
        }
        assert!(parse(&["--json"]).is_err(), "{study}");
        assert!(parse(&[fresh, &["--json"]].concat()).is_err(), "{study}");
    }
}

#[test]
fn parse_studies_on_a_bounded_stack() {
    std::thread::Builder::new()
        .stack_size(768 * 1024)
        .spawn(|| {
            Args::try_parse_from(["xtask", "check"]).unwrap();
            for name in [
                "ensemble-inputs",
                "backtest",
                "class-session",
                "story-filter",
            ] {
                Args::try_parse_from(["xtask", name, "--archive"]).unwrap();
            }
        })
        .unwrap()
        .join()
        .unwrap();
}
