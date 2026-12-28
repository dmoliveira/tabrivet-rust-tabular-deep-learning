use super::{input_path, print_json};
use anyhow::Result;
use clap::Subcommand;
use std::path::PathBuf;
use tabrivet::data::multi_binary::Predictor;

#[derive(Subcommand)]
pub(super) enum Command {
    /// Select a new checkpoint on the primary target (native CPU).
    #[cfg(all(feature = "train", not(feature = "torch")))]
    Train {
        config: PathBuf,
        /// New inference file, without training checkpoints.
        #[arg(short, long, required_unless_present = "run", conflicts_with_all = ["run", "resume", "max_batches"])]
        output: Option<PathBuf>,
        /// New or resumable directory. @run/ uses TABRIVET_RUN_ROOT.
        #[arg(long)]
        run: Option<PathBuf>,
        /// Continue with the identical recipe and input data.
        #[arg(long, requires = "run")]
        resume: bool,
        /// Pause after this many additional physical batches, including skips.
        #[arg(long, requires = "run")]
        max_batches: Option<u64>,
    },
    /// Write ordered class-1 probabilities to a new CSV.
    Predict {
        model: PathBuf,
        #[arg(value_parser = input_path())]
        input: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value_t = 512)]
        batch_size: usize,
    },
    /// Report support and metrics on each target's observed rows.
    Evaluate {
        model: PathBuf,
        #[arg(value_parser = input_path())]
        input: PathBuf,
        #[arg(long, default_value_t = 512)]
        batch_size: usize,
    },
}

impl Command {
    pub(super) fn run(self) -> Result<()> {
        match self {
            #[cfg(all(feature = "train", not(feature = "torch")))]
            Self::Train {
                config,
                output,
                run,
                resume,
                max_batches,
            } => {
                use tabrivet::data::multi_binary::{Recipe, RunOptions, train, train_run};
                let recipe = Recipe::load(&config)?;
                if let Some(path) = run {
                    let stop = super::interrupt_flag()?;
                    let options = RunOptions {
                        resume,
                        max_batches,
                        interrupt: Some(&stop),
                    };
                    print_json(&train_run(&recipe, &path, options)?)
                } else {
                    print_json(&train(
                        &recipe,
                        &output.ok_or_else(|| anyhow::anyhow!("missing output"))?,
                    )?)
                }
            }
            Self::Predict {
                model,
                input,
                output,
                batch_size,
            } => {
                let predictor = Predictor::load(&model)?;
                let rows = predictor.predict_csv(&input, &output, batch_size)?;
                print_json(&serde_json::json!({"rows": rows, "best_epoch": predictor.best_epoch()}))
            }
            Self::Evaluate {
                model,
                input,
                batch_size,
            } => print_json(&Predictor::load(&model)?.evaluate(&input, batch_size)?),
        }
    }
}
