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
        #[arg(short, long)]
        output: PathBuf,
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
            Self::Train { config, output } => {
                use tabrivet::data::multi_binary::{Recipe, train};
                print_json(&train(&Recipe::load(&config)?, &output)?)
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
