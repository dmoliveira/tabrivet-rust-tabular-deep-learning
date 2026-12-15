use super::print_measured;
use anyhow::Result;
use clap::{Args, Subcommand};
use serde_json::json;
use std::{path::PathBuf, time::Instant};
#[cfg(feature = "train")]
use tabrivet::text;
use tabrivet::{
    matrix::classifier::AblationBudget,
    text::{Export, Predictor},
};

#[derive(Subcommand)]
pub(super) enum Action {
    /// Fit the vocabulary and inspect both labeled CSVs without training.
    #[cfg(feature = "train")]
    Check { config: PathBuf },
    /// Fit a logistic or ReLU classifier from YAML or TOML.
    #[cfg(feature = "train")]
    Train {
        config: PathBuf,
        /// New SafeTensors file containing the words, labels and weights.
        #[arg(long, short)]
        output: PathBuf,
    },
    /// Predict labels and class probabilities. The input labels are ignored.
    Predict(Input),
    /// Write hidden activations (or class logits for logistic regression).
    Embed(Input),
    /// Measure the probability change from deleting each active column.
    Explain {
        #[command(flatten)]
        input: Input,
        /// Exact class name, in the model's original spelling.
        #[arg(long)]
        class: String,
        /// Per-row upper bound on parameter visits plus softmax classes.
        #[arg(long, default_value_t = 10_000_000)]
        max_work: usize,
    },
}

#[derive(Args)]
pub(super) struct Input {
    /// Sparse SafeTensors classifier.
    model: PathBuf,
    /// CSV with a text column.
    input: PathBuf,
    #[arg(long, default_value = "text")]
    text: String,
    /// Documents per sparse batch (1–1024).
    #[arg(long, default_value_t = 128)]
    batch_size: usize,
    /// New CSV. Existing paths are never replaced.
    #[arg(long, short)]
    output: PathBuf,
}

impl Input {
    fn export(self, mode: Export<'_>, start: Instant) -> Result<()> {
        let model = Predictor::load(&self.model)?;
        let mut report = serde_json::to_value(model.export_csv(
            &self.input,
            &self.text,
            &self.output,
            self.batch_size,
            mode,
        )?)?;
        report["output"] = json!(self.output);
        report["labels"] = json!(model.labels());
        print_measured(report, start)
    }
}

impl Action {
    pub(super) fn run(self) -> Result<()> {
        let start = Instant::now();
        match self {
            #[cfg(feature = "train")]
            Self::Check { config } => print_measured(text::Config::load(&config)?.check()?, start),
            #[cfg(feature = "train")]
            Self::Train { config, output } => {
                let mut report =
                    serde_json::to_value(text::Config::load(&config)?.train(&output)?)?;
                report["output"] = json!(output);
                report["artifact_bytes"] = json!(output.metadata()?.len());
                print_measured(report, start)
            }
            Self::Predict(input) => input.export(Export::Probabilities, start),
            Self::Embed(input) => input.export(Export::Embeddings, start),
            Self::Explain {
                input,
                class,
                max_work,
            } => input.export(
                Export::Effects {
                    label: &class,
                    budget: AblationBudget {
                        bytes: 8 << 20,
                        work: max_work,
                    },
                },
                start,
            ),
        }
    }
}
