use super::{index_limit, print_measured, report_cli::Diagnostics};
use anyhow::{Result, ensure};
use clap::{Args, Subcommand};
use serde_json::json;
use std::{path::PathBuf, time::Instant};
use tabrivet::{
    matrix::classifier::AblationBudget,
    text::{self, Export, Predictor},
};

#[derive(Subcommand)]
pub(super) enum Action {
    /// Search an unlabeled catalog with BM25 or TF-IDF. No model required.
    Search {
        /// Catalog CSV in tie-breaking order.
        catalog: PathBuf,
        /// Query CSV. Omit to find other rows for each catalog entry.
        #[arg(long)]
        query: Option<PathBuf>,
        /// Text column in both files.
        #[arg(long, default_value = "text")]
        text: String,
        #[arg(long, default_value = "bm25", value_parser = ["bm25", "tfidf"])]
        method: String,
        /// BM25 term saturation (default: 1.2).
        #[arg(long)]
        k1: Option<f64>,
        /// BM25 length normalization (default: 0.75).
        #[arg(long)]
        b: Option<f64>,
        /// Maximum positive matches per query (1–65,536).
        #[arg(long, default_value_t = 10)]
        top_k: usize,
        /// Logical size limit for vocabulary and postings.
        #[arg(long, default_value_t = 64)]
        max_index_mib: usize,
        /// New CSV of zero-based row indices, ranks and scores.
        #[arg(long, short)]
        output: PathBuf,
    },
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
    /// Verify a text model and report labels, vocabulary counts, dimensions and SHA-256.
    Inspect { model: PathBuf },
    /// Predict labels and class probabilities. The input labels are ignored.
    Predict {
        #[command(flatten)]
        input: Input,
        /// Append the same vector columns as `text embed` in a single pass.
        #[arg(long)]
        with_embeddings: bool,
    },
    /// Evaluate the exported probabilities against exact CSV labels.
    Evaluate {
        #[command(flatten)]
        data: Data,
        /// Column with the true class.
        #[arg(long, default_value = "label")]
        target: String,
        #[command(flatten)]
        diagnostics: Diagnostics,
    },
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
pub(super) struct Data {
    /// Sparse SafeTensors classifier.
    model: PathBuf,
    /// CSV with a text column.
    input: PathBuf,
    #[arg(long, default_value = "text")]
    text: String,
    /// Documents per sparse batch (1–1024).
    #[arg(long, default_value_t = 128)]
    batch_size: usize,
}

#[derive(Args)]
pub(super) struct Input {
    #[command(flatten)]
    data: Data,
    /// New CSV. Existing paths are never replaced.
    #[arg(long, short)]
    output: PathBuf,
}

impl Input {
    fn export(self, mode: Export<'_>, start: Instant) -> Result<()> {
        let model = Predictor::load(&self.data.model)?;
        let mut report = serde_json::to_value(model.export_csv(
            &self.data.input,
            &self.data.text,
            &self.output,
            self.data.batch_size,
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
            Self::Search {
                catalog,
                query,
                text,
                method,
                k1,
                b,
                top_k,
                max_index_mib,
                output,
            } => {
                let method = if method == "bm25" {
                    text::SearchMethod::Bm25 {
                        k1: k1.unwrap_or(1.2),
                        b: b.unwrap_or(0.75),
                    }
                } else {
                    ensure!(k1.is_none() && b.is_none(), "--k1 and --b require BM25");
                    text::SearchMethod::Tfidf
                };
                let options = text::SearchOptions {
                    method,
                    k: top_k,
                    max_index_bytes: index_limit(max_index_mib)?,
                };
                // Validate the JSON path before publishing the file.
                let name = serde_json::to_value(&output)?;
                let report = options.search_csv(&catalog, query.as_deref(), &text, &output)?;
                let mut report = serde_json::to_value(report)?;
                report["output"] = name;
                print_measured(report, start)
            }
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
            Self::Inspect { model } => print_measured(text::inspect(&model)?, start),
            Self::Predict {
                input,
                with_embeddings,
            } => input.export(
                if with_embeddings {
                    Export::ProbabilitiesAndEmbeddings
                } else {
                    Export::Probabilities
                },
                start,
            ),
            Self::Evaluate {
                data,
                target,
                diagnostics,
            } => {
                let diagnostics = diagnostics.prepare()?;
                let model = Predictor::load(&data.model)?;
                if let Some(column) = diagnostics.group_by.as_deref() {
                    let report = model.evaluate_grouped_csv(
                        &data.input,
                        &data.text,
                        &target,
                        column,
                        data.batch_size,
                        diagnostics.percentages(),
                    )?;
                    diagnostics.save_grouped(&report.scores)?;
                    return print_measured(report, start);
                }
                let report = model.evaluate_csv(
                    &data.input,
                    &data.text,
                    &target,
                    data.batch_size,
                    diagnostics.percentages(),
                )?;
                diagnostics.save(&report.scores)?;
                print_measured(report, start)
            }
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
