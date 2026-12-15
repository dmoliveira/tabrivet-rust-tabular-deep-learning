//! Print a compact report using a tabular or text classifier and a labeled CSV.
use anyhow::Result;
use clap::Parser;
use std::path::PathBuf;
use tabrivet::{Backend, Predictor, text};

#[derive(Parser)]
struct Args {
    /// Path to a saved classifier.
    model: PathBuf,
    /// Labeled CSV.
    input: PathBuf,
    /// Column to group by. The values need not be sorted.
    column: String,
    /// Use a sparse text model with CSV columns named text and label.
    #[arg(long)]
    text: bool,
}

fn main() -> Result<()> {
    let args = Args::parse();
    // ANCHOR: evaluate
    let report = if args.text {
        let model = text::Predictor::load(&args.model)?;
        model
            .evaluate_grouped_csv(&args.input, "text", "label", &args.column, 128, &[])?
            .scores
    } else {
        let model = Predictor::load(&args.model, Backend::Cpu)?;
        model.grouped_classification_report(&args.input, &args.column, 512, &[])?
    };
    print!("{}", report.table()?);
    // ANCHOR_END: evaluate
    Ok(())
}
