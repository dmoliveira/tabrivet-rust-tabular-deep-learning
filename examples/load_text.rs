//! Check the expected model identity once, then reuse a predictor across messages.
use anyhow::{Result, ensure};
use clap::Parser;
use std::path::{Path, PathBuf};
use tabrivet::text::Predictor;

#[derive(Parser)]
struct Args {
    /// Text model exported by `tabrivet text train`.
    model: PathBuf,
    /// The content_sha256 recorded when the model was approved.
    #[arg(long)]
    expected: Option<String>,
    /// One or more quoted messages.
    #[arg(required = true)]
    messages: Vec<String>,
}

fn main() -> Result<()> {
    let args = Args::parse();
    predict(&args.model, args.expected.as_deref(), &args.messages)
}

// ANCHOR: predict
fn predict(path: &Path, expected: Option<&str>, messages: &[String]) -> Result<()> {
    let model = Predictor::load(path)?;
    if let Some(id) = expected {
        ensure!(model.content_sha256() == id, "unexpected text model");
    }
    let mut session = model.session()?;
    for message in messages {
        let scores = session.predict_one(message)?;
        println!("{message}");
        for (label, p) in model.labels().iter().zip(scores) {
            println!("  {label}: {:.2}%", p * 100.);
        }
    }
    Ok(())
}
// ANCHOR_END: predict
