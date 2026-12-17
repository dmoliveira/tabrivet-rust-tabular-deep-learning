//! From the repository root:
//! `cargo tabrivet tune examples/spam/classifier.yaml --grid examples/ensemble.yaml --run runs/inbox`
//! `cargo run --locked --no-default-features --example ensemble_review -- runs/inbox/trial-001`
use anyhow::{Context, Result, ensure};
use std::path::{Path, PathBuf};
use tabrivet::{ClassificationReport, Ensemble};

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1).map(PathBuf::from);
    let trial = args.next().context("pass the Spambase trial directory")?;
    ensure!(args.next().is_none(), "expected TRIAL");
    review(&trial)
}

// ANCHOR: review
fn review(trial: &Path) -> Result<()> {
    let paths = [42, 7, 123].map(|seed| trial.join(format!("seed-{seed}/best.safetensors")));
    let models = Ensemble::load(&paths)?;
    let csv = Path::new("examples/spam/validation.csv");
    let report = models.grouped_classification_report(csv, "word_freq_make", 512, &[10])?;
    let counts = |scores: &ClassificationReport| -> Result<_> {
        let review = scores.review.as_ref().context("expected a binary review")?;
        let budget = review.budgets.first().context("expected a 10% budget")?;
        Ok((budget.reviewed, budget.expected_positives))
    };
    let (read, hits) = counts(&report.overall)?;
    println!("One queue: review {read}, expect {hits:.2} spam messages");
    let mut places = 0;
    let mut found = 0.;
    for group in &report.groups {
        let (read, hits) = counts(&group.scores)?;
        places += read;
        found += hits;
    }
    println!(
        "{} queues: review {places}, expect {found:.2} spam messages",
        report.groups.len()
    );
    Ok(())
}
// ANCHOR_END: review
