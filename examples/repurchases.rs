//! Make a binary table from earlier purchases. Run with a new output directory.
mod retail;

use anyhow::Result;
use clap::Parser;
use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
};
use tabrivet::{baskets::PurchaseLog, matrix::DenseMatrix};

#[derive(Parser)]
#[command(about = "Did the same shopper buy this product again in the next 61 days?")]
struct Args {
    /// New directory for the split CSVs and repurchase.yaml.
    output: PathBuf,
    /// Also write October–November labels. Leave out while choosing a model.
    #[arg(long)]
    include_test: bool,
    /// Also write three shared CPU recipes (128.yaml, 256.yaml and 4096.yaml).
    #[arg(long)]
    shared: bool,
}

// ANCHOR: table
fn write_split(log: &PurchaseLog, path: &Path, cutoffs: &[u32]) -> Result<usize> {
    let mut csv = BufWriter::new(File::create_new(path)?);
    writeln!(csv, "frequency,recency,key,bought")?;
    let mut rows = 0;
    for &day in cutoffs {
        let (past, future) = log.window(day..day + 61)?;
        // Keep every earlier pair, including shoppers with no later purchases.
        for (row, shopper) in past.shoppers().iter().enumerate() {
            let history = past.history().row(row)?;
            for (&(item, frequency), &age) in history.iter().zip(past.item_ages(row)?) {
                let bought = future.get(row, item as usize)?;
                writeln!(csv, "{frequency},{age},{shopper}:{item},{bought}")?;
                rows += 1;
            }
        }
    }
    csv.flush()?;
    Ok(rows)
}
// ANCHOR_END: table

fn main() -> Result<()> {
    let Args {
        output,
        include_test,
        shared,
    } = Args::parse();
    let retail::Retail { names, events } = retail::load(Path::new("examples/retail"))?;
    // Only the catalog size is needed. There are no text features in this task.
    let items = DenseMatrix::from_flat(1, vec![0.; names.len()])?;
    let end = if include_test { 365 } else { 304 };
    let log = PurchaseLog::new(items, events.into_iter().filter(|e| e.0 < end))?;
    if let Some(parent) = output.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::create_dir(&output)?;
    let train = write_split(&log, &output.join("train.csv"), &[121, 182])?;
    let validation = write_split(&log, &output.join("validation.csv"), &[243])?;
    let test = include_test
        .then(|| write_split(&log, &output.join("test.csv"), &[304]))
        .transpose()?;
    File::create_new(output.join("repurchase.yaml"))?
        .write_all(include_bytes!("retail/repurchase.yaml"))?;
    if shared {
        // Preserve the original recipe's formatting for the benchmark hashes.
        let recipe = include_str!("retail/repurchase.yaml")
            .replace("model: {", "model: {shared_members: 3, ");
        for buckets in [128, 256, 4096] {
            let text = recipe.replace("key: 256", &format!("key: {buckets}"));
            File::create_new(output.join(format!("{buckets}.yaml")))?.write_all(text.as_bytes())?;
        }
    }
    println!(
        "{}",
        serde_json::json!({"directory":output, "train":train, "validation":validation, "test":test})
    );
    Ok(())
}
