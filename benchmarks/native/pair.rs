//! Fit one Rust benchmark model and freeze the dense inputs for both workers.
use anyhow::{Context, Result, ensure};
use clap::Parser;
use serde_json::json;
use std::{
    fs,
    io::{BufWriter, Write},
    path::{Path, PathBuf},
};
use tabrivet::{Backend, Config, Predictor, train};

#[derive(Parser)]
struct Args {
    config: PathBuf,
    directory: PathBuf,
    seed: u64,
    #[arg(long)]
    include_test: bool,
}

fn table(path: &Path, config: &Config, output: &Path, split: &str) -> Result<usize> {
    let mut csv = csv::Reader::from_path(path)?;
    let header = csv.headers()?;
    let column = |name: &str| {
        header
            .iter()
            .position(|s| s == name)
            .context("missing benchmark column")
    };
    let features = config
        .schema
        .features
        .iter()
        .map(|name| column(name))
        .collect::<Result<Vec<_>>>()?;
    let label = column(&config.schema.target)?;
    let name = if split == "validation" {
        "input"
    } else {
        split
    };
    let mut inputs = BufWriter::new(fs::File::create_new(output.join(format!("{name}.f32")))?);
    let mut labels = BufWriter::new(fs::File::create_new(
        output.join(format!("{split}.labels")),
    )?);
    let mut count = 0;
    for row in csv.records() {
        let row = row?;
        for &i in &features {
            let value = row[i].parse::<f32>()?;
            ensure!(value.is_finite(), "non-finite input");
            inputs.write_all(&value.to_le_bytes())?;
        }
        labels.write_all(&row[label].parse::<f32>()?.to_le_bytes())?;
        count += 1;
    }
    inputs.flush()?;
    labels.flush()?;
    Ok(count)
}

fn main() -> Result<()> {
    let args = Args::parse();
    let mut config = Config::load(&args.config)?;
    for name in &config.schema.features {
        ensure!(
            !matches!(
                name.as_str(),
                "species" | "virginica" | "cnt" | "casual" | "registered" | "instant" | "dteday"
            ),
            "label or identifier in benchmark inputs: {name}"
        );
    }
    config.training.seed = args.seed;
    config.training.threads = 1;
    let dir = &args.directory;
    let report = train::train(&config, dir, None, train::Options::default())?;
    let model = Predictor::load(&dir.join("best.safetensors"), Backend::Cpu)?;
    let mut meta = json!({"task":config.schema.task, "seed":args.seed,
        "fit_peak_rss_bytes":{"TabRivet":report.memory.peak_rss_bytes},
        "features":config.schema.features.len(),
        "classes":if config.schema.task.is_classification() {config.schema.classes.unwrap_or(2)} else {0},
        "TabRivet":report.best.context("no best epoch")?.epoch});
    let base = config
        .data
        .train
        .parent()
        .context("missing training path")?;
    for split in ["train", "validation", "test"] {
        if split == "test" && !args.include_test {
            continue;
        }
        let path = match split {
            "train" => config.data.train.clone(),
            "validation" => config.data.validation.clone(),
            _ => base.join("test.csv"),
        };
        let rows = table(&path, &config, dir, split)?;
        if split == "train" {
            continue;
        }
        let output = if split == "test" {
            "TabRivet-test.csv"
        } else {
            "TabRivet.csv"
        };
        model.predict_csv(&path, &dir.join(output), config.training.batch_size)?;
        if split == "validation" {
            meta["rows"] = json!(rows);
        }
    }
    println!("{meta}");
    Ok(())
}
