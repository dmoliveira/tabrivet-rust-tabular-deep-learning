//! Repeatable preprocessing for the pinned UCI Bike Sharing hourly data.
use anyhow::{Context, Result, ensure};
use clap::Parser;
use sha2::{Digest, Sha256};
use std::{collections::BTreeSet, fs, path::PathBuf};
use tabrivet::config::{Config, Data, FORMAT, Model, Schema, Task, Training};

const SHA: &str = "e03de4ee4ef4dc376ac6e04bf829673c6269e8eba5c60fa121640fa2f829504f";
const CATEGORICAL: [&str; 8] = [
    "season",
    "yr",
    "mnth",
    "hr",
    "holiday",
    "weekday",
    "workingday",
    "weathersit",
];
const NUMERIC: [&str; 4] = ["temp", "atemp", "hum", "windspeed"];

#[derive(Parser)]
struct Args {
    /// The unchanged hour.csv from UCI.
    source: PathBuf,
    /// New destination directory.
    destination: PathBuf,
}

fn split(date: &str) -> usize {
    if date < "2012-07-01" {
        0
    } else if date < "2012-10-01" {
        1
    } else {
        2
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(
        fs::metadata(&args.source)?.len() == 1_156_736,
        "unexpected hour.csv size"
    );
    let bytes = fs::read(&args.source)?;
    ensure!(
        hex::encode(Sha256::digest(&bytes)) == SHA,
        "unexpected hour.csv digest"
    );
    let mut input = csv::Reader::from_reader(bytes.as_slice());
    let header = input.headers()?.clone();
    let col = |name: &str| {
        header
            .iter()
            .position(|s| s == name)
            .expect("pinned UCI columns")
    };
    let date = col("dteday");
    let mut vocabulary = BTreeSet::new();
    for row in input.records() {
        let row = row?;
        if split(&row[date]) == 0 {
            for name in CATEGORICAL {
                let i = col(name);
                vocabulary.insert((i, row[i].parse::<u8>()?));
            }
        }
    }
    let mut features: Vec<_> = vocabulary
        .iter()
        .map(|&(i, v)| format!("{}_{v}", &header[i]))
        .collect();
    features.extend(NUMERIC.map(str::to_owned));
    ensure!(features.len() == 61, "training vocabulary mismatch");

    let dir = args.destination;
    if let Some(parent) = dir.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::create_dir(&dir).context("use a new destination")?;
    let mut writers = Vec::new();
    for file in ["train.csv", "validation.csv", "test.csv"] {
        let mut w = csv::Writer::from_writer(fs::File::create_new(dir.join(file))?);
        w.write_record(features.iter().map(String::as_str).chain(["cnt"]))?;
        writers.push(w);
    }
    let mut counts = [0; 3];
    for row in csv::Reader::from_reader(bytes.as_slice()).records() {
        let row = row?;
        let part = split(&row[date]);
        counts[part] += 1;
        let mut values = csv::StringRecord::new();
        for &(i, v) in &vocabulary {
            values.push_field(if row[i].parse::<u8>()? == v { "1" } else { "0" });
        }
        for name in NUMERIC {
            values.push_field(&row[col(name)]);
        }
        values.push_field(&row[col("cnt")]);
        writers[part].write_record(&values)?;
    }
    for w in &mut writers {
        w.flush()?;
    }
    ensure!(counts == [13003, 2208, 2168], "unexpected split");
    for seed in [7, 41, 2026] {
        let config = Config {
            version: FORMAT,
            data: Data {
                train: "train.csv".into(),
                validation: "validation.csv".into(),
            },
            schema: Schema {
                task: Task::Regression,
                target: "cnt".into(),
                features: features.clone(),
                classes: None,
            },
            model: Model {
                width: 64,
                blocks: 1,
            },
            training: Training {
                seed,
                epochs: 80,
                patience: 10,
                batch_size: 128,
                shuffle_batches: 128,
                ..Training::default()
            },
        };
        config.write_new(&dir.join(format!("seed-{seed}.toml")))?;
    }
    println!("Generated 61 features and {counts:?} training, validation and held-out test rows.");
    Ok(())
}
