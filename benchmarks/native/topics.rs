//! Fresh-process encoding, sparse training and prediction for UCI text.
//! Only the encoding step reads raw text. Models receive ordered binary rows.
mod news_data;
mod sentences;

use anyhow::{Result, ensure};
use clap::{Parser, Subcommand, ValueEnum};
use news_data::{Probabilities, Task, WIDTH, read_rows};
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    fs::{self, File},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    time::Instant,
};
use tabrivet::{
    ProcessMemory,
    features::{BinaryVocabulary, VocabularyLimits},
    matrix::{
        CsrBuilder, CsrMatrix,
        classifier::{Architecture, Classifier, Config, Output},
    },
};

const BUDGET: usize = 32 << 20;
const TERMS: &str = "terms.txt";
const MODEL: &str = "best.safetensors";

#[derive(Parser)]
struct Args {
    #[command(subcommand)]
    action: Action,
}

#[derive(Subcommand)]
enum Action {
    Encode {
        data: PathBuf,
        #[arg(value_parser = ["train", "validation", "test"])]
        split: String,
    },
    EncodeSentiment {
        root: PathBuf,
        #[arg(value_parser = ["words", "triples"])]
        encoding: String,
        #[arg(value_parser = ["train", "validation", "source_test", "target_test"])]
        split: String,
    },
    Fit {
        #[arg(long, value_enum, default_value = "news")]
        task: Task,
        data: PathBuf,
        dir: PathBuf,
        seed: u64,
        model: Model,
    },
    Predict {
        #[arg(long, value_enum, default_value = "news")]
        task: Task,
        data: PathBuf,
        dir: PathBuf,
        split: String,
    },
}

#[derive(Clone, Copy, ValueEnum)]
enum Model {
    Logistic,
    Relu32,
}

fn vocabulary(task: Task, data: &Path) -> Result<BinaryVocabulary> {
    let words = fs::read_to_string(data.join(TERMS))?;
    let vocab = BinaryVocabulary::from_terms(
        words.lines().map(str::to_owned).collect(),
        VocabularyLimits::default(),
    )?;
    ensure!(
        task.dimensions("train")?.1.contains(&vocab.terms().len()),
        "unexpected vocabulary size"
    );
    Ok(vocab)
}

fn save_terms(data: &Path, v: &BinaryVocabulary) -> Result<()> {
    let mut file = BufWriter::new(File::create_new(data.join(TERMS))?);
    for word in v.terms() {
        writeln!(file, "{word}")?;
    }
    Ok(file.flush()?)
}

fn encode(data: &Path, split: &str) -> Result<Value> {
    let path = data.join(format!("{split}.csv"));
    let mut reader = csv::Reader::from_path(&path)?;
    ensure!(
        reader
            .headers()?
            .iter()
            .eq(["timestamp", "story", "topic", "title"])
    );
    let vocab = if split == "train" {
        let titles = reader.records().map(|r| Ok(r?[3].to_owned()));
        let v = BinaryVocabulary::try_fit(titles, 3, VocabularyLimits::default())?;
        ensure!(v.terms().len() == WIDTH, "wrong training vocabulary size");
        save_terms(data, &v)?;
        reader = csv::Reader::from_path(&path)?;
        v
    } else {
        vocabulary(Task::News, data)?
    };
    let mut counts = [0usize; 4];
    let mut stories = HashMap::new();
    let mut groups = BufWriter::new(File::create_new(data.join(format!("{split}.groups")))?);
    let mut labels = BufWriter::new(File::create_new(data.join(format!("{split}.labels")))?);
    let titles = reader.records().map(|r| -> Result<String> {
        let r = r?;
        let y = r[2].parse::<u8>()?;
        ensure!(y < 4 && !r[1].is_empty(), "invalid label or story");
        counts[usize::from(y)] += 1;
        let next = u16::try_from(stories.len())?;
        let group = stories.entry(r[1].to_owned()).or_insert(next);
        groups.write_all(&group.to_le_bytes())?;
        labels.write_all(&[y])?;
        Ok(r[3].to_owned())
    });
    let x = vocab.try_transform(titles, BUDGET)?;
    labels.flush()?;
    groups.flush()?;
    let active = write_matrix(data, split, &x)?;
    Ok(
        json!({"matrix":x.summary(), "active_histogram":active, "topics":counts, "stories":stories.len()}),
    )
}

fn write_matrix(data: &Path, split: &str, x: &CsrMatrix) -> Result<Vec<usize>> {
    let s = x.summary();
    let mut out = BufWriter::new(File::create_new(data.join(format!("{split}.csr")))?);
    out.write_all(&(s.rows as u64).to_le_bytes())?;
    out.write_all(&(s.columns as u64).to_le_bytes())?;
    let mut active = Vec::new();
    for i in 0..s.rows {
        let row = x.row(i)?;
        if row.len() >= active.len() {
            active.resize(row.len() + 1, 0usize);
        }
        active[row.len()] += 1;
        out.write_all(&(row.len() as u64).to_le_bytes())?;
        for &(index, value) in row {
            out.write_all(&index.to_le_bytes())?;
            out.write_all(&value.to_le_bytes())?;
        }
    }
    out.flush()?;
    Ok(active)
}

fn matrix(task: Task, data: &Path, split: &str, columns: usize) -> Result<(CsrMatrix, Vec<usize>)> {
    let mut builder = CsrBuilder::new(columns, BUDGET)?;
    let (labels, width) = read_rows(task, data, split, |row| {
        builder.push_row(row.iter().map(|&i| (i, 1.)))
    })?;
    ensure!(width == columns, "wrong {split} width");
    Ok((
        builder.finish()?,
        labels.into_iter().map(usize::from).collect(),
    ))
}

fn fit(task: Task, data: &Path, dir: &Path, seed: u64, model: Model) -> Result<Value> {
    let start = Instant::now();
    let vocabulary = vocabulary(task, data)?;
    let width = vocabulary.terms().len();
    let arch = match model {
        Model::Logistic => Architecture::Logistic,
        Model::Relu32 => Architecture::Relu { hidden: 32 },
    };
    let cfg = Config {
        architecture: arch,
        classes: task.labels().len(),
        seed,
        epochs: if task == Task::News { 8 } else { 12 },
        active_inputs: if task == Task::Sentiment && vocabulary.terms().any(|s| s.starts_with('~'))
        {
            48
        } else {
            9
        },
        learning_rate: match model {
            Model::Logistic => 0.10,
            Model::Relu32 => 0.03,
        },
    };
    let (x, y) = matrix(task, data, "train", width)?;
    let (valid, labels) = matrix(task, data, "validation", width)?;
    let bytes = cfg.fit_bytes(y.len(), width)?;
    let fit = cfg.fit((&x, &y), (&valid, &labels), BUDGET)?;
    drop((x, y, valid, labels));
    let features = vocabulary.terms().map(str::to_owned).collect::<Vec<_>>();
    let names = task
        .labels()
        .iter()
        .copied()
        .map(String::from)
        .collect::<Vec<_>>();
    let hash = fit.model.save(&dir.join(MODEL), &features, &names)?;
    Ok(json!({
        "best_epoch":fit.best_epoch, "parameters":fit.model.parameters().len(),
        "online_loss":fit.history.iter().map(|e|e.online_loss).collect::<Vec<_>>(),
        "validation_loss":fit.history.iter().map(|e|e.validation_loss).collect::<Vec<_>>(),
        "fit_seconds":start.elapsed().as_secs_f64(), "fit_bytes":bytes,
        "content_sha256":hash,
    }))
}

fn predict(task: Task, data: &Path, dir: &Path, split: &str) -> Result<Value> {
    let start = Instant::now();
    let saved = Classifier::load(&dir.join(MODEL), BUDGET)?;
    ensure!(saved.labels == task.labels() && vocabulary(task, data)?.terms().eq(&saved.features));
    let (x, _) = matrix(task, data, split, saved.features.len())?;
    let mut csv = Probabilities::new(task, dir, split)?;
    saved
        .model
        .stream(&x, Output::Probabilities, 1024, |_, p| csv.push(p))?;
    csv.finish(x.shape().0)?;
    Ok(
        json!({"rows":x.shape().0, "predict_seconds":start.elapsed().as_secs_f64(),
        "content_sha256":saved.content_sha256}),
    )
}

fn main() -> Result<()> {
    let mut result = match Args::parse().action {
        Action::Encode { data, split } => encode(&data, &split)?,
        Action::EncodeSentiment {
            root,
            encoding,
            split,
        } => sentences::encode(&root, &encoding, &split)?,
        Action::Fit {
            task,
            data,
            dir,
            seed,
            model,
        } => fit(task, &data, &dir, seed, model)?,
        Action::Predict {
            task,
            data,
            dir,
            split,
        } => predict(task, &data, &dir, &split)?,
    };
    result["peak_rss_bytes"] = json!(ProcessMemory::capture().peak_rss_bytes);
    println!("{result}");
    Ok(())
}
