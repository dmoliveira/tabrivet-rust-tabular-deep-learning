//! Separate processes for the external CSV control and the fitted matrix audit.
mod retail_key;

use anyhow::{Result, ensure};
use clap::Parser;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
};
use tabrivet::{Backend, Predictor, Row};

#[derive(Parser)]
enum Job {
    /// Read the raw splits and write ordinary categorical CSVs.
    Manual {
        source: PathBuf,
        output: PathBuf,
        buckets: usize,
        #[arg(long)]
        test_only: bool,
    },
    /// Check dense and CSR transformations, optionally exporting the tree inputs.
    Matrix {
        model: PathBuf,
        input: PathBuf,
        #[arg(long, requires = "labels")]
        features: Option<PathBuf>,
        #[arg(long, requires = "features")]
        labels: Option<PathBuf>,
    },
}

fn input(path: &Path) -> Result<csv::Reader<File>> {
    let mut csv = csv::Reader::from_path(path)?;
    ensure!(
        csv.headers()?
            .iter()
            .eq(["frequency", "recency", "key", "bought"])
    );
    Ok(csv)
}

fn manual(source: &Path, output: &Path, buckets: usize, test_only: bool) -> Result<()> {
    ensure!(matches!(buckets, 256 | 1024));
    fs::create_dir(output)?;
    let mut rows = 0;
    let files: &[&str] = if test_only {
        &["test.csv"]
    } else {
        &["train.csv", "validation.csv"]
    };
    for file in files {
        let mut csv = input(&source.join(file))?;
        let mut out = BufWriter::new(File::create_new(output.join(file))?);
        writeln!(out, "frequency,recency,key,bought")?;
        let mut record = csv::StringRecord::new();
        while csv.read_record(&mut record)? {
            let bucket = retail_key::bucket(&record[2], buckets);
            writeln!(
                out,
                "{},{},b{bucket:04},{}",
                &record[0], &record[1], &record[3]
            )?;
            rows += 1;
        }
        out.flush()?;
    }
    println!(
        "{}",
        json!({"rows":rows, "buckets":buckets,
        "peak_rss_bytes":proc_memstat::snapshot().peak_rss.filter(|&n| n > 0)})
    );
    Ok(())
}

struct Output {
    file: Option<BufWriter<File>>,
    hash: Sha256,
}

impl Output {
    fn new(path: Option<PathBuf>) -> Result<Self> {
        Ok(Self {
            file: path.map(File::create_new).transpose()?.map(BufWriter::new),
            hash: Sha256::new(),
        })
    }

    fn append(&mut self, values: &[f32]) -> Result<()> {
        let mut bytes = [0; 8192];
        for chunk in values.chunks(bytes.len() / 4) {
            for (dst, x) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(chunk) {
                *dst = x.to_le_bytes();
            }
            let data = &bytes[..chunk.len() * 4];
            self.hash.update(data);
            if let Some(out) = &mut self.file {
                out.write_all(data)?;
            }
        }
        Ok(())
    }

    fn finish(mut self) -> Result<String> {
        if let Some(out) = &mut self.file {
            out.flush()?;
        }
        Ok(hex::encode(self.hash.finalize()))
    }
}

fn matrix(
    model: &Path,
    path: &Path,
    features: Option<PathBuf>,
    labels: Option<PathBuf>,
) -> Result<()> {
    let model = Predictor::load(model, Backend::Cpu)?;
    let width = model.profile().inputs();
    let categories = model.profile().vocabularies.len();
    ensure!(categories <= 1 && model.profile().columns.len() == 2);
    let mut csv = input(path)?;
    let mut records = csv.deserialize::<(f32, f32, String, f32)>();
    let (mut x, mut y) = (Output::new(features)?, Output::new(labels)?);
    let mut count = 0;
    loop {
        let batch = records
            .by_ref()
            .take(512)
            .collect::<csv::Result<Vec<_>>>()?;
        if batch.is_empty() {
            break;
        }
        let mut labels = Vec::with_capacity(batch.len());
        let cells = batch
            .iter()
            .map(|(a, b, key, label)| {
                labels.push(*label);
                ([Some(*a), Some(*b)], [Some(key.as_str())])
            })
            .collect::<Vec<_>>();
        let rows = cells
            .iter()
            .map(|(numbers, cat)| Row::new(numbers, &cat[..categories]))
            .collect::<Vec<_>>();
        let dense = model.transform_batch(&rows)?;
        let sparse = model.transform_sparse(&rows, 1 << 20)?;
        ensure!(
            dense == sparse.to_dense(4 << 20)?,
            "dense and CSR inputs differ"
        );
        x.append(dense.as_flat())?;
        y.append(&labels)?;
        count += rows.len();
    }
    println!(
        "{}",
        json!({"rows":count, "columns":width, "sha256":x.finish()?,
        "labels_sha256":y.finish()?, "content_sha256":model.content_sha256()})
    );
    Ok(())
}

fn main() -> Result<()> {
    match Job::parse() {
        Job::Manual {
            source,
            output,
            buckets,
            test_only,
        } => manual(&source, &output, buckets, test_only),
        Job::Matrix {
            model,
            input,
            features,
            labels,
        } => matrix(&model, &input, features, labels),
    }
}
