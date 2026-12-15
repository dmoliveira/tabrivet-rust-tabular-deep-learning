//! Resident inference on numeric slices, mixed borrowed rows and a dense control.
#[path = "row_files.rs"]
mod files;
use anyhow::{Context, Result, ensure};
use clap::{Args, ValueEnum};
use serde::Serialize;
use serde_json::{Value, json};
use std::{hint::black_box, path::PathBuf};
use tabrivet::{Ensemble, Prediction, Row, matrix::DenseMatrix};

#[derive(Clone, Copy, Serialize, ValueEnum)]
#[serde(rename_all = "lowercase")]
enum Format {
    Raw,
    Dense,
    Solo,
}

#[derive(Args)]
pub struct Input {
    dir: PathBuf,
    batch: usize,
    format: Format,
}

pub enum Request<'a> {
    Numbers(&'a [&'a [Option<f32>]]),
    Mixed(&'a [Row<'a>]),
    Dense(DenseMatrix),
}

impl Request<'_> {
    fn predict(&self, mean: &Ensemble) -> Result<Vec<Prediction>> {
        match black_box(self) {
            Self::Numbers(x) => mean.predict_batch(x),
            Self::Mixed(x) => mean.predict_mixed_batch(x),
            Self::Dense(x) => mean.predict_transformed(x),
        }
    }

    pub fn consume(&self, mean: &Ensemble) -> Result<()> {
        drop(black_box(self.predict(mean)?));
        Ok(())
    }
}

impl Input {
    pub fn load(&self) -> Result<Ensemble> {
        let paths =
            [42, 7, 123].map(|seed| self.dir.join(format!("TabRivet-{seed}/best.safetensors")));
        let n = if matches!(self.format, Format::Solo) {
            1
        } else {
            3
        };
        Ensemble::load(&paths[..n])
    }

    pub fn with_requests<T>(
        &self,
        mean: &Ensemble,
        run: impl FnOnce(&[Request<'_>]) -> Result<T>,
    ) -> Result<T> {
        let p = mean.profile();
        files::check(p, self.batch)?;
        if matches!(self.format, Format::Dense) {
            return run(&files::dense(&self.dir, p.inputs(), self.batch, |x| {
                Ok(Request::Dense(x))
            })?);
        }
        let mut csv = csv::Reader::from_path(self.dir.join("validation.csv"))?;
        let header = csv.headers()?;
        let find = |name: &String| {
            header
                .iter()
                .position(|k| k == name)
                .context("missing feature")
        };
        let columns = p
            .schema
            .features
            .iter()
            .map(find)
            .collect::<Result<Vec<_>>>()?;
        let levels = p
            .schema
            .categorical
            .iter()
            .map(find)
            .collect::<Result<Vec<_>>>()?;
        ensure!(!columns.is_empty());
        let mut numbers = Vec::new();
        let mut strings = Vec::new();
        let mut row = csv::StringRecord::new();
        while csv.read_record(&mut row)? {
            ensure!(numbers.len() < columns.len() * 8238, "too many rows");
            for &j in &columns {
                let x = row[j].trim();
                numbers.push((!x.is_empty()).then(|| x.parse::<f32>()).transpose()?);
            }
            strings.extend(levels.iter().map(|&j| row[j].trim().to_owned()));
        }
        ensure!(!numbers.is_empty());
        let values = numbers.chunks_exact(columns.len());
        if levels.is_empty() {
            let raw = values.collect::<Vec<_>>();
            let inputs = raw
                .chunks(self.batch)
                .map(Request::Numbers)
                .collect::<Vec<_>>();
            return run(&inputs);
        }
        let labels = strings
            .iter()
            .map(|s| (!s.is_empty()).then_some(s.as_str()))
            .collect::<Vec<_>>();
        let raw = values
            .zip(labels.chunks_exact(levels.len()))
            .map(|(x, c)| Row::new(x, c))
            .collect::<Vec<_>>();
        let inputs = raw
            .chunks(self.batch)
            .map(Request::Mixed)
            .collect::<Vec<_>>();
        run(&inputs)
    }

    pub fn verify(&self, mean: &Ensemble, requests: &[Request<'_>]) -> Result<Value> {
        let (rows, hash) = files::verify(
            mean.profile().schema.task,
            requests.iter().map(|x| x.predict(mean)),
        )?;
        Ok(json!({"format":self.format,"batch":self.batch,"rows":rows,
            "members":mean.member_sha256(),"csv_sha256":hash}))
    }
}
