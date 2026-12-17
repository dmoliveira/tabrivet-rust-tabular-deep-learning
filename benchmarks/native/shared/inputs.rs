//! The three fixed, numeric selection files. Keep preprocessing outside
//! fitted-input calls, but inside all calls that accept borrowed rows.
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{fs, path::Path};
use tabrivet::{
    Backend, ClassScore, Prediction, Predictor, Row, Task, Temperature, TemperatureScaled,
    matrix::{CsrMatrix, DenseMatrix},
};

pub const PLAN: &str = include_str!("../../shared-scratch-protocol.md");

pub fn digest(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

fn check(dataset: &str, file: &str, hash: &str) -> Result<()> {
    let line = format!("{hash}  {dataset}/{file}");
    ensure!(
        PLAN.lines().any(|s| s == line),
        "unexpected {dataset}/{file}"
    );
    Ok(())
}

pub struct Data {
    pub name: &'static str,
    pub k: usize,
    pub model: Predictor,
    pub temperature: Option<Temperature>,
    pub identity: Value,
    numbers: Vec<Option<f32>>,
    pinned: bool,
}

impl Data {
    pub fn open(dir: &Path, pinned: bool) -> Result<Self> {
        let shared = dir.join("shared");
        let model = Predictor::load(&shared.join("best.safetensors"), Backend::Cpu)?;
        let p = model.profile();
        let (name, count, channels, width, blocks, k) = match p.schema.task {
            Task::Regression => ("airfoil", 307, 10, 32, 2, 0),
            Task::Binary => ("spam", 425, 114, 48, 1, 1),
            Task::Multiclass if p.schema.classes == Some(10) => ("digits", 364, 128, 96, 2, 3),
            _ => anyhow::bail!("expected Airfoil, Spambase or Digits"),
        };
        ensure!(
            p.model.shared_members == 3
                && p.model.width == width
                && p.model.blocks == blocks
                && p.inputs() == channels
                && p.schema.features.len() * 2 == channels
                && p.schema.categorical.is_empty(),
            "unexpected {name} profile"
        );
        let path = dir.join("validation.csv");
        ensure!(
            path.metadata()?.len() <= 128 << 10,
            "oversized selection file"
        );
        let bytes = fs::read(path)?;
        let input = digest(&bytes);
        check(name, "validation.csv", &input)?;
        if pinned {
            check(name, "model", model.content_sha256())?;
        }
        let mut csv = csv::Reader::from_reader(bytes.as_slice());
        let header = csv.headers()?;
        let columns = p
            .schema
            .features
            .iter()
            .map(|name| {
                header
                    .iter()
                    .position(|s| s == name)
                    .context("missing feature")
            })
            .collect::<Result<Vec<_>>>()?;
        let mut numbers = Vec::with_capacity(count * columns.len());
        for row in csv.records() {
            let row = row?;
            for &j in &columns {
                numbers.push(Some(row[j].parse()?));
            }
        }
        ensure!(numbers.len() == count * columns.len());
        let (temperature, sidecar) = if k == 0 {
            (None, None)
        } else {
            let path = shared.join("temperature.json");
            let t = Temperature::load(&path)?;
            model.temperature_scaled(&t)?;
            let hash = digest(&fs::read(path)?);
            if pinned {
                check(name, "temperature.json", &hash)?;
            }
            (Some(t), Some(hash))
        };
        let identity = json!({
            "dataset": name, "rows": count, "input_sha256": input,
            "content_sha256": model.content_sha256(), "sidecar_sha256": sidecar,
            "temperature": temperature.as_ref().map(Temperature::value),
        });
        Ok(Self {
            name,
            k,
            model,
            temperature,
            identity,
            numbers,
            pinned,
        })
    }

    pub fn rows(&self) -> Vec<Row<'_>> {
        self.numbers
            .chunks_exact(self.model.profile().schema.features.len())
            .map(|r| Row::new(r, &[]))
            .collect()
    }

    pub fn check_output(&self, scaled: bool, k: usize, hash: &str) -> Result<()> {
        if self.pinned {
            let mode = if scaled { "scaled" } else { "raw" };
            let suffix = if k == 0 { "" } else { "-top" };
            check(self.name, &format!("{mode}{suffix}.csv"), hash)?;
        }
        Ok(())
    }
}

pub enum Request<'a> {
    Row(Row<'a>),
    Rows(&'a [Row<'a>]),
    Dense(DenseMatrix),
    Csr(CsrMatrix),
}

pub enum Answer {
    Row(Prediction),
    Rows(Vec<Prediction>),
    Top(Vec<ClassScore>),
    Lists(Vec<Vec<ClassScore>>),
}

impl Request<'_> {
    pub fn score(
        &self,
        model: &Predictor,
        view: Option<&TemperatureScaled<'_>>,
        k: usize,
    ) -> Result<Answer> {
        Ok(match (self, view, k) {
            (Self::Row(r), None, 0) => Answer::Row(model.predict_mixed(r.numeric, r.categorical)?),
            (Self::Row(r), Some(m), 0) => Answer::Row(m.predict(*r)?),
            (Self::Rows(r), None, 0) => Answer::Rows(model.predict_mixed_batch(r)?),
            (Self::Rows(r), Some(m), 0) => Answer::Rows(m.predict_batch(r)?),
            (Self::Dense(d), None, 0) => Answer::Rows(model.predict_transformed(d)?),
            (Self::Dense(d), Some(m), 0) => Answer::Rows(m.predict_transformed(d)?),
            (Self::Csr(c), None, 0) => Answer::Rows(model.predict_sparse(c)?),
            (Self::Csr(c), Some(m), 0) => Answer::Rows(m.predict_sparse(c)?),
            (Self::Row(r), None, _) => Answer::Top(model.top_classes(*r, k)?),
            (Self::Row(r), Some(m), _) => Answer::Top(m.top_classes(*r, k)?),
            (Self::Rows(r), None, _) => Answer::Lists(model.top_classes_batch(r, k)?),
            (Self::Rows(r), Some(m), _) => Answer::Lists(m.top_classes_batch(r, k)?),
            (Self::Csr(c), None, _) => Answer::Lists(model.top_classes_sparse(c, k)?),
            (Self::Csr(c), Some(m), _) => Answer::Lists(m.top_classes_sparse(c, k)?),
            (Self::Dense(_), _, _) => anyhow::bail!("no fitted dense shortlist API"),
        })
    }
}
