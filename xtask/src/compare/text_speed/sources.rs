//! Ground the five workloads in earlier, independently checked predictions.
//! A CLI export adds a winning label and `p_` prefixes to the study CSV.
use super::{Args, RESULTS};
use crate::{
    compare::{digest, read_json, sentiment, text::Fit, topics},
    install::sha256,
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::{Path, PathBuf};

#[derive(Serialize, Deserialize, PartialEq)]
pub(super) struct Case {
    pub name: String,
    pub rows: usize,
    pub features: usize,
    pub active_entries: usize,
    pub empty_rows: usize,
    pub input_sha256: String,
    pub content_sha256: String,
    pub csr_sha256: String,
    probabilities_sha256: String,
}

fn study(
    name: &str,
    matrix: &Value,
    empty_rows: usize,
    input: &str,
    csr: &str,
    fit: &Fit,
) -> Result<Case> {
    ensure!(fit.method == "logistic" && fit.seed == 42);
    Ok(Case {
        name: name.into(),
        rows: serde_json::from_value(matrix["rows"].clone())?,
        features: serde_json::from_value(matrix["columns"].clone())?,
        active_entries: serde_json::from_value(matrix["nonzero"].clone())?,
        empty_rows,
        input_sha256: input.into(),
        content_sha256: fit.identity().into(),
        csr_sha256: csr.into(),
        probabilities_sha256: fit.exports["validation"].csv_sha256.clone(),
    })
}

const SENTIMENT: [&str; 2] = ["negative", "positive"];
const DINNER: &str = "examples/reviews/new.csv";

pub(super) fn cases() -> Result<Vec<Case>> {
    let editor = read_json(Path::new("design/reviews.json"))?;
    let mut cases = Vec::new();
    for (i, (name, features, active, empty, model, csr)) in [
        (
            "reviews-words",
            84,
            6,
            2,
            "24a3ba655a574338c4e4256e5226b0ff3da38b5cb513ddcad36543b0bc010e8f",
            "1266877ed2b6809522e63cc09aac32853c10578207e79bea9d68fec3dbfa1e7a",
        ),
        (
            "reviews-triples",
            433,
            81,
            0,
            "f3b0156f76e3a56d613e8b4a7fbfdc944f5ce658e804c7e9c574aa0a82f45603",
            "cf66cf764daf74b5fab314401ce3392b9f3a3de7741382d13e6af7bbe69f21cd",
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let mut csv = csv::Writer::from_writer(Vec::new());
        csv.write_record(SENTIMENT)?;
        let reviews = editor.as_array().context("missing editor rows")?;
        ensure!(reviews.len() == 6);
        for row in reviews {
            // The last mask keeps every word in the original review.
            let full = row["probabilities"]
                .as_array()
                .and_then(|a| a.last())
                .context("missing full review")?;
            csv.serialize(serde_json::from_value::<[f32; 2]>(full[i].clone())?)?;
        }
        cases.push(Case {
            name: name.into(),
            rows: 6,
            features,
            active_entries: active,
            empty_rows: empty,
            input_sha256: digest(Path::new(DINNER))?,
            content_sha256: model.into(),
            csr_sha256: csr.into(),
            probabilities_sha256: sha256(csv.into_inner()?.as_slice())?,
        });
    }
    let reviews = sentiment::manifest(Path::new(RESULTS))?;
    let data = &reviews.inputs["validation"];
    for (i, name) in ["words", "triples"].into_iter().enumerate() {
        let e = &data.encodings[i];
        cases.push(study(
            name,
            &e.matrix,
            e.active_histogram[0],
            data.source["sha256"]
                .as_str()
                .context("missing sentence digest")?,
            &e.csr_sha256,
            &reviews.fits[name][0],
        )?);
    }
    let topics = topics::manifest(Path::new(RESULTS))?;
    let data = &topics.inputs["validation"];
    cases.push(study(
        "news",
        &data.matrix,
        data.active_histogram[0],
        &data.hashes["csv"],
        &data.hashes["csr"],
        &topics.fits[0],
    )?);
    Ok(cases)
}

impl Case {
    pub fn paths(&self, args: &Args) -> Result<(PathBuf, PathBuf, &'static str)> {
        if let Some(encoding) = self.name.strip_prefix("reviews-") {
            let dir = args.reviews.as_ref().context("missing --reviews")?;
            Ok((
                dir.join(encoding).join("best.safetensors"),
                DINNER.into(),
                "text",
            ))
        } else if self.name == "news" {
            let dir = args.topics.as_ref().context("missing --topics")?;
            Ok((
                dir.join("logistic-42/best.safetensors"),
                dir.join("news/validation.csv"),
                "title",
            ))
        } else {
            let dir = args.sentiment.as_ref().context("missing --sentiment")?;
            Ok((
                dir.join(&self.name).join("logistic-42/best.safetensors"),
                dir.join("sentences/validation.csv"),
                "text",
            ))
        }
    }

    pub fn check_predictions(&self, path: &Path) -> Result<()> {
        let labels: &[&str] = if self.name == "news" {
            &["business", "entertainment", "health", "technology"]
        } else {
            &SENTIMENT
        };
        let mut input = csv::Reader::from_path(path)?;
        let mut canonical = csv::Writer::from_writer(Vec::new());
        canonical.write_record(labels)?;
        let header = input.headers()?;
        ensure!(
            header.get(0) == Some("prediction")
                && header
                    .iter()
                    .skip(1)
                    .map(|s| s.strip_prefix("p_"))
                    .eq(labels.iter().copied().map(Some))
        );
        for row in input.records() {
            let row = row?;
            let mut best = 0;
            let mut max = f32::NEG_INFINITY;
            for (i, s) in row.iter().skip(1).enumerate() {
                let p = s.parse::<f32>()?;
                if p > max {
                    best = i;
                    max = p;
                }
            }
            ensure!(&row[0] == labels[best], "wrong winning label");
            canonical.write_record(row.iter().skip(1))?;
        }
        ensure!(
            sha256(canonical.into_inner()?.as_slice())? == self.probabilities_sha256,
            "predictions differ from the frozen study"
        );
        Ok(())
    }
}
