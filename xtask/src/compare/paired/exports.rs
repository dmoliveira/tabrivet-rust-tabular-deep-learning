//! Concatenate exact prediction CSVs in first-occurrence order. Repeated
//! outputs (e.g. deterministic trees) need only a second digest reference.
use super::{digest, valid_hash};
use crate::install::sha256;
use anyhow::{Context, Result, ensure};
use flate2::{Compression, bufread::GzDecoder, write::GzEncoder};
use serde_json::{Value, json};
use std::{
    collections::BTreeSet,
    fs,
    io::{BufRead, BufReader, BufWriter, Read, Write},
    path::{Path, PathBuf},
};

pub(super) const CSV: &str = "out-of-fold.csv";

/// Material needed to replay a saved run without fitting. The original
/// report retains its measured costs, while `expected` is just the score.
pub(super) struct SavedRun {
    pub report: Value,
    pub csv: Vec<u8>,
    pub expected: Value,
}

/// Compare the whole nested report, including ranking cutoffs. Only scores
/// have rounding tolerances. Counts, weights, positions and digests are exact.
pub(super) fn scores_agree(actual: &Value, expected: &Value) -> bool {
    match (actual, expected) {
        (Value::Object(a), Value::Object(b)) => {
            a.len() == b.len()
                && b.iter().all(|(key, value)| {
                    let Some(got) = a.get(key) else { return false };
                    let tolerance = match key.as_str() {
                        "rmse" | "mae" | "r2" => 1e-9,
                        "accuracy" | "log_loss" | "macro_f1" | "ndcg_at_10" | "mrr_at_10"
                        | "ndcg" | "mrr" | "map" | "recall" | "precision" | "hit_rate" => 1e-12,
                        _ => return scores_agree(got, value),
                    };
                    got.as_f64()
                        .zip(value.as_f64())
                        .is_some_and(|(x, y)| (x - y).abs() <= tolerance)
                })
        }
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(x, y)| scores_agree(x, y))
        }
        _ => actual == expected,
    }
}

pub(super) fn model(id: usize) -> String {
    format!("fold-{id:03}/fit/best.safetensors")
}

/// Bind physical files to their reported positions before replacing the
/// machine-specific prefix. Both chronological and grouped runs use these paths.
pub(super) fn relative_paths(run: &Path, report: &mut Value) -> Result<()> {
    let folds = report["folds"].as_array_mut().context("missing folds")?;
    for (id, entry) in folds.iter_mut().enumerate() {
        let path = &mut entry["model"];
        ensure!(
            *path == json!(run.join(model(id))),
            "changed model location"
        );
        *path = model(id).into();
    }
    if let Some(csv) = report.get_mut("out_of_fold") {
        ensure!(
            csv["path"] == json!(run.join(CSV)),
            "changed prediction path"
        );
        csv["path"] = CSV.into();
    }
    Ok(())
}

pub(super) fn predictions(bytes: &[u8], rows: usize, classes: usize) -> Result<Vec<f64>> {
    let mut csv = csv::Reader::from_reader(bytes);
    let expected = std::iter::once("prediction".to_owned())
        .chain((0..classes).map(|i| format!("probability_{i}")));
    ensure!(
        csv.headers()?.iter().eq(expected),
        "wrong prediction columns"
    );
    let n = rows * (classes + 1);
    let mut values = Vec::with_capacity(n);
    let mut record = csv::StringRecord::new();
    while csv.read_record(&mut record)? {
        ensure!(values.len() < n, "too many prediction rows");
        for field in &record {
            values.push(field.parse()?);
        }
    }
    ensure!(values.len() == n, "truncated prediction CSV");
    Ok(values)
}

/// Rank by the original keys, then read the returned probabilities from
/// the served distribution. Calibration can introduce new ties.
pub(super) fn shortlist(raw: &[f64], served: &[f64], classes: usize, k: usize) -> Result<Vec<u8>> {
    ensure!(
        raw.len() == served.len()
            && raw.len().is_multiple_of(classes + 1)
            && (1..=classes).contains(&k)
    );
    let mut writer = csv::WriterBuilder::new()
        .has_headers(false)
        .from_writer(vec![]);
    writer.write_record(
        (1..=k).flat_map(|i| [format!("class_rank_{i}"), format!("probability_rank_{i}")]),
    )?;
    let mut order: Vec<_> = (0..classes).collect();
    let mut answer = Vec::with_capacity(k);
    for (p, q) in raw
        .chunks_exact(classes + 1)
        .zip(served.chunks_exact(classes + 1))
    {
        order.sort_unstable_by(|&a, &b| {
            p[b + 1]
                .partial_cmp(&p[a + 1])
                .expect("checked probabilities")
                .then(a.cmp(&b))
        });
        answer.clear();
        answer.extend(order[..k].iter().map(|&j| (j, q[j + 1])));
        writer.serialize(&answer)?;
    }
    Ok(writer.into_inner().map_err(|e| e.into_error())?)
}

/// Reconstruct a three-fit mean strictly from the exported decimals, without
/// using the SDK reducer. In a tie keep the first maximum.
pub(super) fn mean_predictions(classes: usize, members: &[impl AsRef<[f64]>; 3]) -> Vec<f64> {
    let [a, b, c] = members.each_ref().map(|row| row.as_ref());
    let mut mean = Vec::with_capacity(a.len());
    for i in (0..a.len()).step_by(classes + 1) {
        let average = |j: usize| (a[j] + b[j] + c[j]) / 3.;
        if classes == 0 {
            mean.push(average(i));
        } else {
            mean.push(0.);
            let mut best = 0;
            for j in 0..classes {
                let p = average(i + 1 + j);
                mean.push(p);
                if p > mean[i + 1 + best] {
                    best = j;
                }
            }
            mean[i] = best as f64;
        }
    }
    mean
}

pub(super) fn check_mean(
    classes: usize,
    members: &[impl AsRef<[f64]>; 3],
    actual: &[f64],
) -> Result<()> {
    ensure!(
        actual.len().is_multiple_of(classes + 1)
            && members.iter().all(|m| m.as_ref().len() == actual.len()),
        "different prediction lengths"
    );
    let expected = mean_predictions(classes, members);
    ensure!(
        expected
            .iter()
            .map(|v| v.to_bits())
            .eq(actual.iter().map(|v| v.to_bits())),
        "prediction differs from ordered member mean"
    );
    Ok(())
}

pub(super) fn write<'a>(
    file: &Path,
    outputs: impl Iterator<Item = (PathBuf, &'a str)>,
) -> Result<String> {
    let mut out = GzEncoder::new(
        BufWriter::new(fs::File::create_new(file)?),
        Compression::fast(),
    );
    let mut seen = BTreeSet::new();
    for (path, id) in outputs {
        if seen.insert(id) {
            let bytes = fs::read(path)?;
            ensure!(sha256(&bytes[..])? == id);
            out.write_all(&bytes)?;
        }
    }
    out.finish()?.flush()?;
    digest(file)
}

pub(super) struct Reader(GzDecoder<BufReader<fs::File>>);

impl Reader {
    pub(super) fn open(path: &Path, hash: &str) -> Result<Self> {
        ensure!(digest(path)? == hash, "changed prediction archive");
        Ok(Self(GzDecoder::new(BufReader::new(fs::File::open(path)?))))
    }

    pub(super) fn next(
        &mut self,
        id: &str,
        len: usize,
        rows: usize,
        classes: usize,
    ) -> Result<Vec<f64>> {
        predictions(&self.bytes(id, len, rows, classes)?, rows, classes)
    }

    /// Retain original decimal spellings for byte-level export checks.
    pub(super) fn bytes(
        &mut self,
        id: &str,
        len: usize,
        rows: usize,
        classes: usize,
    ) -> Result<Vec<u8>> {
        // Header, then the prediction and up to 256 shortest f64 decimals per row.
        ensure!(valid_hash(id) && classes <= 256 && len <= (rows + 1) * (classes + 1) * 32);
        let mut bytes = vec![0; len];
        self.0.read_exact(&mut bytes)?;
        ensure!(sha256(&bytes[..])? == id, "prediction trace mismatch");
        Ok(bytes)
    }

    pub(super) fn finish(mut self) -> Result<()> {
        ensure!(
            self.0.read(&mut [0])? == 0 && self.0.into_inner().fill_buf()?.is_empty(),
            "extra prediction data"
        );
        Ok(())
    }
}
