//! No headlines, timestamps or source story IDs in the published trace.
//! Split order: train, validation, optional test. Each starts with labels
//! (u8), then first-seen group numbers (little-endian u16). For held-out
//! splits append each distinct CSV as four little-endian f32s per row, in
//! fit order. A repeated CSV digest reuses that split's first such block.
use super::{Fit, Input, TOPICS, stats};
use crate::{compare::digest, install::sha256};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    io::{Read, Write},
    path::Path,
};

type Rows = Vec<[f32; 4]>;

pub(super) struct Split {
    labels: Vec<u8>,
    stories: Vec<u16>,
    forecasts: Vec<Rows>,
}

fn csv(path: &Path, rows: usize) -> Result<Rows> {
    let mut reader = csv::Reader::from_path(path)?;
    ensure!(
        reader.headers()?.iter().eq(TOPICS),
        "wrong probability order"
    );
    let mut values = Vec::with_capacity(rows);
    for record in reader.deserialize() {
        ensure!(values.len() < rows, "extra forecast");
        values.push(record?);
    }
    ensure!(values.len() == rows, "truncated forecasts");
    Ok(values)
}

impl Split {
    pub(super) fn record(
        root: &Path,
        split: &str,
        input: &Input,
        fits: &[Fit],
        out: &mut impl Write,
    ) -> Result<Self> {
        let data = root.join("news");
        let labels = fs::read(data.join(format!("{split}.labels")))?;
        let ids = fs::read(data.join(format!("{split}.groups")))?;
        out.write_all(&labels)?;
        out.write_all(&ids)?;
        let mut forecasts = Vec::new();
        let mut seen = BTreeMap::new();
        for fit in fits {
            let path = fit.folder(root).join(format!("{split}.csv"));
            let hash = &fit.exports[split].csv_sha256;
            ensure!(digest(&path)? == *hash);
            let scores = csv(&path, labels.len())?;
            if let Some(&i) = seen.get(hash) {
                ensure!(scores == forecasts[i], "unequal repeated forecasts");
            } else {
                seen.insert(hash, forecasts.len());
                for value in scores.as_flattened() {
                    out.write_all(&value.to_le_bytes())?;
                }
            }
            forecasts.push(scores);
        }
        Self::checked(input, labels, ids, forecasts)
    }

    pub(super) fn replay(
        split: &str,
        input: &Input,
        fits: &[Fit],
        rows: usize,
        stream: &mut impl Read,
    ) -> Result<Self> {
        let mut labels = vec![0; rows];
        let mut ids = vec![0; rows * 2];
        stream.read_exact(&mut labels)?;
        stream.read_exact(&mut ids)?;
        let mut forecasts: Vec<Rows> = Vec::new();
        let mut seen = BTreeMap::<_, usize>::new();
        for fit in fits {
            let hash = &fit.exports.get(split).context("missing export")?.csv_sha256;
            if let Some(&i) = seen.get(hash) {
                forecasts.push(forecasts[i].clone());
                continue;
            }
            let mut scores = vec![[0.; 4]; rows];
            let mut raw = [0; 4];
            for value in scores.as_flattened_mut() {
                stream.read_exact(&mut raw)?;
                *value = f32::from_le_bytes(raw);
            }
            // Bind the binary trace to the actual lossless CSV, header included.
            let mut writer = csv::Writer::from_writer(Vec::new());
            writer.write_record(TOPICS)?;
            for row in &scores {
                writer.serialize(row)?;
            }
            ensure!(
                sha256(writer.into_inner()?.as_slice())? == *hash,
                "forecast digest mismatch"
            );
            seen.insert(hash, forecasts.len());
            forecasts.push(scores);
        }
        Self::checked(input, labels, ids, forecasts)
    }

    fn checked(input: &Input, labels: Vec<u8>, ids: Vec<u8>, forecasts: Vec<Rows>) -> Result<Self> {
        ensure!(
            sha256(labels.as_slice())? == input.hashes["labels"]
                && sha256(ids.as_slice())? == input.hashes["groups"]
                && ids.len() == 2 * labels.len()
        );
        let stories: Vec<_> = ids
            .as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(u16::from_le_bytes)
            .collect();
        let mut counts = [0usize; 4];
        let mut sizes = vec![];
        for (&y, &g) in labels.iter().zip(&stories) {
            ensure!(
                y < 4 && usize::from(g) <= sizes.len(),
                "invalid label or story"
            );
            if usize::from(g) == sizes.len() {
                sizes.push(0usize);
            }
            counts[usize::from(y)] += 1;
            sizes[usize::from(g)] += 1;
        }
        sizes.sort_unstable();
        ensure!(
            counts == input.topics && sizes == input.story_sizes,
            "changed topic or story counts"
        );
        Ok(Self {
            labels,
            stories,
            forecasts,
        })
    }

    pub(super) fn summarize(&self, train: &Input, fits: &[Fit]) -> Result<Value> {
        let (labels, stories) = (&self.labels, &self.stories);
        let prior = stats::baseline(labels, stories, train.topics)?;
        let mut summary = json!({"prior":prior, "models":{}, "paired":{}});
        let mut best = f64::INFINITY;
        for (i, group) in self.forecasts.as_chunks::<3>().0.iter().enumerate() {
            let method = &fits[i * 3].method;
            let scores = group
                .iter()
                .map(|p| stats::score(labels, stories, p))
                .collect::<Result<Vec<_>>>()?;
            let mut mean = json!({});
            for key in ["log_loss", "story_log_loss", "accuracy", "macro_f1"] {
                let sum: f64 = scores.iter().map(|s| s[key].as_f64().unwrap()).sum();
                mean[key] = json!(sum / 3.);
            }
            let loss = mean["log_loss"].as_f64().unwrap();
            if loss < best {
                summary["lowest_loss"] = json!(method);
                best = loss;
            }
            summary["models"][method] = json!({"seeds":scores,"mean":mean});
            for j in 0..i {
                let previous = &fits[j * 3].method;
                let key = format!("{method}-{previous}");
                summary["paired"][key] =
                    stats::paired(labels, stories, &self.forecasts[3 * j..3 * j + 3], group)?;
            }
        }
        Ok(summary)
    }
}
