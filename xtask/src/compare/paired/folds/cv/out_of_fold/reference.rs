//! Merge the old `predict` exports independently, using the complete
//! assignment vector and the csv crate's serializer, not the SDK writer.
use super::{CSV, PLAN, RESULTS, SEEDS, SOURCES, digest, map, replay};
use crate::compare::paired::folds::{
    Study,
    cv::{K, Table, metrics, sha256},
};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::path::Path;

pub(super) struct Reference {
    pub cv: Value,
    pub exports: Vec<Export>,
    pub traces: Vec<replay::Trace>,
}

pub(super) struct Export {
    pub file: Value,
    pub csv: Vec<u8>,
    pub ranking: Option<map::Quality>,
    expected: Value,
}

impl Reference {
    pub fn load() -> Result<(Self, Study)> {
        ensure!(
            digest(Path::new("benchmarks/out-of-fold-protocol.md"))? == PLAN,
            "changed export protocol"
        );
        let mut exports = Vec::new();
        let mut traces = Vec::new();
        let (cv, study) = replay::verified_with(Path::new(RESULTS), |table, run, trace| {
            exports.push(Export::new(
                &run.dataset,
                table,
                &run.report,
                &trace.predictions,
            )?);
            traces.push(trace);
            Ok(())
        })?;
        ensure!(exports.len() == SOURCES.len() * SEEDS.len());
        Ok((
            Self {
                cv,
                exports,
                traces,
            },
            study,
        ))
    }
}

pub(in super::super) fn reconstruct(
    name: &str,
    table: &Table,
    values: &[Vec<f64>],
) -> Result<(Value, Vec<f64>, Vec<u8>)> {
    ensure!(values.len() == K);
    let rows = table.rows.len();
    let motion = name == "motion";
    let width = if motion { 7 } else { 1 };
    let mut csv = csv::WriterBuilder::new()
        .has_headers(false)
        .from_writer(vec![]);
    if motion {
        csv.write_record([
            "source_row",
            "fold",
            "prediction",
            "probability_0",
            "probability_1",
            "probability_2",
            "probability_3",
            "probability_4",
            "probability_5",
        ])?;
    } else {
        csv.write_record(["source_row", "fold", "score"])?;
    }
    let mut offsets = [0; K];
    let mut scores = vec![];
    for (i, &fold) in table.grouped.iter().enumerate() {
        let start = offsets[fold];
        let row = values[fold]
            .get(start..start + width)
            .context("short fold export")?;
        offsets[fold] += width;
        if motion {
            csv.serialize((i + 1, fold, row[0] as usize, &row[1..]))?;
        } else {
            csv.serialize((i + 1, fold, row[0]))?;
            scores.push(row[0]);
        }
    }
    ensure!(
        offsets.iter().zip(values).all(|(&i, v)| i == v.len()),
        "extra fold predictions"
    );
    let bytes = csv.into_inner()?;
    let hash = sha256(&bytes[..])?;
    let file = json!({"path":CSV, "rows":rows, "bytes":bytes.len(), "sha256":hash});
    Ok((file, scores, bytes))
}

impl Export {
    fn new(name: &str, table: &Table, report: &Value, values: &[Vec<f64>]) -> Result<Self> {
        let (file, scores, csv) = reconstruct(name, table, values)?;
        let rows = table.rows.len();
        let mut expected = report["pooled"].clone();
        expected["input_sha256"] = report["source"]["sha256"].clone();
        expected["scores_sha256"] = file["sha256"].clone();
        let ranking = if name == "motion" {
            let n = rows as f64;
            expected.as_object_mut().unwrap().extend(
                json!({"positive_rows":rows,"zero_rows":0,"min_positive":1.,"max_weight":1.,
                    "weight_sum":n,"effective_rows":n,"weight_column":null})
                .as_object()
                .unwrap()
                .clone(),
            );
            None
        } else {
            let col = table
                .header
                .iter()
                .position(|k| k == metrics::target(name))
                .context("missing grade")?;
            let grades = table
                .rows
                .chunk_by(|a, b| a[0] == b[0])
                .map(|group| group.iter().map(|r| r[col].parse()).collect())
                .collect::<Result<Vec<Vec<u8>>, _>>()?;
            let quality = map::full_sort(&grades, &scores)?;
            expected["positive_rows"] = quality.positive_rows.into();
            Some(quality)
        };
        Ok(Self {
            file,
            csv,
            ranking,
            expected,
        })
    }

    pub fn check(&self, actual: &Value) -> Result<()> {
        let mut summary = actual.clone();
        if let Some(q) = &self.ranking {
            q.check(&serde_json::from_value(actual.clone())?)?;
            summary.as_object_mut().unwrap().remove("at_k");
        }
        metrics::check(&self.expected, &summary)
    }
}
