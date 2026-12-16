//! Restore each prediction to the source row before computing any pooled
//! metric. The five held-out files have different sizes and class counts.
use super::{
    super::{SEEDS, Trace, fixtures},
    K,
};
use anyhow::{Context, Result, ensure};
use csv::StringRecord;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

const WIDTH: usize = 7; // predicted class followed by six probabilities

#[derive(Default)]
pub(super) struct Predictions(BTreeMap<(String, u64), Buffer>);

#[derive(Default)]
struct Buffer {
    values: Vec<f64>,
    seconds: Vec<f64>,
    peaks: Vec<Option<u64>>,
}

#[derive(Deserialize, Serialize)]
pub struct Score {
    pub log_loss: f64,
    pub accuracy: f64,
    pub macro_f1: f64,
}

impl Score {
    pub fn mean(scores: [&Self; 3]) -> Self {
        Self {
            log_loss: scores.iter().map(|s| s.log_loss).sum::<f64>() / 3.,
            accuracy: scores.iter().map(|s| s.accuracy).sum::<f64>() / 3.,
            macro_f1: scores.iter().map(|s| s.macro_f1).sum::<f64>() / 3.,
        }
    }
}

pub struct Outcome {
    pub policy: &'static str,
    pub method: String,
    pub seed: u64,
    pub score: Score,
    pub people: BTreeMap<u8, Person>,
    pub seconds: Vec<f64>,
    pub peaks: Vec<Option<u64>>,
}

pub struct Person {
    pub rows: usize,
    pub score: Score,
    /// Keep integer counts until the population and fold are chosen.
    pub confusion: [[usize; 6]; 6],
}

impl Outcome {
    pub fn loss_per_person(&self) -> f64 {
        self.people.values().map(|p| p.score.log_loss).sum::<f64>() / self.people.len() as f64
    }
}

impl Predictions {
    pub fn add(
        &mut self,
        assignment: &[usize],
        fold: usize,
        data: &Value,
        record: Trace,
    ) -> Result<()> {
        let Trace {
            method,
            seed,
            predictions,
            ..
        } = record;
        let fit = &data["fits"][SEEDS
            .iter()
            .position(|&s| s == seed)
            .context("unpaired seed")?][&method];
        let timer = if method == "TabRivet" {
            "train_wall_seconds"
        } else {
            "fit_and_export_wall_seconds"
        };
        let out = self.0.entry((method, seed)).or_default();
        ensure!(out.seconds.len() == fold, "duplicate or missing fit");
        out.seconds
            .push(fit[timer].as_f64().context("missing wall time")?);
        out.peaks.push(fit["fit_peak_rss_bytes"].as_u64());
        out.values.resize(assignment.len() * WIDTH, f64::NAN);
        let (rows, remainder) = predictions["test"].as_chunks::<WIDTH>();
        ensure!(remainder.is_empty(), "partial probability row");
        let mut held = rows.iter();
        for (&id, row) in assignment.iter().zip(out.values.as_chunks_mut::<WIDTH>().0) {
            if id == fold {
                ensure!(row[0].is_nan(), "duplicate outer prediction");
                *row = *held.next().context("short outer fold")?;
            }
        }
        ensure!(held.next().is_none(), "extra outer predictions");
        Ok(())
    }

    pub fn finish(self, policy: &'static str, rows: &[StringRecord]) -> Result<Vec<Outcome>> {
        let mut ids = BTreeMap::<u8, Vec<usize>>::new();
        let mut y = Vec::new();
        for (i, row) in rows.iter().enumerate() {
            ids.entry(row[0].parse()?).or_default().push(i);
            y.push(row[1].parse::<f32>()?);
        }
        let score = |y: &[f32], p: &[f64]| -> Result<Score> {
            Ok(serde_json::from_value(fixtures::score(y, p, 6)?)?)
        };
        let mut results = Vec::new();
        for seed in SEEDS {
            for ((method, _), buf) in self.0.iter().filter(|((_, s), _)| *s == seed) {
                ensure!(buf.seconds.len() == K && buf.values.iter().all(|x| x.is_finite()));
                let mut people = BTreeMap::new();
                for (&person, indices) in &ids {
                    let labels: Vec<_> = indices.iter().map(|&i| y[i]).collect();
                    let p: Vec<_> = indices
                        .iter()
                        .flat_map(|&i| &buf.values[i * WIDTH..(i + 1) * WIDTH])
                        .copied()
                        .collect();
                    // score validates the class, all probabilities and the first
                    // maximum before we use the exported prediction as an index.
                    let score = score(&labels, &p)?;
                    let mut confusion = [[0; 6]; 6];
                    for (&label, prediction) in labels.iter().zip(p.as_chunks::<WIDTH>().0) {
                        confusion[label as usize][prediction[0] as usize] += 1;
                    }
                    people.insert(
                        person,
                        Person {
                            rows: indices.len(),
                            score,
                            confusion,
                        },
                    );
                }
                results.push(Outcome {
                    policy,
                    seed,
                    method: method.clone(),
                    score: score(&y, &buf.values)?,
                    people,
                    seconds: buf.seconds.clone(),
                    peaks: buf.peaks.clone(),
                });
            }
        }
        Ok(results)
    }
}
