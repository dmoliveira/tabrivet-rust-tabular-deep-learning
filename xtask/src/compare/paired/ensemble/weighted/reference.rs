//! Independent calculation by group, using two passes for target variance
//! and integer confusion counts before scaling the true-class rows.
use super::{Dataset, Source, WEIGHT};
use crate::compare::paired::Targets;
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};

pub(super) struct Population<'a> {
    y: &'a Targets,
    groups: Vec<Vec<usize>>,
}

impl<'a> Population<'a> {
    pub fn new(d: Dataset, y: &'a Targets) -> Result<Self> {
        let groups = if let Some(sweeps) = &y.sweeps {
            sweeps.groups.clone()
        } else {
            let mut groups = vec![vec![]; d.classes()];
            for (i, &label) in y.values.iter().enumerate() {
                groups
                    .get_mut(label as usize)
                    .context("unknown class")?
                    .push(i);
            }
            groups
        };
        ensure!(!groups.is_empty() && groups.iter().all(|g| !g.is_empty()));
        Ok(Self { y, groups })
    }

    pub fn annotate(&self, file: &[u8]) -> Result<Vec<u8>> {
        let mut weights = vec![0.; self.y.values.len()];
        for group in &self.groups {
            for &i in group {
                weights[i] = 1. / group.len() as f64;
            }
        }
        ensure!(weights.iter().all(|&w| w > 0.));
        let mut csv = csv::Reader::from_reader(file);
        let mut out = csv::Writer::from_writer(Vec::new());
        out.write_record(csv.headers()?.iter().chain([WEIGHT]))?;
        let mut records = csv.records();
        for w in weights {
            let mut row = records.next().context("missing labeled row")??;
            row.push_field(&w.to_string());
            out.write_record(&row)?;
        }
        ensure!(records.next().is_none(), "extra labeled rows");
        Ok(out.into_inner()?)
    }

    fn average(&self, equal: bool, value: impl Fn(usize) -> f64) -> f64 {
        if equal {
            self.groups
                .iter()
                .map(|g| g.iter().copied().map(&value).sum::<f64>() / g.len() as f64)
                .sum::<f64>()
                / self.groups.len() as f64
        } else {
            (0..self.y.values.len()).map(value).sum::<f64>() / self.y.values.len() as f64
        }
    }

    fn regression(&self, values: &[f64], equal: bool, direct: bool) -> Result<Value> {
        let sweeps = self.y.sweeps.as_ref().context("expected Airfoil")?;
        let target = |i: usize| {
            if direct {
                f64::from(self.y.values[i])
            } else {
                sweeps.rows[i][5]
            }
        };
        let mu = self.average(equal, target);
        let variance = self.average(equal, |i| (target(i) - mu).powi(2));
        let mse = self.average(equal, |i| (target(i) - values[i]).powi(2));
        let mae = self.average(equal, |i| (target(i) - values[i]).abs());
        let rmse = mse.sqrt();
        if !direct {
            let historical = sweeps.score(values)?;
            let field = if equal { "sweep_rmse" } else { "rmse" };
            ensure!((rmse - historical[field].as_f64().context("sweep score")?).abs() <= 1e-10);
        }
        ensure!(variance > 0. && mse.is_finite());
        Ok(json!({"kind":"regression","rmse":rmse,"mae":mae,"r2":1. - mse/variance}))
    }

    fn classification(&self, values: &[f64], equal: bool, direct: bool) -> Result<Value> {
        let n = self.groups.len();
        let mut counts = vec![vec![0usize; n]; n];
        let mut loss = Vec::with_capacity(self.y.values.len());
        for (&label, row) in self.y.values.iter().zip(values.chunks_exact(n + 1)) {
            let y = label as usize;
            let p = &row[1..];
            let mut best = 0;
            for c in 1..n {
                if p[c] > p[best] {
                    best = c;
                }
            }
            ensure!(
                row[0] == best as f64
                    && p.iter().all(|v| (0.0..=1.).contains(v))
                    && (p.iter().sum::<f64>() - 1.).abs() <= 1e-6
            );
            // The model computes stable logit loss. Verify no true probability
            // in these exports is small enough for the CSV floor to apply.
            ensure!(!direct || p[y] > 1e-15);
            loss.push(-p[y].max(1e-15).ln());
            counts[y][best] += 1;
        }
        let weight = |i: usize| {
            if equal {
                1. / self.groups[i].len() as f64
            } else {
                1.
            }
        };
        let mut accuracy = 0.;
        let mut f1 = 0.;
        for (i, group) in self.groups.iter().enumerate() {
            let true_mass = group.len() as f64 * weight(i);
            let predicted = (0..n).map(|j| counts[j][i] as f64 * weight(j)).sum::<f64>();
            let hits = counts[i][i] as f64 * weight(i);
            accuracy += hits;
            f1 += 2. * hits / (true_mass + predicted);
        }
        accuracy /= if equal { n } else { self.y.values.len() } as f64;
        if equal {
            let recall = self
                .groups
                .iter()
                .enumerate()
                .map(|(i, g)| counts[i][i] as f64 / g.len() as f64)
                .sum::<f64>()
                / n as f64;
            ensure!((accuracy - recall).abs() <= 1e-10);
        }
        Ok(
            json!({"kind":"classification","log_loss":self.average(equal, |i| loss[i]),
            "accuracy":accuracy,"macro_f1":f1/n as f64}),
        )
    }

    pub fn expected(
        &self,
        values: &[f64],
        source: Source,
        equal: bool,
        copies: usize,
    ) -> Result<Value> {
        let direct = source == Source::Model;
        let n = self.y.values.len();
        let mut result = if self.y.sweeps.is_some() {
            ensure!(values.len() == n);
            self.regression(values, equal, direct)?
        } else {
            ensure!(values.len() == n * (self.groups.len() + 1));
            self.classification(values, equal, direct)?
        };
        result["rows"] = json!(copies * n);
        if !direct || equal {
            let w = |g: &Vec<usize>| if equal { 1. / g.len() as f64 } else { 1. };
            let mass = if equal { self.groups.len() } else { n } as f64;
            let sum2 = self
                .groups
                .iter()
                .map(|g| g.len() as f64 * w(g).powi(2))
                .sum::<f64>();
            result["weight_column"] = json!(equal.then_some(WEIGHT));
            result["positive_rows"] = json!(copies * n);
            result["zero_rows"] = json!(0);
            result["weight_sum"] = json!(mass * copies as f64);
            result["effective_rows"] = json!(mass.powi(2) / sum2 * copies as f64);
            result["min_positive"] = json!(self.groups.iter().map(w).reduce(f64::min));
            result["max_weight"] = json!(self.groups.iter().map(w).reduce(f64::max));
        }
        Ok(result)
    }
}
