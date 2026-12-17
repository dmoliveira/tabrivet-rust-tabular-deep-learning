//! Pool out-of-time residuals within each model seed. Never pool the
//! predictions of different fits or take the mean of weekly RMSEs.
use super::{
    super::{SEEDS, Trace},
    design::{FIRST, History, K, POLICIES, Table, WEEK},
};
use crate::compare::report::median;
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use serde_json::Value;
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, Serialize)]
pub(in crate::compare) struct Error {
    pub rmse: f64,
    pub mae: f64,
}

impl Error {
    fn of(actual: &[f32], forecast: &[f64]) -> Self {
        let mut squares = 0.;
        let mut absolute = 0.;
        for (a, b) in actual.iter().zip(forecast) {
            let e = b - f64::from(*a);
            squares += e * e;
            absolute += e.abs();
        }
        let n = actual.len() as f64;
        Self {
            rmse: (squares / n).sqrt(),
            mae: absolute / n,
        }
    }
}

#[derive(Clone, Copy, Serialize)]
pub(in crate::compare) struct Scores {
    pub pooled: Error,
    pub weeks: [Error; K],
}

impl Scores {
    fn evaluate(actual: &[f32], p: &[f64]) -> Result<Self> {
        ensure!(
            actual.len() == K * WEEK && p.len() == actual.len(),
            "incomplete forecast series"
        );
        Ok(Self {
            pooled: Error::of(actual, p),
            weeks: std::array::from_fn(|i| {
                let rows = i * WEEK..(i + 1) * WEEK;
                Error::of(&actual[rows.clone()], &p[rows])
            }),
        })
    }

    fn mean(all: &[Self; 3]) -> Self {
        let mean = |values: [Error; 3]| Error {
            rmse: values.iter().map(|s| s.rmse).sum::<f64>() / 3.,
            mae: values.iter().map(|s| s.mae).sum::<f64>() / 3.,
        };
        Self {
            pooled: mean(all.map(|v| v.pooled)),
            weeks: std::array::from_fn(|i| mean(all.map(|v| v.weeks[i]))),
        }
    }
}

#[derive(Serialize)]
pub(in crate::compare) struct Series {
    pub policy: History,
    pub method: &'static str,
    pub by_seed: [Scores; 3],
    pub mean: Scores,
    pub wall_seconds: f64,
    pub peak_rss_bytes: Option<u64>,
    pub model_bytes: u64,
}

#[derive(Serialize)]
pub(in crate::compare) struct Report {
    pub seeds: [u64; 3],
    pub persistence: Scores,
    pub series: Vec<Series>,
    pub paired_rmse: [f64; 3],
    pub mean_paired_rmse: f64,
    pub prefer_rolling: bool,
}

impl Report {
    pub(super) fn print(&self) {
        println!("5,040 forecasts · mean of three pooled scores · median cost of 15 fits");
        println!(
            "Persistence · RMSE ↓ {:.4} Wh · MAE ↓ {:.4} Wh",
            self.persistence.pooled.rmse, self.persistence.pooled.mae
        );
        for s in &self.series {
            let ram = s.peak_rss_bytes.map_or_else(
                || "unavailable".into(),
                |v| format!("{:.3} MiB", v as f64 / 1048576.),
            );
            println!(
                "{} {:?} · RMSE ↓ {:.4} Wh · MAE ↓ {:.4} Wh · wall ↓ {:.4} s · peak ↓ {ram} · model ↓ {} bytes",
                s.method,
                s.policy,
                s.mean.pooled.rmse,
                s.mean.pooled.mae,
                s.wall_seconds,
                s.model_bytes
            );
        }
        println!(
            "Native Rolling − Expanding RMSE ↓ {:+.4} Wh · by seed: {:.4?} Wh · prefer Rolling: {}",
            self.mean_paired_rmse, self.paired_rmse, self.prefer_rolling
        );
        println!(
            "Native wall includes CSV and checkpoints; tree wall starts with matrices and includes export."
        );
    }
}

#[derive(Default)]
struct Fits {
    tests: [Vec<f64>; 3],
    seconds: Vec<f64>,
    peaks: Vec<Option<u64>>,
    sizes: Vec<u64>,
}

#[derive(Default)]
pub(super) struct Forecasts(BTreeMap<(History, String), Fits>);

impl Forecasts {
    pub fn add(&mut self, policy: History, fold: usize, data: &Value, record: Trace) -> Result<()> {
        let i = SEEDS
            .iter()
            .position(|&seed| record.seed == seed)
            .context("unknown seed")?;
        let fit = &data["fits"][i][&record.method];
        let timer = if record.method == "TabRivet" {
            let best = fit["epoch"].as_u64().context("missing best epoch")?;
            ensure!(
                fit["completed_epochs"] == (best + 8).min(60),
                "changed stopping rule"
            );
            "train_wall_seconds"
        } else {
            "fit_and_export_wall_seconds"
        };
        let series = self.0.entry((policy, record.method)).or_default();
        ensure!(
            series.tests[i].len() == fold * WEEK
                && record.predictions.len() == 2
                && record.predictions["test"].len() == WEEK
                && record.predictions["validation"].len() == WEEK,
            "unexpected forecast length or order"
        );
        series.tests[i].extend_from_slice(&record.predictions["test"]);
        series
            .seconds
            .push(fit[timer].as_f64().context("missing duration")?);
        series.peaks.push(serde_json::from_value(
            fit.get("fit_peak_rss_bytes")
                .context("missing peak")?
                .clone(),
        )?);
        series
            .sizes
            .push(fit["model_bytes"].as_u64().context("missing model size")?);
        Ok(())
    }

    pub fn finish(mut self, table: &Table) -> Result<Report> {
        let actual = &table.actual[FIRST..];
        let persistence = Scores::evaluate(actual, &table.persistence())?;
        ensure!(
            (persistence.pooled.rmse - 114.4234165456016).abs() < 1e-9
                && (persistence.pooled.mae - 53.95436507936508).abs() < 1e-9,
            "changed persistence forecast"
        );
        let mut series = vec![];
        for method in ["TabRivet", "XGBoost"] {
            for policy in POLICIES {
                let mut fits = self
                    .0
                    .remove(&(policy, method.into()))
                    .context("missing series")?;
                ensure!(fits.seconds.len() == 3 * K);
                let [a, b, c] = fits.tests.map(|v| Scores::evaluate(actual, &v));
                let by_seed = [a?, b?, c?];
                let middle = |mut values: Vec<u64>| {
                    values.sort_unstable();
                    values[values.len() / 2]
                };
                series.push(Series {
                    policy,
                    method,
                    by_seed,
                    mean: Scores::mean(&by_seed),
                    wall_seconds: median(&mut fits.seconds),
                    peak_rss_bytes: fits
                        .peaks
                        .into_iter()
                        .collect::<Option<Vec<_>>>()
                        .map(middle),
                    model_bytes: middle(fits.sizes),
                });
            }
        }
        ensure!(self.0.is_empty());
        let (a, b) = (&series[0], &series[1]);
        let paired_rmse =
            std::array::from_fn(|i| b.by_seed[i].pooled.rmse - a.by_seed[i].pooled.rmse);
        let mean_paired_rmse = paired_rmse.iter().sum::<f64>() / SEEDS.len() as f64;
        let prefer_rolling = paired_rmse.iter().all(|&x| x < 0.)
            && mean_paired_rmse <= -0.01 * a.mean.pooled.rmse
            && b.mean.pooled.mae <= a.mean.pooled.mae;
        Ok(Report {
            seeds: SEEDS,
            persistence,
            series,
            paired_rmse,
            mean_paired_rmse,
            prefer_rolling,
        })
    }
}
