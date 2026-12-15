//! Compare two frozen seed-42 models on the same validation candidates.
//! Check scored list identities against the CSV path outside timed rounds.
use super::{Fit, model};
use crate::{
    compare::{
        invoke,
        trials::{self, SIDES, Trial},
        valid_hash,
    },
    replay::timed,
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{path::Path, process::Command};

#[derive(Serialize, Deserialize)]
struct Sample {
    #[serde(flatten)]
    trial: Trial,
    rank_seconds: f64,
}

#[derive(Serialize, Deserialize)]
pub(in crate::compare) struct Serving {
    pub pool: Option<usize>,
    pub rows: u64,
    pub reports: [Value; 2],
    samples: Vec<Sample>,
}

pub(super) fn command(bin: &Path, model: &Path, pool: Option<usize>, method: &str) -> Command {
    let mut cmd = Command::new(bin);
    cmd.arg(model).args(["--method", method]);
    if let Some(n) = pool {
        cmd.arg("--pool").arg(n.to_string());
    }
    cmd
}

impl Serving {
    pub fn measure(bin: &Path, root: &Path, pool: Option<usize>, fits: &[Fit]) -> Result<Self> {
        let cmd = |i: usize, method: &str| command(bin, &model(root, &fits[i]), pool, method);
        let reference = |i| -> Result<Value> {
            let result = invoke(&mut cmd(i, "csv"))?;
            Ok(serde_json::json!({
                "ranking_sha256": result["ranking_sha256"],
                "model_content_sha256": result["model_content_sha256"],
                "validation": result["validation"]
            }))
        };
        let reports = [reference(0)?, reference(3)?];
        let mut samples = vec![];
        let mut rows = None;
        for (round, side) in trials::schedule(&SIDES) {
            let i = usize::from(side == SIDES[1]);
            let job = timed(&cmd(i * 3, "sparse"), None, 0)?;
            let result = &job["result"];
            let n = result["network_rows"]
                .as_u64()
                .context("missing network rows")?;
            ensure!(
                rows.get_or_insert(n) == &n
                    && result["method"] == "sparse"
                    && result["pool"] == serde_json::to_value(pool)?
                    && result["batch_size"] == 128
                    && result["products"] == 128
                    && result["validation_days"] == serde_json::json!([243, 304])
                    && ["ranking_sha256", "model_content_sha256", "validation"]
                        .iter()
                        .all(|&key| result[key] == reports[i][key]),
                "different candidates, ordering or scores from CSV · round {round} {side}"
            );
            samples.push(Sample {
                trial: Trial::new(round, side, &job)?,
                rank_seconds: result["rank_seconds"]
                    .as_f64()
                    .context("missing rank time")?,
            });
        }
        Ok(Self {
            pool,
            rows: rows.context("missing trials")?,
            reports,
            samples,
        })
    }

    pub fn check(&self, fits: &[Fit]) -> Result<trials::Comparison> {
        ensure!(self.rows > 0 && self.rows <= 2920 * self.pool.unwrap_or(128) as u64);
        for (i, report) in self.reports.iter().enumerate() {
            let fit = &fits[3 * i];
            let metrics = &report["validation"];
            ensure!(
                report["model_content_sha256"] == fit.identity.model_content_sha256
                    && report["ranking_sha256"].as_str().is_some_and(valid_hash)
                    && metrics["groups"] == 2920
                    && metrics["skipped_zero_gain"] == 1759
                    && metrics["positive_rows"] == 9215
            );
            if self.pool.is_none() {
                ensure!(
                    self.rows == 373760
                        && metrics["ndcg_at_10"] == fit.validation["ndcg_at_10"]
                        && metrics["mrr_at_10"] == fit.validation["mrr_at_10"]
                );
            }
        }
        trials::compare(self.samples.iter().map(|s| (&s.trial, s.rank_seconds)))
    }
}
