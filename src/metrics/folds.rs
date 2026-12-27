//! Accumulate held-out batches with the current model's fitted scales.
//! The pooled reducer spans models but retains no model or row data.
use super::{Accumulator, Metrics, WeightedReport, WeightedScores};
use crate::{Predictor, Schema, data};
use anyhow::{Context, Result, ensure};
use std::path::Path;

/// Borrow the existing split index. No per-row weights survive a batch.
#[derive(Clone, Copy)]
pub(crate) enum Weights<'a> {
    Column(&'a str),
    EqualGroups(&'a data::CsvFolds),
}

impl<'a> Weights<'a> {
    pub fn column(self) -> &'a str {
        match self {
            Self::Column(name) => name,
            Self::EqualGroups(plan) => plan.summary().group,
        }
    }

    fn parse(self, row: u64, value: &str) -> Result<f64> {
        match self {
            Self::Column(name) => data::parse_weight(value.trim(), row, name),
            Self::EqualGroups(plan) => {
                let count = plan
                    .plan()
                    .group_rows(value)
                    .with_context(|| format!("data row {row}: group missing from fold plan"))?;
                Ok(1. / count as f64)
            }
        }
    }
}

pub(crate) struct Scores {
    plain: Accumulator,
    weighted: Option<WeightedScores>,
}

impl Scores {
    pub fn new(schema: &Schema, weighted: bool) -> Result<Self> {
        Ok(Self {
            plain: Accumulator::for_schema(schema)?,
            weighted: weighted
                .then(|| WeightedScores::for_schema(schema))
                .transpose()?,
        })
    }

    /// One forward pass for fold and pooled scores, including optional
    /// weights. Each ranking file starts with a fresh query boundary.
    pub fn holdout(
        &mut self,
        model: &Predictor,
        path: &Path,
        size: usize,
        weights: Option<Weights<'_>>,
        check: impl Fn() -> Result<()>,
        mut export: impl FnMut(&[f32], &[data::Offset]) -> Result<()>,
    ) -> Result<(data::Dataset, Metrics, Option<WeightedReport>)> {
        let profile = model.profile();
        let mut fold = Self::new(&profile.schema, weights.is_some())?;
        let mut consume = |batch: &data::Batch, weights: &[f64]| {
            check()?;
            let logits = model.batch_logits(batch)?;
            for scores in [&mut fold, &mut *self] {
                scores.plain.add_rows(
                    profile,
                    &batch.y,
                    &batch.new_group,
                    &batch.offsets,
                    &logits,
                )?;
                if let Some(w) = &mut scores.weighted {
                    w.add_batch(profile, batch, weights, &logits)?;
                }
            }
            export(&logits, &batch.offsets)
        };
        let data = if let Some(source) = weights {
            let role = match source {
                Weights::Column(_) => "weight",
                Weights::EqualGroups(_) => "group",
            };
            data::column_batches(
                path,
                profile,
                size,
                (role, source.column()),
                true,
                |row, value| source.parse(row, value),
                consume,
            )?
            .context("missing outer fingerprint")?
        } else {
            data::scan_batches(path, profile, size, |batch| consume(batch, &[]))?
        };
        let (metrics, weighted) = fold.finish()?;
        Ok((data, metrics, weighted))
    }

    pub fn finish(self) -> Result<(Metrics, Option<WeightedReport>)> {
        let metrics = self.plain.finish()?;
        ensure!(metrics.valid_values(), "invalid held-out metrics");
        Ok((
            metrics,
            self.weighted.map(WeightedScores::finish).transpose()?,
        ))
    }
}

/// Average each finalized metric. Physical counts remain totals, and
/// undefined R² in any fold makes the mean undefined too.
pub(crate) fn equal_fold<'a>(
    pooled: &Metrics,
    scores: impl ExactSizeIterator<Item = &'a Metrics> + Clone,
) -> Metrics {
    use Metrics::*;
    let n = scores.len() as f64;
    // All folds come from the same validated schema. Keep the mapping
    // from each field to its own mean explicit, including shared names.
    macro_rules! mean {
        ($kind:ident, $field:ident) => {
            scores
                .clone()
                .map(|m| {
                    let $kind { $field, .. } = m else {
                        unreachable!("mixed fold objectives")
                    };
                    *$field
                })
                .sum::<f64>()
                / n
        };
    }
    match *pooled {
        Regression { rows, .. } => Regression {
            rows,
            rmse: mean!(Regression, rmse),
            mae: mean!(Regression, mae),
            r2: scores
                .map(|m| {
                    let Regression { r2, .. } = m else {
                        unreachable!("mixed fold objectives")
                    };
                    *r2
                })
                .sum::<Option<f64>>()
                .map(|v| v / n),
        },
        Poisson { rows, .. } => Poisson {
            rows,
            mean_deviance: mean!(Poisson, mean_deviance),
            rmse: mean!(Poisson, rmse),
            mae: mean!(Poisson, mae),
        },
        Quantile { rows, quantile, .. } => Quantile {
            rows,
            quantile,
            pinball: mean!(Quantile, pinball),
            coverage: mean!(Quantile, coverage),
        },
        Ranking {
            rows,
            groups,
            skipped_zero_gain,
            ..
        } => Ranking {
            rows,
            groups,
            skipped_zero_gain,
            ndcg_at_10: mean!(Ranking, ndcg_at_10),
            mrr_at_10: mean!(Ranking, mrr_at_10),
        },
        Classification { rows, .. } => Classification {
            rows,
            log_loss: mean!(Classification, log_loss),
            accuracy: mean!(Classification, accuracy),
            macro_f1: mean!(Classification, macro_f1),
        },
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires the pinned Lean toolchain"]
fn lean_row_group_and_fold_rmse_use_different_denominators() -> Result<()> {
    let output = std::process::Command::new("lean")
        .current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("proofs"))
        .args(["-j1", "--run", "FoldScores.lean"])
        .output()?;
    ensure!(output.status.success(), "{output:?}");
    let cases = std::str::from_utf8(&output.stdout)?;
    assert_eq!(cases.lines().count(), 8 * 8 * 9 * 9);
    for line in cases.lines() {
        let values = line
            .split_whitespace()
            .map(str::parse::<u64>)
            .collect::<Result<Vec<_>, _>>()?;
        let [
            m,
            n,
            x,
            y,
            row_num,
            row_den,
            group_num,
            group_den,
            total,
            gap,
        ] = values[..]
        else {
            anyhow::bail!("malformed fold fixture {line}");
        };
        let plan = data::GroupFolds::from_counts([("01", m), ("1", n)], 2, 42)?;
        let mut rows = WeightedScores::regression();
        let mut groups = WeightedScores::regression();
        let mut folds = Vec::new();
        for (id, size, target, error) in [("01", m, 0., x), ("1", n, 1., y)] {
            let weight = 1. / plan.group_rows(id).unwrap() as f64;
            let mut fold = WeightedScores::regression();
            for _ in 0..size {
                let prediction = target + error as f64;
                rows.push(target, prediction, 1.)?;
                groups.push(target, prediction, weight)?;
                fold.push(target, prediction, weight)?;
            }
            folds.push(fold.finish()?.metrics);
        }
        let pooled = rows.finish()?.metrics;
        let by_group = groups.finish()?.metrics;
        let mean = equal_fold(&by_group, folds.iter());
        assert_eq!(mean.rows(), m + n);
        assert!(matches!(mean, Metrics::Regression { r2: None, .. }));
        assert!(matches!(by_group, Metrics::Regression { r2: Some(_), .. }));
        let close = |a: f64, b: f64| assert!((a - b).abs() < 1e-12, "{line}: {a} vs {b}");
        close(pooled.score().powi(2), row_num as f64 / row_den as f64);
        close(
            by_group.score().powi(2),
            group_num as f64 / group_den as f64,
        );
        close(2. * mean.score(), total as f64);
        close(
            4. * (by_group.score().powi(2) - mean.score().powi(2)),
            gap as f64,
        );
    }
    Ok(())
}
