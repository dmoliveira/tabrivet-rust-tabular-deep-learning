//! Reference scores without optimization, feature fitting or random draws.
use super::{
    Config, Dataset, Record, Rows, Schema, TargetSummary, Task, categories, describe::TargetStats,
    quartiles::Labels,
};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::path::Path;

/// Labeled training and evaluation tables, with a no-feature reference score.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct BaselineReport {
    pub train: SplitSummary,
    pub comparison: SplitSummary,
    /// Scored on `comparison`. Constant predictions use only `train` labels.
    pub reference: BaselineScore,
}

/// Counts before imputation, normalization and category expansion.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SplitSummary {
    pub data: Dataset,
    pub target: TargetSummary,
    /// Number of missing numeric or categorical cells, not rows.
    pub missing_inputs: u64,
    /// Ranking only. Lengths include queries without any positive item.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub queries: Option<QuerySummary>,
}

/// Candidate counts and the denominator used for ranking metrics.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct QuerySummary {
    pub min_rows: u64,
    pub max_rows: u64,
    pub skipped_zero_gain: u64,
    pub evaluated: u64,
}

/// An unweighted, task-specific reference. Lower error is better; higher
/// accuracy and NDCG are better. No class weights, clipping or smoothing.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum BaselineScore {
    Mean {
        prediction: f64,
        rmse: f64,
        mae: f64,
    },
    PoissonMean {
        prediction: f64,
        /// Unavailable if a zero training mean meets a positive observation.
        mean_deviance: Option<f64>,
    },
    NearestRank {
        quantile: f64,
        prediction: f64,
        pinball: f64,
        /// Temporary storage used for exact selection; zero for an in-memory fit.
        spill_bytes: u64,
    },
    ClassPrior {
        probabilities: Vec<f64>,
        /// Most frequent training class, ties broken by smaller class ID.
        class: usize,
        accuracy: f64,
        /// Unavailable if a comparison label has no training support.
        log_loss: Option<f64>,
    },
    /// Exact expectation over uniform permutations of each query's candidates.
    /// Average over queries with positive gain, weighting each query equally.
    RandomOrder { ndcg_at_10: f64 },
}

#[derive(Default)]
struct Queries {
    grades: [u64; 32],
    min: u64,
    max: u64,
    skipped: u64,
    evaluated: u64,
    expected: f64,
}

impl Queries {
    fn close(&mut self) {
        let grades = std::mem::take(&mut self.grades);
        let rows = grades.iter().sum::<u64>();
        if rows == 0 {
            return;
        }
        if self.min == 0 || rows < self.min {
            self.min = rows;
        }
        self.max = self.max.max(rows);
        if grades[0] == rows {
            self.skipped += 1;
            return;
        }
        // Every candidate has probability 1/n of occupying each rank.
        // The ideal denominator stays fixed across all n! orderings.
        let gain = |grade| f64::from((1u32 << grade) - 1u32);
        let mean = grades
            .iter()
            .enumerate()
            .map(|(g, &n)| gain(g) * n as f64)
            .sum::<f64>()
            / rows as f64;
        let mut ideal = 0.;
        let mut discounts = 0.;
        let ranked = grades
            .iter()
            .enumerate()
            .rev()
            .flat_map(|(g, &n)| std::iter::repeat_n(g, n.min(10) as usize));
        for (i, g) in ranked.take(10).enumerate() {
            let discount = 1. / ((i + 2) as f64).log2();
            discounts += discount;
            ideal += gain(g) * discount;
        }
        self.expected += (mean * discounts / ideal).min(1.);
        self.evaluated += 1;
    }
}

struct Split {
    target: TargetStats,
    missing: u64,
    groups: Option<Queries>,
}

impl Split {
    fn new(schema: &Schema) -> Self {
        Self {
            target: TargetStats::new(schema),
            missing: 0,
            groups: schema.group.as_ref().map(|_| Queries::default()),
        }
    }

    fn add(&mut self, row: &Record<'_>) {
        self.target.add(row.label);
        self.missing += row.values.iter().filter(|v| v.is_nan()).count() as u64
            + row.categories().filter(|v| categories::missing(v)).count() as u64;
        if let Some(queries) = &mut self.groups {
            if row.new_group {
                queries.close();
            }
            queries.grades[row.label as usize] += 1;
        }
    }

    fn finish(self, schema: &Schema, rows: Rows<'_>) -> Result<(SplitSummary, Option<f64>)> {
        ensure!(rows.count > 0, "empty labeled table");
        let data = rows.dataset()?;
        let mut ndcg = None;
        let queries = self.groups.map(|mut q| {
            q.close();
            ndcg = Some(q.expected / q.evaluated as f64);
            QuerySummary {
                min_rows: q.min,
                max_rows: q.max,
                skipped_zero_gain: q.skipped,
                evaluated: q.evaluated,
            }
        });
        Ok((
            SplitSummary {
                target: self.target.finish(schema, data.rows),
                data,
                missing_inputs: self.missing,
                queries,
            },
            ndcg,
        ))
    }
}

/// Compare validation labels to a constant or a uniformly random ranking.
/// Inputs are checked and counted but never used to make predictions.
///
/// ```
/// use tabrivet::{Config, data::{baseline, BaselineScore}};
/// let config = Config::load("examples/mpg/regression.yaml".as_ref())?;
/// let report = baseline(&config)?;
/// assert_eq!(report.train.data.rows, 280);
/// assert_eq!(report.comparison.missing_inputs, 2);
/// if let BaselineScore::Mean { rmse, .. } = report.reference {
///     assert!((rmse - 11.858).abs() < 0.001);
/// }
/// # Ok::<(), anyhow::Error>(())
/// ```
pub fn baseline(config: &Config) -> Result<BaselineReport> {
    baseline_csv(&config.schema, &config.data.train, &config.data.validation)
}

/// Compare two labeled CSVs. Each file is scanned once. Ranking queries must
/// be sorted and disjoint; both files need at least one positive grade.
/// The exact training quantile uses one-based `ceil(q × rows)` (shortest
/// decimal spelling of `q`). Above 1,048,576 rows it spills four bytes per
/// training target to a temporary file. Other tasks keep only running totals.
/// Use [`super::inspect`] separately to check whether the network can train.
pub fn baseline_csv(schema: &Schema, train: &Path, comparison: &Path) -> Result<BaselineReport> {
    schema.validate()?;
    let mut training = Rows::scan(train, schema).context("training header")?;
    let mut held = Rows::scan(comparison, schema).context("comparison header")?;
    let mut a = Split::new(schema);
    let mut b = Split::new(schema);
    let mut labels: Option<Labels> = schema.quantile.map(|_| Labels::new());
    let mut done = false;
    while let Some(row) = training.next().context("training CSV")? {
        if row.new_group {
            // Ranking needs no fitted constant. Merge sorted keys and count
            // comparison candidates as we go, including the first of each query.
            while !done && held.current_group() < row.group {
                match held.next().context("comparison CSV")? {
                    Some(record) => b.add(&record),
                    None => done = true,
                }
            }
            ensure!(
                held.current_group() != row.group,
                "a query appears in both splits"
            );
        }
        a.add(&row);
        if let Some(values) = &mut labels {
            values.push(row.label)?;
        }
    }
    let (train, _) = a.finish(schema, training).context("training CSV")?;
    let (prediction, spill_bytes) = match (schema.quantile, labels) {
        (Some(q), Some(values)) => values.nearest(train.data.rows, q)?,
        _ => (
            train
                .target
                .numeric
                .and_then(|s| s.mean)
                .unwrap_or_default(),
            0,
        ),
    };
    let mut total = 0.;
    let mut absolute = 0.;
    while let Some(row) = held.next().context("comparison CSV")? {
        b.add(&row);
        let y = f64::from(row.label);
        let error = y - prediction;
        match schema.task {
            Task::Regression => {
                total += error * error;
                absolute += error.abs();
            }
            Task::Poisson => total += crate::metrics::deviance(y, prediction),
            Task::Quantile => {
                let q = schema.quantile.unwrap();
                total += (q * error).max((q - 1.) * error);
            }
            _ => {}
        }
    }
    let (comparison, ndcg) = b.finish(schema, held).context("comparison CSV")?;
    ensure!(
        train.data.sha256 != comparison.data.sha256,
        "training and comparison have identical contents"
    );
    let n = comparison.data.rows as f64;
    let reference = match schema.task {
        Task::Regression => BaselineScore::Mean {
            prediction,
            rmse: (total / n).sqrt(),
            mae: absolute / n,
        },
        Task::Poisson => BaselineScore::PoissonMean {
            prediction,
            mean_deviance: total.is_finite().then_some(total / n),
        },
        Task::Quantile => BaselineScore::NearestRank {
            prediction,
            quantile: schema.quantile.unwrap(),
            pinball: total / n,
            spill_bytes,
        },
        Task::Binary | Task::Multiclass => {
            let counts = &train.target.counts;
            let probabilities: Vec<_> = counts
                .iter()
                .map(|&c| c as f64 / train.data.rows as f64)
                .collect();
            let class = (1..counts.len())
                .fold(0, |best, i| if counts[i] > counts[best] { i } else { best });
            let loss = comparison
                .target
                .counts
                .iter()
                .zip(&probabilities)
                .filter(|(count, _)| **count > 0)
                .map(|(&count, p)| -(count as f64) * p.ln())
                .sum::<f64>();
            BaselineScore::ClassPrior {
                probabilities,
                class,
                accuracy: comparison.target.counts[class] as f64 / n,
                log_loss: loss.is_finite().then_some(loss / n),
            }
        }
        Task::Ranking => BaselineScore::RandomOrder {
            ndcg_at_10: ndcg.context("missing queries")?,
        },
    };
    Ok(BaselineReport {
        train,
        comparison,
        reference,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ranking::report_scores;
    use std::fs;

    #[test]
    fn random_order_agrees_with_exhaustive_rankings_and_checks_overlap() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let train = dir.path().join("train.csv");
        let held = dir.path().join("held.csv");
        let mut schema = Schema::new(Task::Ranking, "grade", vec!["x".into()]);
        schema.group = Some("id".into());
        fs::write(&train, "id,x,grade\nb,1,2\nb,2,1\nd,3,1\nd,4,0\n")?;
        // Include groups before, between and after training keys. The
        // singleton must contribute as much to the mean as the triple.
        fs::write(&held, "id,x,grade\na,1,0\na,2,3\na,3,1\nc,4,0\ne,5,31\n")?;
        let report = baseline_csv(&schema, &train, &held)?;
        let q = report.comparison.queries.unwrap();
        assert_eq!(
            (q.min_rows, q.max_rows, q.evaluated, q.skipped_zero_gain),
            (1, 3, 2, 1)
        );
        let BaselineScore::RandomOrder { ndcg_at_10 } = report.reference else {
            unreachable!()
        };
        let mut expected = 0.;
        for permutation in [
            [0, 1, 3],
            [0, 3, 1],
            [1, 0, 3],
            [1, 3, 0],
            [3, 0, 1],
            [3, 1, 0],
        ] {
            let [a, b, c] = permutation;
            let scores = report_scores(
                [
                    ("a", a, 3.),
                    ("a", b, 2.),
                    ("a", c, 1.),
                    ("c", 0, 0.),
                    ("e", 31, 1.),
                ],
                &[10],
            )?;
            expected += scores.at_k[0].ndcg / 6.;
        }
        assert!((expected - ndcg_at_10).abs() < 1e-14);
        fs::write(&held, "id,x,grade\na,1,3\nc,4,0\nd,5,2\n")?;
        assert!(
            baseline_csv(&schema, &train, &held)
                .unwrap_err()
                .to_string()
                .contains("both splits")
        );
        Ok(())
    }

    #[test]
    fn large_query_keeps_all_candidates_in_expected_gain() -> Result<()> {
        let mut q = Queries::default();
        q.grades[0] = 999_999;
        q.grades[1] = 1;
        q.close();
        let sum: f64 = (2..=11).map(|i| 1. / f64::from(i).log2()).sum();
        assert!((q.expected - sum / 1_000_000.).abs() < 1e-18);
        Ok(())
    }

    #[test]
    fn training_mean_and_empirical_quantile_differ_on_the_same_rows() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let train = dir.path().join("train.csv");
        let held = dir.path().join("held.csv");
        let mut schema = Schema::new(Task::Regression, "y", vec!["x".into()]);
        schema.categorical.push("z".into());
        fs::write(&train, "x,y,z\n1,1,a\n,3,null\n2,5,a\n7,11,b\n")?;
        fs::write(&held, "y,z,x\n1,c,2\n9,NA,3\n")?;
        let r = baseline_csv(&schema, &train, &held)?;
        assert_eq!(r.train.missing_inputs, 2);
        assert_eq!(r.comparison.missing_inputs, 1);
        assert_eq!(
            r.reference,
            BaselineScore::Mean {
                prediction: 5.,
                rmse: 4.,
                mae: 4.
            }
        );
        schema.task = Task::Quantile;
        schema.quantile = Some(0.5);
        let r = baseline_csv(&schema, &train, &held)?;
        assert_eq!(
            r.reference,
            BaselineScore::NearestRank {
                quantile: 0.5,
                prediction: 3.,
                pinball: 2.,
                spill_bytes: 0
            }
        );
        Ok(())
    }

    #[test]
    fn uncovered_classes_and_zero_rates_never_get_finite_surrogate_losses() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let train = dir.path().join("train.csv");
        let held = dir.path().join("held.csv");
        let mut schema = Schema::new(Task::Binary, "y", vec!["x".into()]);
        fs::write(&train, "x,y\n1,0\n2,0\n")?;
        fs::write(&held, "x,y\n3,0\n4,1\n")?;
        let r = baseline_csv(&schema, &train, &held)?;
        assert_eq!(
            r.reference,
            BaselineScore::ClassPrior {
                probabilities: vec![1., 0.],
                class: 0,
                accuracy: 0.5,
                log_loss: None
            }
        );
        schema.task = Task::Poisson;
        let r = baseline_csv(&schema, &train, &held)?;
        assert_eq!(
            r.reference,
            BaselineScore::PoissonMean {
                prediction: 0.,
                mean_deviance: None
            }
        );
        fs::write(&held, "x,y\n3,0\n4,0\n")?;
        let r = baseline_csv(&schema, &train, &held)?;
        assert_eq!(
            r.reference,
            BaselineScore::PoissonMean {
                prediction: 0.,
                mean_deviance: Some(0.)
            }
        );
        Ok(())
    }
}
