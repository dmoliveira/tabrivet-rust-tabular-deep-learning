//! Optional weighted binary average precision, separate from constant-space reports.
use super::{Sum, WeightedReport, WeightedScores, validate_probabilities};
use anyhow::{Result, ensure};
use serde::Serialize;

/// The ordinary weighted classification report and optional ranking metric.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct WeightedBinaryReport {
    /// The same weighted counts and metrics as [`WeightedScores`].
    pub weighted: WeightedReport,
    /// Sum of the positive weights on actual class-1 rows.
    pub positive_weight: f64,
    /// Non-interpolated average precision; absent when positive weight is zero.
    pub average_precision: Option<f64>,
}

struct Row {
    score: f64,
    weight: f64,
    positive: bool,
}

/// Opt-in binary classification report with weighted average precision.
///
/// Supply both probabilities in class order as `f64`; class 1 is positive.
/// Weight and probability validation, row counts, and all non-ranking scores
/// match [`WeightedScores::push_probabilities`]. An all-zero-weight stream is
/// an error; a valid stream with no positive-class weight has no AP.
///
/// This accumulator stores one score and weight per nonzero-weight row and
/// sorts those rows at finish. Its space is O(rows), and sorting takes
/// O(rows log rows). Equal scores, including signed zeros, enter together.
/// The ordinary [`WeightedScores`] path does not retain predictions.
///
/// ```
/// use tabrivet::WeightedBinaryScores;
/// let mut s = WeightedBinaryScores::new();
/// s.push_probabilities(1, &[0.2, 0.8], 0.5)?;
/// s.push_probabilities(0, &[0.2, 0.8], 1.5)?;
/// s.push_probabilities(1, &[0.7, 0.3], 1.0)?;
/// let report = s.finish()?;
/// assert!((report.average_precision.unwrap() - 5. / 12.).abs() < 1e-12);
/// assert_eq!(report.positive_weight, 1.5);
/// # Ok::<(), anyhow::Error>(())
/// ```
pub struct WeightedBinaryScores {
    scores: WeightedScores,
    rows: Vec<Row>,
}

impl Default for WeightedBinaryScores {
    fn default() -> Self {
        Self::new()
    }
}

impl WeightedBinaryScores {
    /// Start a two-class report with no observations.
    pub fn new() -> Self {
        Self {
            scores: WeightedScores::classification(2).expect("two classes are valid"),
            rows: Vec::new(),
        }
    }

    /// Add one row. Invalid rows do not consume a position.
    pub fn push_probabilities(
        &mut self,
        actual: usize,
        probabilities: &[f64],
        weight: f64,
    ) -> Result<()> {
        self.scores.check(weight)?;
        ensure!(actual < 2, "class ID out of bounds");
        validate_probabilities(2, probabilities)?;
        if weight > 0. {
            self.rows.try_reserve(1)?;
        }
        self.scores
            .push_probabilities(actual, probabilities, weight)?;
        if weight > 0. {
            let score = probabilities[1];
            self.rows.push(Row {
                score: if score == 0. { 0. } else { score },
                weight,
                positive: actual == 1,
            });
        }
        Ok(())
    }

    /// Finalize the weighted report and the threshold-grouped ranking.
    pub fn finish(mut self) -> Result<WeightedBinaryReport> {
        let weighted = self.scores.finish()?;
        let scale = weighted.max_weight;
        let mut positive_weight = Sum::default();
        let mut positive_scaled = Sum::default();
        for row in &self.rows {
            if row.positive {
                positive_weight.add(row.weight);
                positive_scaled.add(row.weight / scale);
            }
        }
        let average_precision = if positive_scaled.value == 0. {
            None
        } else {
            self.rows
                .sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
            let mut seen = Sum::default();
            let mut hits = Sum::default();
            let mut ap = Sum::default();
            let mut index = 0;
            while index < self.rows.len() {
                let score = self.rows[index].score;
                let mut added = Sum::default();
                while index < self.rows.len() && self.rows[index].score == score {
                    let row = &self.rows[index];
                    let weight = row.weight / scale;
                    seen.add(weight);
                    if row.positive {
                        added.add(weight);
                    }
                    index += 1;
                }
                hits.add(added.value);
                if added.value > 0. {
                    ap.add((added.value / positive_scaled.value) * (hits.value / seen.value));
                }
            }
            ensure!(
                ap.value.is_finite() && (0. ..=1. + 1e-12).contains(&ap.value),
                "non-finite weighted average precision"
            );
            Some(ap.value.clamp(0., 1.))
        };
        Ok(WeightedBinaryReport {
            weighted,
            positive_weight: positive_weight.value,
            average_precision,
        })
    }
}
