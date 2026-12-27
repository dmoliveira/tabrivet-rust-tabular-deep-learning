//! A single scoring stream can update both the whole split and exact groups.
mod plot;

use super::{ClassificationReport, ClassificationScores, Values};
use crate::data::GroupIndex;
use anyhow::Result;
use serde::Serialize;

const MAX_GROUPS: usize = 1_024;
const MAX_CELLS: usize = 1_048_576;

/// Detailed metrics for one observed group. The class order and number of
/// classes are the same as in the overall report, even for absent labels.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ClassificationGroup {
    /// Exact group ID, preserving leading zeros, case and Unicode spelling.
    pub group: String,
    pub scores: ClassificationReport,
}

/// Two ways to average the same classification errors.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct GroupedClassificationReport {
    /// One vote per row, in input order. Binary ties span all groups.
    pub overall: ClassificationReport,
    /// One vote per observed group, regardless of row count. Lower is better.
    pub mean_group_log_loss: f64,
    /// Nonempty groups in ascending UTF-8 order. Each uses its own denominators.
    pub groups: Vec<ClassificationGroup>,
}

/// Score interleaved groups and the original stream in a single pass.
///
/// As with [`ClassificationScores`], choose **one** input type for all rows.
/// Group IDs must be 1–256 UTF-8 bytes, already trimmed and free of control
/// characters. Invalid rows and excess groups are rejected without changing
/// the counts. Discard the accumulator after a temporary-file error.
///
/// Supports up to 1,024 groups and 1,048,576 confusion cells including the
/// overall matrix: `(groups + 1) × classes²`. For example, 256 classes
/// allow 15 groups. Binary ROC, average precision and review share one
/// 8 MiB sort buffer across all groups. It holds 1,048,576 `f32` scores
/// or 524,288 `f64` scores before spilling to temporary files.
///
/// ```
/// use tabrivet::GroupedClassificationScores;
/// let mut s = GroupedClassificationScores::new(2)?.with_review(&[50])?;
/// s.push_probabilities("shop", 1, &[0.25, 0.75])?;
/// s.push_probabilities("app", 0, &[0.25, 0.75])?;
/// s.push_probabilities("shop", 0, &[0.75, 0.25])?;
/// let report = s.finish()?;
/// assert_eq!(report.groups[0].group, "app");
/// assert_eq!(report.groups[0].scores.metrics.rows(), 1);
/// assert_eq!(report.overall.metrics.rows(), 3);
/// assert!(report.mean_group_log_loss > report.overall.metrics.score());
/// # Ok::<(), anyhow::Error>(())
/// ```
pub struct GroupedClassificationScores {
    pub(crate) index: GroupIndex,
    pub(crate) scores: ClassificationScores,
}

impl GroupedClassificationScores {
    /// Use two classes for binary classification or 3–256 for multiclass.
    pub fn new(classes: usize) -> Result<Self> {
        let scores = ClassificationScores::new(classes)?;
        // Validated above. Reserve a complete matrix for the pooled stream.
        let limit = MAX_GROUPS.min(MAX_CELLS / (classes * classes) - 1);
        Ok(Self {
            index: GroupIndex::new(limit),
            scores,
        })
    }

    /// Track class-1 probability calibration for each group and overall.
    pub fn with_positive_reliability(mut self) -> Result<Self> {
        self.scores = self.scores.with_positive_reliability()?;
        Ok(self)
    }

    /// Apply the same increasing binary review percentages independently
    /// to each group and to the pooled stream. Each budget rounds down.
    pub fn with_review(mut self, percentages: &[u8]) -> Result<Self> {
        self.scores = self.scores.with_review(percentages)?;
        Ok(self)
    }

    /// Supply one binary logit or a logit per class as in
    /// [`ClassificationScores::push_logits`].
    pub fn push_logits(&mut self, group: &str, actual: usize, logits: &[f32]) -> Result<()> {
        self.push(group, actual, Values::Logits(logits, 1.))
    }

    /// Supply a probability per class, including both binary probabilities,
    /// as in [`ClassificationScores::push_probabilities`].
    pub fn push_probabilities(
        &mut self,
        group: &str,
        actual: usize,
        probabilities: &[f32],
    ) -> Result<()> {
        self.push(group, actual, Values::Probabilities(probabilities))
    }

    /// As in [`ClassificationScores::push_probabilities_f64`]. For binary
    /// classification, each 16-byte sort key retains the exact class-1
    /// probability, group and label, including ties across groups.
    pub fn push_probabilities_f64(
        &mut self,
        group: &str,
        actual: usize,
        probabilities: &[f64],
    ) -> Result<()> {
        self.push(group, actual, Values::Probabilities64(probabilities, None))
    }

    fn push(&mut self, group: &str, actual: usize, values: Values<'_>) -> Result<()> {
        self.scores.validate(actual, values)?;
        let id = self.index.intern(group)?;
        self.scores.record(id, actual, values)
    }

    /// Finalize the report. At least one observation is required.
    pub fn finish(self) -> Result<GroupedClassificationReport> {
        let mut reports = self.scores.finish_reports()?.into_iter();
        let overall = reports.next().expect("pooled report");
        let mut groups = reports
            .map(|scores| ClassificationGroup {
                group: String::new(),
                scores,
            })
            .collect::<Vec<_>>();
        for (name, id) in self.index.names() {
            groups[usize::from(id) - 1].group = name;
        }
        groups.sort_unstable_by(|a, b| a.group.cmp(&b.group));
        let mean_group_log_loss =
            groups.iter().map(|g| g.scores.metrics.score()).sum::<f64>() / groups.len() as f64;
        Ok(GroupedClassificationReport {
            overall,
            mean_group_log_loss,
            groups,
        })
    }
}

#[cfg(test)]
mod tests;
