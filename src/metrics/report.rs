//! Optional classifier diagnostics. The training loop only uses the summary
//! reducer, so it never sorts validation scores or opens temporary files.
use super::{Class, Metrics, Network, Profile, Reducer, curves, data};
use anyhow::{Result, ensure};
use serde::Serialize;
use std::path::Path;

/// Per-class scores, ordered by the saved label ID.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ClassMetrics {
    pub class: usize,
    /// Rows with this true label.
    pub support: u64,
    pub predicted: u64,
    /// Undefined if no predictions have this label.
    pub precision: Option<f64>,
    /// Undefined if the label does not appear in the input.
    pub recall: Option<f64>,
    /// Zero when both counts are zero, matching macro F1.
    pub f1: f64,
}

/// One occupied confidence band, with the upper edge excluded except at 1.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ConfidenceBin {
    pub lower: f64,
    pub upper: f64,
    pub rows: u64,
    pub mean_confidence: f64,
    pub accuracy: f64,
}

/// How often the correct class appears in the first `k` guesses.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct TopKAccuracy {
    pub k: usize,
    pub hits: u64,
    pub accuracy: f64,
}

/// Summary, class errors, probability diagnostics and binary ranking quality.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ClassificationReport {
    #[serde(flatten)]
    pub metrics: Metrics,
    /// Mean recall over classes with nonzero support.
    pub balanced_accuracy: f64,
    /// Mean squared probability error for class 1 in binary classification.
    /// Multiclass uses the sum over all classes per row.
    pub brier_score: f64,
    /// Mean absolute gap between accuracy and confidence, weighted by bin size.
    pub expected_calibration_error: f64,
    pub confidence_bins: Vec<ConfidenceBin>,
    pub per_class: Vec<ClassMetrics>,
    /// Cumulative hits for k = 1 through the number of classes. Equal
    /// logits prefer smaller class IDs, matching `Predictor::top_classes`.
    pub top_k_accuracy: Vec<TopKAccuracy>,
    /// Actual labels index rows; predicted labels index columns.
    pub confusion_matrix: Vec<Vec<u64>>,
    /// Defined for binary data with both labels; ties get half credit.
    pub roc_auc: Option<f64>,
    /// Non-interpolated AP, defined for binary data with at least one positive.
    pub average_precision: Option<f64>,
}

#[derive(Default)]
struct Band {
    rows: u64,
    correct: u64,
    confidence: f64,
}

struct Report {
    summary: Reducer,
    confusion: Vec<Vec<u64>>,
    ranks: Vec<u64>,
    bands: [Band; 10],
    brier: f64,
    weights: Vec<f64>,
    scores: Option<curves::Scores>,
}

impl Report {
    fn new(classes: usize) -> Self {
        Self {
            summary: Reducer {
                classes: (0..classes).map(|_| Class::default()).collect(),
                ..Default::default()
            },
            confusion: vec![vec![0; classes]; classes],
            ranks: vec![0; classes],
            bands: Default::default(),
            brier: 0.,
            weights: Vec::with_capacity(classes),
            scores: (classes == 2).then(curves::Scores::default),
        }
    }

    fn add(&mut self, actual: usize, logits: &[f32]) -> Result<()> {
        self.weights.clear();
        let (best, sum) = self
            .summary
            .add_class(actual, logits, |w| self.weights.push(w));
        self.confusion[actual][best] += 1;
        // The position of the true label gives hits for every k. Skip the
        // extra scan for correct predictions and never sort the whole row.
        let rank = if actual == best {
            0
        } else {
            let mut binary = [0.; 2];
            let scores = super::class_logits(logits, &mut binary);
            (0..scores.len())
                .filter(|&i| super::class_order(scores, i, actual).is_lt())
                .count()
        };
        self.ranks[rank] += 1;
        // The winning class has shifted softmax weight exp(0) = 1.
        let confidence = 1. / sum;
        let index = ((confidence * 10.) as usize).min(9);
        let bin = &mut self.bands[index];
        bin.rows += 1;
        bin.correct += u64::from(best == actual);
        bin.confidence += confidence;
        if let Some(scores) = &mut self.scores {
            scores.push(logits[0], actual)?;
            self.brier += (self.weights[1] / sum - actual as f64).powi(2);
        } else {
            for (class, &w) in self.weights.iter().enumerate() {
                self.brier += (w / sum - f64::from(class == actual)).powi(2);
            }
        }
        Ok(())
    }

    fn finish(self) -> Result<ClassificationReport> {
        let metrics = self.summary.finish()?;
        let n = metrics.rows() as f64;
        let mut recall_sum = 0.;
        let mut present = 0;
        let mut per_class = Vec::with_capacity(self.summary.classes.len());
        for (class, c) in self.summary.classes.iter().enumerate() {
            let ratio = |den| (den > 0).then(|| c.hits as f64 / den as f64);
            let recall = ratio(c.actual);
            if let Some(value) = recall {
                recall_sum += value;
                present += 1;
            }
            per_class.push(ClassMetrics {
                class,
                support: c.actual,
                predicted: c.predicted,
                precision: ratio(c.predicted),
                recall,
                f1: c.f1(),
            });
        }
        let mut gap = 0.;
        let mut confidence_bins = Vec::new();
        for (i, b) in self
            .bands
            .into_iter()
            .enumerate()
            .filter(|(_, b)| b.rows > 0)
        {
            gap += (b.correct as f64 - b.confidence).abs();
            confidence_bins.push(ConfidenceBin {
                lower: i as f64 / 10.,
                upper: (i + 1) as f64 / 10.,
                rows: b.rows,
                mean_confidence: b.confidence / b.rows as f64,
                accuracy: b.correct as f64 / b.rows as f64,
            });
        }
        let (roc_auc, average_precision) = match self.scores {
            Some(scores) => scores.finish()?,
            None => (None, None),
        };
        let mut hits = 0;
        let top_k_accuracy = self
            .ranks
            .into_iter()
            .enumerate()
            .map(|(i, count)| {
                hits += count;
                TopKAccuracy {
                    k: i + 1,
                    hits,
                    accuracy: hits as f64 / n,
                }
            })
            .collect();
        Ok(ClassificationReport {
            metrics,
            top_k_accuracy,
            balanced_accuracy: recall_sum / f64::from(present),
            brier_score: self.brier / n,
            expected_calibration_error: gap / n,
            confidence_bins,
            per_class,
            confusion_matrix: self.confusion,
            roc_auc,
            average_precision,
        })
    }
}

pub(crate) fn classification_report(
    net: &Network,
    profile: &Profile,
    path: &Path,
    size: usize,
) -> Result<ClassificationReport> {
    ensure!(
        profile.schema.task.is_classification(),
        "detailed evaluation requires a binary or multiclass classifier"
    );
    let mut report = Report::new(profile.schema.classes.unwrap_or(2));
    data::batches(path, profile, true, size, |batch| {
        let outputs = net.logits(batch)?;
        for (&actual, scores) in batch
            .y
            .iter()
            .zip(outputs.chunks_exact(profile.schema.outputs()))
        {
            report.add(actual as usize, scores)?;
        }
        Ok(())
    })?;
    report.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binary_ties_extremes_and_confidence_bands() -> Result<()> {
        let mut report = Report::new(2);
        for (label, z) in [(1, 0.), (0, -0.), (1, 1000.), (1, -1000.)] {
            report.add(label, &[z])?;
        }
        let r = report.finish()?;
        assert_eq!(r.confusion_matrix, [[1, 0], [2, 1]]);
        assert_eq!(r.top_k_accuracy[0].hits, 2);
        assert_eq!(r.top_k_accuracy[1].accuracy, 1.);
        assert_eq!(r.roc_auc, Some(0.5));
        assert_eq!(r.average_precision, Some((1. + 2. / 3. + 0.75) / 3.));
        assert_eq!(r.brier_score, 0.375);
        assert_eq!(r.balanced_accuracy, 2. / 3.);
        assert_eq!(r.expected_calibration_error, 0.25);
        assert_eq!(r.confidence_bins.len(), 2);
        assert_eq!(r.confidence_bins[0].lower, 0.5);
        assert_eq!(r.confidence_bins[1].upper, 1.);
        Ok(())
    }

    #[test]
    fn multiclass_uses_all_probabilities_and_excludes_absent_recall() -> Result<()> {
        let mut report = Report::new(3);
        report.add(1, &[0., 0., 0.])?;
        report.add(2, &[0., 0., 1000.])?;
        let r = report.finish()?;
        assert_eq!(r.confusion_matrix, [[0, 0, 0], [1, 0, 0], [0, 0, 1]]);
        assert_eq!(r.top_k_accuracy[0].accuracy, 0.5);
        assert_eq!(r.top_k_accuracy[1].hits, 2);
        assert_eq!(r.balanced_accuracy, 0.5);
        assert_eq!(r.per_class[0].recall, None);
        assert_eq!(r.per_class[1].precision, None);
        assert_eq!(r.per_class[0].precision, Some(0.));
        assert!((r.brier_score - 1. / 3.).abs() < 1e-15);
        assert!((r.expected_calibration_error - 1. / 6.).abs() < 1e-15);
        assert_eq!((r.roc_auc, r.average_precision), (None, None));
        Ok(())
    }
}
