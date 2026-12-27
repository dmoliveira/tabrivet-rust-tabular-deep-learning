//! Optional classifier diagnostics. The training loop only uses the summary
//! reducer, so it never sorts validation scores or opens temporary files.
mod grouped;
mod ovr;
pub use ovr::{ClassCurve, CurveMean, OneVsRest};
mod positive;
pub use positive::{PositiveBin, PositiveReliability};
mod values;
pub use grouped::{ClassificationGroup, GroupedClassificationReport, GroupedClassificationScores};

use super::{Metrics, Network, Profile, Reducer, ReviewReport, curves, data};
use anyhow::{Result, ensure};
use serde::Serialize;
use std::path::Path;
use values::Values;

/// Additional work for a detailed classifier report. Defaults retain the
/// original summary, confidence bands and binary curves.
#[derive(Clone, Copy, Debug, Default)]
pub struct ClassificationOptions<'a> {
    pub review_percent: &'a [u8],
    pub positive_reliability: bool,
    /// Requested multiclass columns, in report order. Empty disables sorting.
    pub one_vs_rest: &'a [usize],
    /// Fail if a requested ROC AUC or AP is undefined.
    pub strict_curves: bool,
}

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
    /// scores prefer smaller class IDs.
    pub top_k_accuracy: Vec<TopKAccuracy>,
    /// Actual labels index rows; predicted labels index columns.
    pub confusion_matrix: Vec<Vec<u64>>,
    /// Defined for binary data with both labels; ties get half credit.
    pub roc_auc: Option<f64>,
    /// Non-interpolated AP, defined for binary data with at least one positive.
    pub average_precision: Option<f64>,
    /// Optional binary queue diagnostics requested with [`ClassificationScores::with_review`].
    #[serde(skip_serializing_if = "Option::is_none")]
    pub review: Option<ReviewReport>,
    /// Calibration of class 1, independently of which class won.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub positive_reliability: Option<PositiveReliability>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub one_vs_rest: Option<OneVsRest>,
}

#[derive(Default)]
struct Band {
    rows: u64,
    correct: u64,
    confidence: f64,
}

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Input {
    Logits,
    Probabilities,
    Probabilities64,
}

pub(super) fn validate_logits(n: usize, values: &[f32]) -> Result<()> {
    ensure!(
        values.len() == if n == 2 { 1 } else { n } && values.iter().all(|v| v.is_finite()),
        "expected finite logits matching the classifier width"
    );
    Ok(())
}

pub(super) fn validate_probabilities<T: Copy + Into<f64>>(n: usize, values: &[T]) -> Result<()> {
    ensure!(values.len() == n, "expected {n} probabilities");
    let mut sum = 0_f64;
    for &value in values {
        let p = value.into();
        ensure!((0.0..=1.0).contains(&p), "expected a probability in [0, 1]");
        sum += p;
    }
    ensure!((sum - 1.).abs() <= 1e-6, "probabilities must sum to one");
    Ok(())
}

/// Accumulate the same diagnostics as [`crate::Predictor::classification_report`]
/// for a baseline or another classifier, one labeled example at a time.
/// Use one method throughout: [`Self::push_logits`], [`Self::push_probabilities`]
/// or [`Self::push_probabilities_f64`]. Changing the ranking key or its
/// precision midstream can change the order of a review queue.
/// Multiclass memory depends only on the class count. Exact binary ROC and
/// precision-recall curves spill to temporary files above 1,048,576 rows.
///
/// ```
/// use tabrivet::metrics::ClassificationScores;
/// let mut scores = ClassificationScores::new(3)?;
/// // Training frequencies [7, 0, 2] + one pseudocount per class.
/// // Softmax of log weights is the normalized distribution [8, 1, 3] / 12.
/// let logits = [8_f32, 1., 3.].map(f32::ln);
/// scores.push_logits(2, &logits)?;
/// let report = scores.finish()?;
/// assert_eq!(report.top_k_accuracy[0].hits, 0);
/// assert_eq!(report.top_k_accuracy[1].hits, 1);
/// # Ok::<(), anyhow::Error>(())
/// ```
pub struct ClassificationScores {
    input: Option<Input>,
    // A grouped evaluation also updates one group per row without
    // allocating any additional sort buffers.
    overall: Totals,
    groups: Vec<Totals>,
    weights: Vec<f64>,
    scores: Option<curves::Ranking>,
    ovr: Option<Box<ovr::Tracker>>,
    review_percent: Vec<u8>,
}

struct Totals {
    summary: Reducer,
    confusion: Vec<Vec<u64>>,
    ranks: Vec<u64>,
    bands: [Band; 10],
    positive: Option<Box<positive::Bands>>,
    brier: f64,
}

impl ClassificationScores {
    /// Use two classes for binary classification or 3–256 for multiclass.
    pub fn new(classes: usize) -> Result<Self> {
        ensure!((2..=256).contains(&classes), "expected 2..256 classes");
        Ok(Self {
            input: None,
            overall: Totals::new(classes, false),
            groups: Vec::new(),
            weights: if classes == 2 {
                Vec::new()
            } else {
                Vec::with_capacity(classes)
            },
            scores: None,
            ovr: None,
            review_percent: vec![],
        })
    }

    pub(crate) fn configured(classes: usize, options: ClassificationOptions<'_>) -> Result<Self> {
        let mut scores = Self::new(classes)?.with_review(options.review_percent)?;
        if options.positive_reliability {
            scores = scores.with_positive_reliability()?;
        }
        if !options.one_vs_rest.is_empty() || options.strict_curves {
            scores = scores.with_one_vs_rest(options.one_vs_rest, options.strict_curves)?;
        }
        Ok(scores)
    }

    /// Request exact one-vs-rest curves before adding rows. A single 8 MiB
    /// buffer spills after 524,288 scored entries across all requested classes.
    pub fn with_one_vs_rest(mut self, classes: &[usize], strict: bool) -> Result<Self> {
        ensure!(
            self.input.is_none(),
            "enable one-vs-rest curves before scoring"
        );
        self.ovr = Some(Box::new(ovr::Tracker::new(
            self.overall.ranks.len(),
            classes,
            strict,
        )?));
        Ok(self)
    }

    /// Track the class-1 probability used by the Brier score. Enable before
    /// adding rows, on binary classifiers only.
    pub fn with_positive_reliability(mut self) -> Result<Self> {
        ensure!(
            self.input.is_none() && self.overall.ranks.len() == 2,
            "enable class-1 reliability before scoring a binary classifier"
        );
        self.overall.positive = Some(Box::default());
        Ok(self)
    }

    /// Add binary review budgets in increasing whole percentages (1–100).
    /// An empty slice disables review. All budgets reuse the ROC/AP sort.
    ///
    /// ```
    /// use tabrivet::metrics::ClassificationScores;
    /// let mut scores = ClassificationScores::new(2)?.with_review(&[50, 100])?;
    /// for (actual, logit) in [(1, 2.), (0, 1.), (1, 1.), (0, -1.)] {
    ///     scores.push_logits(actual, &[logit])?;
    /// }
    /// let report = scores.finish()?.review.unwrap();
    /// let half = &report.budgets[0];
    /// // One certain hit, plus one place for two equally scored rows.
    /// assert_eq!((half.min_positives, half.max_positives), (1, 2));
    /// assert_eq!(half.expected_positives, 1.5);
    /// assert_eq!(half.lift, Some(1.5));
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn with_review(mut self, percentages: &[u8]) -> Result<Self> {
        ensure!(
            percentages.is_empty() || self.overall.ranks.len() == 2,
            "review budgets require a binary classifier"
        );
        ensure!(
            percentages.iter().all(|p| (1..=100).contains(p))
                && percentages.windows(2).all(|p| p[0] < p[1]),
            "review percentages must increase strictly from 1 to 100"
        );
        self.review_percent = percentages.to_vec();
        Ok(self)
    }

    /// Supply one finite binary logit (class 1 versus class 0), or one
    /// finite logit per class for multiclass. Equal logits prefer smaller
    /// class IDs. A validation error does not consume the row. Discard the
    /// accumulator if a temporary-file operation fails.
    pub fn push_logits(&mut self, actual: usize, logits: &[f32]) -> Result<()> {
        self.push(0, actual, Values::Logits(logits, 1.))
    }

    /// Supply one exported probability per class in class-ID order, including
    /// both `[p0, p1]` for binary. Values must be finite and in `[0, 1]`, with
    /// an absolute sum error at most `1e-6`. Values are widened to `f64`
    /// without renormalization. Only log loss floors the true class at `1e-15`.
    /// Confidence is the maximum; ties prefer the lowest class ID. Binary
    /// ROC, AP and review rank every row by its original `f32` class-1 value.
    ///
    /// Invalid rows and mixing with logits return an error without consuming
    /// the row. Discard the accumulator if a temporary-file operation fails.
    ///
    /// ```
    /// use tabrivet::ClassificationScores;
    /// let mut scores = ClassificationScores::new(2)?;
    /// scores.push_probabilities(1, &[0.25, 0.75])?;
    /// assert_eq!(scores.finish()?.brier_score, 0.0625);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn push_probabilities(&mut self, actual: usize, probabilities: &[f32]) -> Result<()> {
        self.probabilities_at(0, actual, probabilities)
    }

    /// Supply `f64` probabilities in class-ID order, for example from
    /// [`super::Prediction::Classification`]. The same validation and loss
    /// floor as [`Self::push_probabilities`] apply. Keep the original `f64`
    /// values for class order, binary ROC, AP and review, even below the floor.
    /// Choose one precision for the entire stream.
    ///
    /// ```
    /// use tabrivet::ClassificationScores;
    /// let mut scores = ClassificationScores::new(2)?.with_review(&[50])?;
    /// // These two class-1 probabilities would tie after rounding to f32.
    /// scores.push_probabilities_f64(0, &[0.5, 0.5])?;
    /// scores.push_probabilities_f64(1, &[0.499999999, 0.500000001])?;
    /// let report = scores.finish()?;
    /// assert_eq!(report.roc_auc, Some(1.));
    /// assert_eq!(report.review.unwrap().budgets[0].min_positives, 1);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn push_probabilities_f64(&mut self, actual: usize, probabilities: &[f64]) -> Result<()> {
        self.push(0, actual, Values::Probabilities64(probabilities, None))
    }

    pub(crate) fn probabilities_at(
        &mut self,
        id: u16,
        actual: usize,
        probabilities: &[f32],
    ) -> Result<()> {
        self.push(id, actual, Values::Probabilities(probabilities))
    }

    fn push(&mut self, id: u16, actual: usize, values: Values<'_>) -> Result<()> {
        self.validate(actual, values)?;
        self.record(id, actual, values)
    }

    fn validate(&self, actual: usize, values: Values<'_>) -> Result<()> {
        let n = self.overall.ranks.len();
        ensure!(actual < n, "class ID out of bounds");
        values.validate(n)?;
        self.check_input(values.input())
    }

    fn check_input(&self, input: Input) -> Result<()> {
        ensure!(
            self.overall.summary.rows < u64::MAX,
            "too many observations"
        );
        ensure!(
            self.input.is_none_or(|previous| previous == input),
            "cannot mix logits and probabilities or change probability precision"
        );
        Ok(())
    }

    /// CSV decoding has checked the label and the ensemble has checked its
    /// probabilities. Singleton logits affect class order only, never ROC/AP.
    pub(crate) fn add_decoded(
        &mut self,
        id: u16,
        actual: usize,
        probabilities: &[f64],
        logits: Option<&[f32]>,
    ) -> Result<()> {
        self.check_input(Input::Probabilities64)?;
        self.record(id, actual, Values::Probabilities64(probabilities, logits))
    }

    // Both CSV reports use this path. The decoder and network already
    // checked labels and finite outputs; external callers use validate.
    pub(crate) fn batch(
        &mut self,
        net: &Network,
        profile: &Profile,
        batch: &data::Batch,
        groups: Option<&[u16]>,
        scale: f64,
    ) -> Result<()> {
        let group = |i: usize| groups.map_or(0, |ids| ids[i]);
        #[cfg(not(feature = "torch"))]
        if profile.model.shared_members > 1 {
            let inputs = crate::model::row::Inputs::Dense(&batch.x);
            let means = crate::predict::shared::predictions(net, profile, inputs, None)?;
            for (i, mean) in means.iter().enumerate() {
                let super::Prediction::Classification { probabilities, .. } = mean else {
                    unreachable!("expected a classifier")
                };
                self.check_input(Input::Probabilities64)?;
                let values = if scale == 1. {
                    Values::Probabilities64(probabilities, None)
                } else {
                    Values::ScaledMean(probabilities, scale)
                };
                self.record(group(i), batch.y[i] as usize, values)?;
            }
            return Ok(());
        }
        let logits = net.logits(batch)?;
        for (i, row) in logits.chunks_exact(profile.schema.outputs()).enumerate() {
            self.check_input(Input::Logits)?;
            self.record(group(i), batch.y[i] as usize, Values::Logits(row, scale))?;
        }
        Ok(())
    }

    fn record(&mut self, id: u16, actual: usize, values: Values<'_>) -> Result<()> {
        let input = values.input();
        let binary = if self.overall.ranks.len() == 2 {
            let scores = self.scores.get_or_insert_with(|| {
                curves::Ranking::new(id != 0 && input == Input::Probabilities64)
            });
            Some(values.binary(actual, id, scores)?)
        } else {
            None
        };
        self.input = Some(input);
        // Nonzero IDs are assigned in order of first appearance.
        let mut group = id.checked_sub(1).map(|i| {
            let i = usize::from(i);
            if i == self.groups.len() {
                self.groups.push(Totals::new(
                    self.overall.ranks.len(),
                    self.overall.positive.is_some(),
                ));
            }
            &mut self.groups[i]
        });
        if let Some(row) = binary {
            let squared = (row.positive - actual as f64).powi(2);
            let add = |totals: &mut Totals| {
                totals.record(
                    actual,
                    row.best,
                    usize::from(row.best != actual),
                    row.loss,
                    row.confidence,
                );
                totals.brier += squared;
                if let Some(bands) = &mut totals.positive {
                    bands.record(row.positive, actual);
                }
            };
            add(&mut self.overall);
            if let Some(g) = group {
                add(g);
            }
            return Ok(());
        }

        let row = values.multiclass(actual, &mut self.weights);
        if let Some(curves) = &mut self.ovr {
            curves.push(actual, values, &row)?;
        }
        let confidence = row.weights[row.best] / row.divisor;
        self.overall
            .record(actual, row.best, row.rank, row.loss, confidence);
        if let Some(group) = &mut group {
            group.record(actual, row.best, row.rank, row.loss, confidence);
        }
        // Keep the same class-by-class addition order as independent scans.
        for (class, &w) in row.weights.iter().enumerate() {
            let squared = (w / row.divisor - f64::from(class == actual)).powi(2);
            self.overall.brier += squared;
            if let Some(g) = &mut group {
                g.brier += squared;
            }
        }
        Ok(())
    }

    /// Finalize the report. At least one labeled example is required.
    pub fn finish(self) -> Result<ClassificationReport> {
        Ok(self.finish_reports()?.remove(0))
    }

    fn finish_reports(self) -> Result<Vec<ClassificationReport>> {
        let mut reports = std::iter::once(self.overall)
            .chain(self.groups)
            .map(|totals| totals.finish(self.review_percent.len()))
            .collect::<Result<Vec<_>>>()?;
        if let Some(scores) = self.scores {
            let curves = scores.curves(reports.len(), |index, above, counts| {
                if let Some(r) = &mut reports[index].review {
                    r.advance(&self.review_percent, above, counts);
                }
            })?;
            for (report, curve) in reports.iter_mut().zip(curves) {
                (report.roc_auc, report.average_precision) = curve.finish();
            }
        }
        if let Some(curves) = self.ovr {
            reports[0].one_vs_rest = Some(curves.finish(&reports[0])?);
        }
        Ok(reports)
    }
}

impl Totals {
    fn new(classes: usize, positive: bool) -> Self {
        Self {
            summary: Reducer::classifier(classes),
            confusion: vec![vec![0; classes]; classes],
            ranks: vec![0; classes],
            bands: Default::default(),
            positive: positive.then(Box::default),
            brier: 0.,
        }
    }

    fn record(&mut self, actual: usize, best: usize, rank: usize, loss: f64, confidence: f64) {
        self.summary.record_class(actual, best, loss);
        self.confusion[actual][best] += 1;
        // One histogram gives cumulative hits for every k without sorting.
        self.ranks[rank] += 1;
        let index = ((confidence * 10.) as usize).min(9);
        let bin = &mut self.bands[index];
        bin.rows += 1;
        bin.correct += u64::from(best == actual);
        bin.confidence += confidence;
    }

    fn finish(self, budgets: usize) -> Result<ClassificationReport> {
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
            let lower = i as f64 / 10.;
            let upper = (i + 1) as f64 / 10.;
            // For ten identical 0.1 probabilities the running sum can be
            // 0.9999999999999999. The true mean cannot leave its own band.
            let rows = b.rows as f64;
            let sum = b.confidence.clamp(lower * rows, upper * rows);
            gap += (b.correct as f64 - sum).abs();
            confidence_bins.push(ConfidenceBin {
                lower,
                upper,
                rows: b.rows,
                mean_confidence: (sum / rows).clamp(lower, upper),
                accuracy: b.correct as f64 / rows,
            });
        }
        let review =
            (budgets > 0).then(|| ReviewReport::new(metrics.rows(), per_class[1].support, budgets));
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
            roc_auc: None,
            average_precision: None,
            one_vs_rest: None,
            positive_reliability: self.positive.map(|bands| bands.finish(n)),
            review,
        })
    }
}

pub(crate) fn classification_report(
    net: &Network,
    profile: &Profile,
    path: &Path,
    size: usize,
    options: ClassificationOptions<'_>,
) -> Result<ClassificationReport> {
    ensure!(
        profile.schema.task.is_classification(),
        "detailed evaluation requires a binary or multiclass classifier"
    );
    let mut report =
        ClassificationScores::configured(profile.schema.classes.unwrap_or(2), options)?;
    data::batches(path, profile, true, size, |batch| {
        report.batch(net, profile, batch, None, 1.)
    })?;
    report.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binary_exports_floor_only_loss_and_rank_every_row() -> Result<()> {
        let mut scores = ClassificationScores::new(2)?.with_review(&[25, 100])?;
        scores.push_probabilities(1, &[0.5, 0.5])?;
        scores.push_probabilities(0, &[0.5, 0.5])?;
        // Below the loss floor, but strictly above zero for ranking.
        scores.push_probabilities(1, &[1., 1e-20])?;
        scores.push_probabilities(0, &[1., 0.])?;
        let r = scores.finish()?;
        assert_eq!(r.confusion_matrix, [[2, 0], [2, 0]]);
        assert_eq!(r.metrics.score(), (2. * 2_f64.ln() - 1e-15_f64.ln()) / 4.);
        assert_eq!(r.brier_score, 0.375);
        assert_eq!(r.roc_auc, Some(0.625));
        assert_eq!(r.average_precision, Some((0.5 + 2. / 3.) / 2.));
        let review = r.review.unwrap();
        assert_eq!(review.budgets[0].expected_positives, 0.5);
        assert_eq!(review.budgets[0].tie.unwrap().rows, 2);
        assert_eq!(review.budgets[1].reviewed, 4);
        assert_eq!(review.budgets[1].min_positives, 2);
        Ok(())
    }

    #[test]
    fn binary_exports_use_both_columns_as_supplied() -> Result<()> {
        let mut scores = ClassificationScores::new(2)?;
        let row = [0.4999997_f32, 0.4999995];
        scores.push_probabilities(0, &row)?;
        let r = scores.finish()?;
        assert_eq!(r.metrics.score(), -f64::from(row[0]).ln());
        assert_eq!(r.confusion_matrix, [[1, 0], [0, 0]]);
        assert_eq!(r.confidence_bins[0].lower, 0.4);
        assert_eq!(r.confidence_bins[0].mean_confidence, f64::from(row[0]));
        assert_eq!(r.brier_score, f64::from(row[1]).powi(2));
        Ok(())
    }

    #[test]
    fn multiclass_exports_keep_mass_and_class_order() -> Result<()> {
        let mut scores = ClassificationScores::new(3)?;
        let p = 0.37500048_f32;
        scores.push_probabilities(2, &[0.25, p, p])?;
        let r = scores.finish()?;
        let p = f64::from(p);
        assert_eq!(r.metrics.score(), -p.ln());
        assert_eq!(r.per_class[1].predicted, 1);
        assert_eq!(r.per_class[2].recall, Some(0.));
        assert_eq!(r.top_k_accuracy[0].hits, 0);
        assert_eq!(r.top_k_accuracy[1].hits, 1);
        assert_eq!(r.confidence_bins[0].mean_confidence, p);
        assert_eq!(r.expected_calibration_error, p);
        assert_eq!(r.brier_score, 0.0625 + p.powi(2) + (p - 1.).powi(2));
        assert_eq!((r.roc_auc, r.average_precision), (None, None));
        Ok(())
    }

    #[test]
    fn invalid_exports_and_mixed_inputs_do_not_consume_rows() -> Result<()> {
        let mut raw = ClassificationScores::new(2)?;
        assert!(raw.push_probabilities(2, &[0., 1.]).is_err());
        assert!(raw.push_probabilities(0, &[1.]).is_err());
        assert!(raw.push_probabilities(0, &[0., 1., 0.]).is_err());
        for row in [
            [f32::NAN, 1.],
            [0., f32::INFINITY],
            [-1e-7, 1.],
            [0., 1.0000001],
            [0.5, 0.5000011],
            [0.5, 0.4999989],
        ] {
            assert!(raw.push_probabilities(0, &row).is_err());
        }
        raw.push_logits(0, &[1000.])?;
        assert!(raw.push_probabilities(1, &[0., 1.]).is_err());
        assert_eq!(raw.finish()?.metrics.score(), 1000.);

        let mut exported = ClassificationScores::new(2)?;
        assert!(exported.push_logits(0, &[]).is_err());
        exported.push_probabilities(0, &[0., 1.])?;
        assert!(exported.push_logits(1, &[0.]).is_err());
        let r = exported.finish()?;
        assert_eq!(r.metrics.rows(), 1);
        assert_eq!(r.metrics.score(), -1e-15_f64.ln());
        assert_eq!(r.average_precision, None);
        Ok(())
    }

    #[test]
    fn rare_positive_weight_survives_rounding_at_full_confidence() -> Result<()> {
        let mut scores = ClassificationScores::new(2)?;
        scores.push(0, 0, Values::Logits(&[-20.], 2.))?;
        let r = scores.finish()?;
        assert_eq!(r.confidence_bins[0].mean_confidence, 1.);
        assert_eq!(r.brier_score, (-40_f64).exp().powi(2));
        assert!(r.brier_score > 0.);
        Ok(())
    }

    #[cfg(not(feature = "torch"))]
    #[test]
    fn shared_review_keeps_distinct_means_when_both_adjusted_scores_underflow() -> Result<()> {
        let mut scores = ClassificationScores::new(2)?.with_review(&[50])?;
        scores.push(0, 0, Values::ScaledMean(&[1., 1e-100], 4.))?;
        scores.push(0, 1, Values::ScaledMean(&[1., 1e-90], 4.))?;
        let r = scores.finish()?;
        assert_eq!(r.roc_auc, Some(1.));
        assert_eq!(r.average_precision, Some(1.));
        assert_eq!(r.review.unwrap().budgets[0].min_positives, 1);
        assert_eq!(r.brier_score, 0.5);
        assert_eq!(r.metrics.score(), -1e-15_f64.ln() / 2.);
        Ok(())
    }

    #[test]
    fn binary_ties_extremes_and_confidence_bands() -> Result<()> {
        let mut report = ClassificationScores::new(2)?;
        for (label, z) in [(1, 0.), (0, -0.), (1, 1000.), (1, -1000.)] {
            report.push_logits(label, &[z])?;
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
        let mut report = ClassificationScores::new(3)?;
        report.push_logits(1, &[0., 0., 0.])?;
        report.push_logits(2, &[0., 0., 1000.])?;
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

    #[test]
    fn invalid_external_scores_do_not_poison_later_rows() -> Result<()> {
        assert!(ClassificationScores::new(1).is_err());
        assert!(ClassificationScores::new(257).is_err());
        assert!(ClassificationScores::new(256)?.finish().is_err());
        let mut binary = ClassificationScores::new(2)?;
        assert!(binary.push_logits(1, &[0., 1.]).is_err());
        assert!(binary.push_logits(0, &[f32::NAN]).is_err());
        binary.push_logits(1, &[1.])?;
        assert_eq!(binary.finish()?.metrics.rows(), 1);
        let mut report = ClassificationScores::new(3)?;
        assert!(report.push_logits(3, &[0.; 3]).is_err());
        assert!(report.push_logits(2, &[0.]).is_err());
        assert!(report.push_logits(2, &[0., f32::INFINITY, 0.]).is_err());
        report.push_logits(1, &[0., 2_f32.ln(), 0.])?;
        let result = report.finish()?;
        assert_eq!(result.confusion_matrix, [[0; 3], [0, 1, 0], [0; 3]]);
        assert!((result.metrics.score() - 2_f64.ln()).abs() < 1e-7);
        Ok(())
    }
}
