use super::{ClassificationReport, Values, curves::ClassScores, values::Multiclass};
use anyhow::{Result, ensure};
use serde::Serialize;

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ClassCurve {
    pub class: usize,
    pub positives: u64,
    pub negatives: u64,
    pub roc_auc: Option<f64>,
    pub average_precision: Option<f64>,
}

/// Equal-class and positive-support-weighted means over defined columns.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CurveMean {
    pub defined_classes: usize,
    pub support: u64,
    pub macro_mean: Option<f64>,
    pub weighted_mean: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct OneVsRest {
    pub classes: Vec<ClassCurve>,
    pub roc_auc: CurveMean,
    pub average_precision: CurveMean,
}

pub(super) struct Tracker<const N: usize = 524288> {
    classes: Vec<usize>,
    strict: bool,
    scores: ClassScores<N>,
}

impl<const N: usize> Tracker<N> {
    pub fn new(n: usize, classes: &[usize], strict: bool) -> Result<Self> {
        ensure!(
            n > 2 && !classes.is_empty() && classes.len() <= n,
            "expected multiclass columns"
        );
        for (i, &c) in classes.iter().enumerate() {
            ensure!(
                c < n && !classes[..i].contains(&c),
                "invalid or repeated class ID"
            );
        }
        Ok(Self {
            classes: classes.to_vec(),
            strict,
            scores: ClassScores::default(),
        })
    }

    pub fn push(&mut self, actual: usize, values: Values<'_>, row: &Multiclass<'_>) -> Result<()> {
        // For logits rank by decreasing log probability. Summing the
        // non-winners separately keeps near-certain winners distinguishable.
        let log_normalizer = if matches!(values, Values::Logits(..)) {
            row.weights
                .iter()
                .enumerate()
                .filter(|(i, _)| *i != row.best)
                .map(|(_, w)| w)
                .sum::<f64>()
                .ln_1p()
        } else {
            0.
        };
        for (i, &class) in self.classes.iter().enumerate() {
            let order = if let Values::Logits(z, scale) = values {
                let loss = (f64::from(z[row.best]) - f64::from(z[class])) * scale + log_normalizer;
                !loss.to_bits()
            } else {
                row.weights[class].abs().to_bits()
            };
            self.scores.push_class(i, order, class == actual)?;
        }
        Ok(())
    }

    pub fn finish(self, report: &ClassificationReport) -> Result<OneVsRest> {
        let mut classes = Vec::new();
        for (curve, class) in self
            .scores
            .by_class(self.classes.len())?
            .into_iter()
            .zip(self.classes)
        {
            let (roc_auc, average_precision) = curve.finish();
            ensure!(
                !self.strict || roc_auc.is_some(),
                "undefined ROC AUC for class {class}: need positive and negative observations"
            );
            let positives = report.per_class[class].support;
            classes.push(ClassCurve {
                class,
                positives,
                negatives: report.metrics.rows() - positives,
                roc_auc,
                average_precision,
            });
        }
        let mean = |get: fn(&ClassCurve) -> Option<f64>| {
            let (mut defined_classes, mut support, mut sum, mut weighted) = (0, 0, 0., 0.);
            for c in &classes {
                if let Some(value) = get(c) {
                    defined_classes += 1;
                    support += c.positives;
                    sum += value;
                    weighted += c.positives as f64 * value;
                }
            }
            CurveMean {
                defined_classes,
                support,
                macro_mean: (defined_classes > 0).then(|| sum / defined_classes as f64),
                weighted_mean: (support > 0).then(|| weighted / support as f64),
            }
        };
        Ok(OneVsRest {
            roc_auc: mean(|c| c.roc_auc),
            average_precision: mean(|c| c.average_precision),
            classes,
        })
    }
}

#[test]
fn ties_span_spilled_runs() -> Result<()> {
    use super::ClassificationScores;
    let mut tiny = Tracker::<3>::new(3, &[2, 0, 1], true)?;
    let mut ordinary = ClassificationScores::new(3)?.with_one_vs_rest(&[2, 0, 1], true)?;
    for i in 0..32 {
        let p = [0.25, 0.25, 0.5];
        let values = Values::Probabilities64(&p, None);
        tiny.push(i % 3, values, &values.multiclass(i % 3, &mut vec![]))?;
        ordinary.push_probabilities_f64(i % 3, &p)?;
    }
    let r = ordinary.finish()?;
    assert_eq!(&tiny.finish(&r)?, r.one_vs_rest.as_ref().unwrap());
    Ok(())
}
