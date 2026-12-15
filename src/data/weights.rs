//! CSV weight validation and training statistics. Preprocessing sees every physical row.
use super::Schema;
use anyhow::{Result, ensure};
use serde::Serialize;

pub(crate) fn parse(text: &str, row: u64, column: &str) -> Result<f64> {
    let w = text.parse::<f64>().unwrap_or(f64::NAN);
    // A nonzero significand can underflow even in f64. Never turn a typo
    // such as 1e-400 into a silently skipped batch. Ignore exponent digits.
    let zero = w == 0.
        && !text
            .bytes()
            .take_while(|b| !matches!(b, b'e' | b'E'))
            .any(|b| matches!(b, b'1'..=b'9'));
    ensure!(
        zero || (1e-6..=1e6).contains(&w),
        "data row {row}: expected weight 0 or [1e-6, 1e6] in {column}"
    );
    Ok(w)
}

/// Distribution of the training CSV weights, before class weighting or
/// batch normalization. Zero-weight rows still count in fitted transforms.
#[derive(Debug, Clone, Serialize)]
pub struct RowWeights {
    pub column: String,
    pub positive_rows: u64,
    pub zero_rows: u64,
    pub min_positive: f32,
    pub max: f32,
    pub sum: f64,
    /// Kish effective sample size: `(sum w)² / sum(w²)`. This describes
    /// concentration across the CSV, not the number of optimizer updates.
    pub effective_rows: f64,
    /// Rows with positive weight by original class ID, for classification.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub positive_by_class: Option<Vec<u64>>,
}

pub(super) struct Scan {
    summary: RowWeights,
    squares: f64,
}

impl Scan {
    pub fn new(column: &str, schema: &Schema) -> Self {
        Self {
            summary: RowWeights {
                column: column.into(),
                positive_rows: 0,
                zero_rows: 0,
                min_positive: f32::INFINITY,
                max: 0.,
                sum: 0.,
                effective_rows: 0.,
                positive_by_class: schema
                    .task
                    .is_classification()
                    .then(|| vec![0; schema.classes.unwrap_or(2)]),
            },
            squares: 0.,
        }
    }

    pub fn observe(&mut self, w: f32, label: f32) {
        let s = &mut self.summary;
        if w == 0. {
            s.zero_rows += 1;
            return;
        }
        s.positive_rows += 1;
        if let Some(counts) = &mut s.positive_by_class {
            counts[label as usize] += 1;
        }
        s.min_positive = s.min_positive.min(w);
        s.max = s.max.max(w);
        s.sum += f64::from(w);
        self.squares += f64::from(w).powi(2);
    }

    pub fn finish(self) -> Result<RowWeights> {
        let mut s = self.summary;
        ensure!(
            s.positive_rows > 0,
            "training weight_column {} needs at least one positive weight",
            s.column
        );
        s.effective_rows = s.sum.powi(2) / self.squares;
        Ok(s)
    }
}
