//! Share the parameters and length transform. The two applications have
//! different inverse frequencies and different floating-point operation orders.
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

/// Count saturation and length normalization for [`crate::text::SearchMethod`]
/// and [`crate::matrix::CsrMatrix::bm25_neighbors`]. Checked at construction
/// of the index or graph. Defaults: `k1 = 1.2`, `b = 0.75`.
///
/// ```
/// use tabrivet::{features::Bm25Params, text::SearchMethod};
/// let params = Bm25Params { b: 0., ..Default::default() };
/// assert_eq!(SearchMethod::from(params), SearchMethod::Bm25 { k1: 1.2, b: 0. });
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Bm25Params {
    /// Finite and nonnegative. At zero, only presence matters.
    pub k1: f64,
    /// From zero (ignore length) through one (full normalization).
    pub b: f64,
}

impl Default for Bm25Params {
    fn default() -> Self {
        Self { k1: 1.2, b: 0.75 }
    }
}

impl Bm25Params {
    pub(crate) fn validate(self) -> Result<()> {
        ensure!(
            self.k1.is_finite() && self.k1 >= 0.,
            "expected finite k1 >= 0"
        );
        ensure!((0.0..=1.).contains(&self.b), "expected b in 0..=1");
        Ok(())
    }

    /// At least one positive count. The mean includes empty documents.
    pub(crate) fn normalize_lengths(self, lengths: &mut [f64]) {
        let mean = lengths.iter().sum::<f64>() / lengths.len() as f64;
        for len in lengths {
            *len = 1. - self.b + self.b * *len / mean;
        }
    }
}
