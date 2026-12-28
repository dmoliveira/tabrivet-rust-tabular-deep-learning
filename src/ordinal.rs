//! Optional conversion of ordered exceedance probabilities to class masses.
//! Each input is P(Y > level[i]). Use only when every threshold describes
//! the same outcome, with the same features and horizon. Ordering alone
//! cannot establish calibration or unbiasedness.
//!
//! ```
//! use tabrivet::ordinal::{Scale, Weighting};
//! let scale = Scale {
//!     exceedance_columns: vec!["p_gt0".into(), "p_gt1".into(), "p_gt3".into()],
//!     levels: vec![0., 1., 3., 7.],
//!     weighting: Weighting::Gaps,
//! };
//! let decoder = scale.bind(&["p_gt0", "p_gt1", "p_gt3"])?;
//! let row = decoder.decode(&[0.9, 0.2, 0.8])?;
//! assert_eq!(row.masses[2], 0.);
//! assert!((row.mean - 4.5).abs() < 1e-12);
//! # Ok::<(), anyhow::Error>(())
//! ```
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

/// Weights in the least-squares projection onto decreasing tails.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Weighting {
    /// Consecutive level differences. Preserves the original formal mean.
    Gaps,
    /// Each threshold counts once. This can change the mean on uneven scales.
    Equal,
}

/// Save this specification alongside the model. [`Self::bind`] checks it
/// against the actual score header before any rows are consumed.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Scale {
    /// Column i is the probability of strictly exceeding `levels[i]`.
    pub exceedance_columns: Vec<String>,
    /// All possible outcome values, smallest first. One more than the
    /// number of columns. The final value has no exceedance column.
    pub levels: Vec<f64>,
    pub weighting: Weighting,
}

/// A checked scale and column order. Decoding has no cross-row state.
#[derive(Debug)]
pub struct Decoder<'a> {
    scale: &'a Scale,
}

impl Scale {
    /// Reject missing, extra, repeated or reordered columns. Supply the
    /// header of the score matrix, including any `p_` prefixes.
    pub fn bind(&self, columns: &[&str]) -> Result<Decoder<'_>> {
        let n = columns.len();
        ensure!(
            n > 0 && self.levels.len() == n + 1,
            "expected one more level than thresholds"
        );
        ensure!(
            self.exceedance_columns == columns,
            "wrong exceedance columns or order"
        );
        let mut names = HashSet::new();
        for &name in columns {
            ensure!(
                !name.is_empty()
                    && name.trim() == name
                    && !name.contains(char::is_control)
                    && names.insert(name),
                "invalid or repeated exceedance column {name:?}"
            );
        }
        for pair in self.levels.windows(2) {
            let gap = pair[1] - pair[0];
            ensure!(
                gap.is_finite() && gap > 0.,
                "expected increasing levels with finite positive gaps"
            );
        }
        ensure!(
            (self.levels[n] - self.levels[0]).is_finite(),
            "level span overflow"
        );
        Ok(Decoder { scale: self })
    }
}

/// One row, in the same threshold and level order as the bound scale.
#[derive(Debug, PartialEq)]
pub struct Forecast<'a> {
    /// Independent probabilities, left untouched.
    pub raw: &'a [f64],
    /// Nonincreasing probabilities of exceeding each threshold.
    pub tails: Vec<f64>,
    /// Differences between successive elements of `[1, tails..., 0]`.
    pub masses: Vec<f64>,
    /// Expected outcome in the original units, using the repaired tails.
    pub mean: f64,
}

struct Block {
    start: usize,
    mean: f64,
}

impl Decoder<'_> {
    fn weight(&self, start: usize, end: usize) -> f64 {
        match self.scale.weighting {
            Weighting::Gaps => self.scale.levels[end] - self.scale.levels[start],
            Weighting::Equal => (end - start) as f64,
        }
    }

    /// Pool adjacent violations in linear time and space. Missing scores
    /// (short rows, NaN) and probabilities outside [0, 1] are errors.
    pub fn decode<'a>(&self, raw: &'a [f64]) -> Result<Forecast<'a>> {
        ensure!(
            raw.len() == self.scale.exceedance_columns.len(),
            "wrong score count"
        );
        let mut blocks: Vec<Block> = Vec::with_capacity(raw.len());
        for (i, &p) in raw.iter().enumerate() {
            ensure!(
                (0.0..=1.).contains(&p),
                "invalid probability at threshold {i}"
            );
            let mut right = Block { start: i, mean: p };
            while let Some(left) = blocks.last() {
                if left.mean >= right.mean {
                    break;
                }
                // Take the smaller share of the difference. Multiplying
                // scores by tiny gaps first can erase every score; adding
                // rounded gaps can overflow even with a finite total span.
                let a = self.weight(left.start, right.start);
                let b = self.weight(right.start, i + 1);
                let total = self.weight(left.start, i + 1);
                let diff = right.mean - left.mean;
                right.mean = if a >= b {
                    diff.mul_add(b / total, left.mean)
                } else {
                    (-diff).mul_add(a / total, right.mean)
                };
                right.start = left.start;
                blocks.pop();
            }
            blocks.push(right);
        }
        let mut tails = vec![0.; raw.len()];
        let mut end = raw.len();
        for block in blocks.into_iter().rev() {
            tails[block.start..end].fill(block.mean);
            end = block.start;
        }
        let masses = std::iter::once(1.)
            .chain(tails.iter().copied())
            .zip(tails.iter().copied().chain([0.]))
            .map(|(a, b)| a - b)
            .collect();
        let mean = expectation(&self.scale.levels, &tails);
        Ok(Forecast {
            raw,
            tails,
            masses,
            mean,
        })
    }

    /// Decode a batch in input order. Every row must be complete.
    pub fn decode_batch<'a>(&self, rows: &[&'a [f64]]) -> Result<Vec<Forecast<'a>>> {
        rows.iter().map(|row| self.decode(row)).collect()
    }
}

// Equivalent to level[0] + sum(gap[i] * tail[i]). Work back through
// conditional expectations to stay inside the support, even for subnormal
// gaps. Skip zero-mass classes exactly, including runs of identical tails.
fn expectation(levels: &[f64], tails: &[f64]) -> f64 {
    let mut mean = levels[tails.len()];
    for i in (0..tails.len()).rev() {
        let reach = if i == 0 { 1. } else { tails[i - 1] };
        let low = levels[i];
        if tails[i] == 0. {
            mean = low;
        } else if tails[i] < reach {
            mean = (mean - low).mul_add(tails[i] / reach, low).clamp(low, mean);
        }
    }
    mean
}
