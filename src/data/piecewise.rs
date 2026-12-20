//! The fitted layout is shared by CSV, packed training, raw SDK and CSR rows.
mod audit;
pub(super) mod fit;
pub use audit::{RampAudit, RampColumn};

use super::{Profile, Scale};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::ops::Range;

/// Distinct training quantiles for one numeric input, in increasing order.
/// The raw values are float32; interpolation and the saved knots use float64.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PiecewiseEdges {
    /// Zero-based position in [`crate::Schema::features`].
    pub feature: usize,
    /// Includes training minimum and maximum. One entry means a constant.
    pub edges: Vec<f64>,
}

impl PiecewiseEdges {
    /// Number of fitted value channels, excluding the missing flag.
    pub fn width(&self) -> usize {
        self.edges.len().saturating_sub(1).max(1)
    }
}

/// Where a raw number lands in a fitted row. Positions are zero-based.
#[derive(Debug, Clone)]
pub struct NumericInput<'a> {
    pub name: &'a str,
    /// One standardized value or the entire range of clipped linear ramps.
    pub values: Range<usize>,
    /// A separate channel set to one only when this number is missing.
    pub missing: usize,
    /// Training knots, or `None` for standardization.
    pub edges: Option<&'a [f64]>,
    /// Raw training moments. Used for encoding only when `edges` is `None`.
    pub scale: Scale,
}

impl NumericInput<'_> {
    // Inputs have already been checked for finiteness by the CSV or SDK.
    fn channel(&self, i: usize, x: f32) -> f32 {
        let Some(edges) = self.edges else {
            return self.scale.normalize(x);
        };
        if edges.len() == 1 {
            return 0.;
        }
        let (x, left, right) = (f64::from(x), edges[i], edges[i + 1]);
        if x <= left {
            0.
        } else if x >= right {
            1.
        } else {
            ((x - left) / (right - left)) as f32
        }
    }
}

impl Profile {
    pub(super) fn validate_edges(&self) -> Result<()> {
        let requested = &self.schema.piecewise_bins;
        ensure!(
            self.piecewise_edges.len() == requested.len(),
            "mismatched piecewise feature count"
        );
        let mut previous = None;
        for entry in &self.piecewise_edges {
            let i = entry.feature;
            let bins = self
                .schema
                .features
                .get(i)
                .and_then(|name| requested.get(name));
            ensure!(
                previous.is_none_or(|p| p < i)
                    && bins.is_some_and(|&b| (1..=b + 1).contains(&entry.edges.len()))
                    && entry.edges.iter().all(|x| x.abs() <= f64::from(f32::MAX))
                    && entry.edges.windows(2).all(|pair| pair[0] < pair[1]),
                "invalid piecewise edges for numeric input {i}"
            );
            previous = Some(i);
        }
        Ok(())
    }

    pub(crate) fn value_width(&self) -> usize {
        self.columns.len()
            + self
                .piecewise_edges
                .iter()
                .map(|e| e.width() - 1)
                .sum::<usize>()
    }

    /// Total numeric channels, including one flag per source. Also the
    /// starting index of the first categorical block, if any.
    pub fn numeric_width(&self) -> usize {
        self.value_width() + self.columns.len()
    }

    /// Walk the fitted value spans and missing flags in raw feature order.
    /// Equal training quantiles collapse, so use these positions rather than
    /// the requested interval counts to interpret an encoded matrix.
    ///
    /// ```
    /// let mut c = tabrivet::Config::load("examples/airfoil/raw.yaml".as_ref())?;
    /// c.schema.piecewise_bins.insert("frequency_hz".into(), 5);
    /// let p = tabrivet::data::inspect(&c)?.profile;
    /// let frequency = p.numeric_inputs().next().unwrap();
    /// assert_eq!(frequency.values, 0..5);
    /// assert_eq!(frequency.missing, 9); // five ramps + four other numbers
    /// assert_eq!(p.inputs(), 14);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn numeric_inputs(&self) -> impl ExactSizeIterator<Item = NumericInput<'_>> {
        let flags = self.value_width();
        let mut next = 0;
        let mut fitted = self.piecewise_edges.iter().peekable();
        self.schema
            .features
            .iter()
            .zip(&self.columns)
            .enumerate()
            .map(move |(i, (name, &scale))| {
                let knots = fitted.next_if(|k| k.feature == i);
                let start = next;
                next += knots.map_or(1, PiecewiseEdges::width);
                NumericInput {
                    name,
                    values: start..next,
                    missing: flags + i,
                    edges: knots.map(|k| k.edges.as_slice()),
                    scale,
                }
            })
    }

    /// Stream in ascending channel order without a dense staging row.
    pub(crate) fn expanded_values(
        &self,
        raw: impl Iterator<Item = Option<f32>>,
    ) -> impl Iterator<Item = Result<f32>> {
        self.numeric_inputs().zip(raw).flat_map(|(input, x)| {
            (0..input.values.len()).map(move |i| {
                let value = x.map_or(0., |v| input.channel(i, v));
                ensure!(value.is_finite(), "feature overflow after normalization");
                Ok(value)
            })
        })
    }
}
