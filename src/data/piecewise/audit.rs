//! Check the range the deployed model can distinguish, without its training files.
use crate::data::{Dataset, Decoder, Profile, Rows};
use anyhow::{Result, ensure};
use serde::Serialize;
use std::path::Path;

/// Counts for one ramp-encoded numeric feature. Endpoints are in raw units.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RampColumn {
    pub name: String,
    /// Value channels after equal knots collapse, excluding the missing flag.
    pub width: usize,
    pub train_min: f64,
    pub train_max: f64,
    pub below_train_min: u64,
    pub above_train_max: u64,
    pub missing: u64,
}

/// Counts before clipping. A row can exceed the fitted range in several columns.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RampAudit {
    /// The digest covers the whole CSV, including unused columns.
    pub input: Dataset,
    /// Rows with at least one out-of-range number, counted once each.
    pub clipped_rows: u64,
    /// Total number of out-of-range cells across the selected numeric features.
    pub clipped_values: u64,
    /// Only ramp features, in model input order.
    pub columns: Vec<RampColumn>,
}

impl Profile {
    /// Scan a nonempty feature CSV once against the saved training knots.
    ///
    /// Requires at least one ramp and all model inputs, but no labels or group
    /// IDs. Missing numbers and exact endpoints do not count as clipped. For a
    /// constant feature, any other observed value is outside the fitted range.
    /// The scan never refits, expands rows or runs the network.
    ///
    /// ```no_run
    /// let model = tabrivet::artifact::inspect("best.safetensors".as_ref())?;
    /// let report = model.header.profile.audit_ramps("incoming.csv".as_ref())?;
    /// println!("{} of {} rows clipped", report.clipped_rows, report.input.rows);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn audit_ramps(&self, input: &Path) -> Result<RampAudit> {
        self.validate()?;
        ensure!(
            !self.piecewise_edges.is_empty(),
            "audit-ramps needs at least one ramp-encoded feature"
        );
        let mut columns: Vec<_> = self
            .piecewise_edges
            .iter()
            .map(|e| RampColumn {
                name: self.schema.features[e.feature].clone(),
                width: e.width(),
                train_min: e.edges[0],
                train_max: e.edges[e.edges.len() - 1],
                below_train_min: 0,
                above_train_max: 0,
                missing: 0,
            })
            .collect();
        let source = Decoder::open_strict(input, true)?;
        let mut rows = Rows::from_csv(source, &self.schema, false, None, None)?;
        let (mut clipped_rows, mut clipped_values) = (0, 0);
        while let Some(row) = rows.next()? {
            let before = clipped_values;
            for (entry, counts) in self.piecewise_edges.iter().zip(&mut columns) {
                let x = f64::from(row.values[entry.feature]);
                if x.is_nan() {
                    counts.missing += 1;
                } else if x < counts.train_min {
                    counts.below_train_min += 1;
                    clipped_values += 1;
                } else if x > counts.train_max {
                    counts.above_train_max += 1;
                    clipped_values += 1;
                }
            }
            clipped_rows += u64::from(clipped_values != before);
        }
        ensure!(rows.count > 0, "no data rows");
        Ok(RampAudit {
            input: rows.fingerprint()?,
            clipped_rows,
            clipped_values,
            columns,
        })
    }
}
