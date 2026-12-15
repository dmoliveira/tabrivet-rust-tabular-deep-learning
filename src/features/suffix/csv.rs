use super::{MAX_ORDER, SuffixBuilder, SuffixModel};
use crate::{
    Schema,
    data::{Dataset, events},
};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Training identity and ordered event columns saved by [`SuffixModel::fit_csv`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SuffixSource {
    /// Only the categorical history columns and classification target are used.
    pub schema: Schema,
    /// Fingerprint of the training file, including unused columns and header.
    pub training: Dataset,
}

impl SuffixSource {
    pub(super) fn validate(&self, states: usize, order: usize, total: u64) -> Result<()> {
        self.schema.validate()?;
        let sha = &self.training.sha256;
        ensure!(
            self.schema.task.is_classification()
                && self.schema.classes.unwrap_or(2) == states
                && self.schema.features.is_empty()
                && self.schema.hash_buckets.is_empty()
                && self.schema.min_frequency.is_none()
                && (order..=MAX_ORDER).contains(&self.schema.categorical.len())
                && self.training.rows == total
                && self.training.groups.is_none()
                && sha.len() == 64
                && sha
                    .bytes()
                    .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()),
            "invalid suffix training metadata"
        );
        Ok(())
    }
}

impl SuffixModel {
    /// Fit on one target per labeled training row. All 1–16 categorical
    /// columns must be event IDs, oldest first in schema order. Use the
    /// same zero-based IDs for events and target classes. Numeric features
    /// and category hashing or pooling only apply to the neural network. To learn
    /// from variable-length histories, use [`SuffixBuilder`] directly.
    ///
    /// ```no_run
    /// use tabrivet::{Config, features::SuffixModel};
    /// let config = Config::load("examples/msnbc/next.yaml".as_ref())?;
    /// let history = SuffixModel::fit_csv(&config.data.train, &config.schema, 5, 1 << 20)?;
    /// let suggestions = history.top_k(&[12, 6, 12, 3, 6], 100, 3)?;
    /// history.save("history.safetensors".as_ref())?;
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn fit_csv(input: &Path, schema: &Schema, order: usize, max_bytes: usize) -> Result<Self> {
        schema.validate()?;
        let width = schema.categorical.len();
        ensure!(
            schema.task.is_classification() && (1..=MAX_ORDER).contains(&width) && order <= width,
            "expected a classifier with 1..={MAX_ORDER} ordered categorical columns and order <= their count"
        );
        let mut schema = schema.clone();
        schema.features.clear();
        schema.piecewise_bins.clear();
        schema.hash_buckets.clear();
        schema.min_frequency = None;
        let mut builder = SuffixBuilder::new(schema.classes.unwrap_or(2), order, max_bytes)?;
        let training = events::fit(input, &schema, &mut builder)?;
        let mut model = builder.finish()?;
        model.source = Some(SuffixSource { schema, training });
        Ok(model)
    }

    /// Column order and training digest for a CSV fit. `None` for counts
    /// built directly from event slices.
    pub fn source(&self) -> Option<&SuffixSource> {
        self.source.as_ref()
    }
}
