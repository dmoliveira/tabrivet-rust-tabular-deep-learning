//! A numeric validation reference is independent of the masked training cells.
use super::*;
use crate::{WeightedScores, ordinal};

/// Select by RMSE of an ordinal mean instead of a primary binary metric.
/// `scale` must name every `p_<target>` in prediction order.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DecodedRmse {
    /// A column used only on the validation split. Empty, NA and null skip a row.
    pub reference: String,
    pub scale: ordinal::Scale,
}

impl DecodedRmse {
    /// Read a bounded YAML or TOML specification. Binding to the model happens
    /// before fitting or scoring.
    pub fn load(path: &Path) -> Result<Self> {
        Ok(config::read_recipe::<Self>(path)?.0)
    }

    pub(super) fn bind(&self, targets: &[Target]) -> Result<ordinal::Decoder<'_>> {
        let names: Vec<_> = score_names(targets).collect();
        self.scale
            .bind(&names.iter().map(String::as_str).collect::<Vec<_>>())
    }

    pub(super) fn validate(
        &self,
        schema: &Schema,
        targets: &[Target],
        weight: Option<&str>,
        metric: SelectionMetric,
    ) -> Result<()> {
        ensure!(
            metric == SelectionMetric::TaskDefault,
            "decoded RMSE cannot be combined with primary ROC AUC selection"
        );
        // Every threshold contributes to the mean. A disabled head would
        // contribute predictions from an untrained output layer.
        ensure!(
            targets.iter().all(|t| t.weight > 0.),
            "decoded RMSE requires positive training weight for every threshold"
        );
        self.bind(targets)?;
        Schema::validate_name(&self.reference)?;
        let name = &self.reference;
        ensure!(
            !schema.features.contains(name)
                && !schema.categorical.contains(name)
                && !targets
                    .iter()
                    .any(|t| &t.name == name || t.mask.as_ref() == Some(name))
                && !self.scale.exceedance_columns.contains(name)
                && weight != Some(name.as_str()),
            "decoded RMSE reference {name} must be a separate validation-only column"
        );
        Ok(())
    }
}

/// One vote per finite validation reference, regardless of head masks or
/// training weights. `missing` counts rows omitted from this metric only.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DecodedScore {
    pub observed: u64,
    pub missing: u64,
    pub rmse: f64,
}

pub(super) struct Accumulator<'a> {
    decoder: ordinal::Decoder<'a>,
    scores: WeightedScores,
    missing: u64,
}

impl<'a> Accumulator<'a> {
    pub(super) fn new(spec: &'a DecodedRmse, targets: &[Target]) -> Result<Self> {
        Ok(Self {
            decoder: spec.bind(targets)?,
            scores: WeightedScores::regression(),
            missing: 0,
        })
    }

    pub(super) fn push(&mut self, reference: Option<f64>, probabilities: &[f64]) -> Result<()> {
        if let Some(y) = reference {
            self.scores
                .push(y, self.decoder.decode(probabilities)?.mean, 1.)?;
        } else {
            self.missing += 1;
        }
        Ok(())
    }

    pub(super) fn finish(self) -> Result<DecodedScore> {
        let scores = self
            .scores
            .finish()
            .context("cannot compute decoded RMSE; check reference coverage")?;
        Ok(DecodedScore {
            observed: scores.positive_rows,
            missing: self.missing,
            rmse: scores.metrics.score(),
        })
    }
}
