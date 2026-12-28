use super::*;
#[cfg(test)]
mod tests;

/// Why the last completed epoch did not replace the selected model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Rejection {
    Worse,
    Tie,
    /// A decrease no larger than `min_delta` in the original units.
    InsufficientDecrease,
}

/// `best_score` in the enclosing report is the selected RMSE. Coverage
/// is identical across epochs because the validation fingerprint is fixed.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DecodedSelection {
    pub decoded_rmse: DecodedRmse,
    /// None before the first complete epoch.
    pub last: Option<DecodedScore>,
    /// None when the last epoch won or no validation has finished.
    pub rejection: Option<Rejection>,
}

// Keep ordinary reports and Rust recipe literals unchanged. Only the new
// entry points return a structured selection_metric with scale and coverage.
pub(super) trait Monitor {
    type Summary;
    fn spec(&self) -> Option<&DecodedRmse>;
    fn summary(&self, last: Option<DecodedScore>, stopping: StoppingPreview) -> Self::Summary;
}

impl Monitor for SelectionMetric {
    type Summary = Self;
    fn spec(&self) -> Option<&DecodedRmse> {
        None
    }
    fn summary(&self, _: Option<DecodedScore>, _: StoppingPreview) -> Self {
        *self
    }
}

impl Monitor for DecodedRmse {
    type Summary = DecodedSelection;
    fn spec(&self) -> Option<&DecodedRmse> {
        Some(self)
    }
    fn summary(&self, last: Option<DecodedScore>, stopping: StoppingPreview) -> DecodedSelection {
        let rejection = last
            .filter(|_| stopping.best_epoch != stopping.completed_epochs)
            .map(|s| {
                if s.rmse > stopping.best_score {
                    Rejection::Worse
                } else if s.rmse == stopping.best_score {
                    Rejection::Tie
                } else {
                    Rejection::InsufficientDecrease
                }
            });
        DecodedSelection {
            decoded_rmse: self.clone(),
            last,
            rejection,
        }
    }
}

impl DecodedRmse {
    /// Fit with an independent numeric stopping reference. The binary
    /// training losses and prediction columns stay unchanged.
    pub fn train(&self, recipe: &Recipe, output: &Path) -> Result<Report<DecodedSelection>> {
        train_with(recipe, output, self)
    }

    /// Start or resume a fit with the same scale, reference and output order.
    pub fn train_run(
        &self,
        recipe: &Recipe,
        dir: &Path,
        options: recovery::RunOptions<'_>,
    ) -> Result<recovery::RunReport<DecodedSelection>> {
        recovery::train_with(recipe, dir, options, self)
    }
}

impl Validation {
    pub(super) fn loss(&self, primary: usize, metric: SelectionMetric) -> Result<f64> {
        match self.decoded {
            Some(score) => Ok(score.rmse),
            None => selection(&self.heads, primary, metric),
        }
    }

    pub(super) fn observe(
        &self,
        stopping: &mut StoppingPreview,
        settings: &config::Training,
        primary: usize,
    ) -> Result<bool> {
        let loss = self.loss(primary, settings.selection_metric)?;
        Ok(stopping.observe(settings.stopping_rule(), loss))
    }
}
