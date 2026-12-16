//! Checkpoint policy shared by fitting, recovery and offline previews.
use super::Training;
use anyhow::{Result, ensure};

/// A decision from a fixed validation curve. No model is created or loaded.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
pub struct StoppingPreview {
    /// One-based epoch selected for deployment.
    pub best_epoch: u32,
    /// Loss at `best_epoch`. A later loss may be lower by less than the margin.
    pub best_score: f64,
    /// Passes through training, including the wait after the selected epoch.
    pub completed_epochs: u32,
    /// Patience ran out, possibly on the last allowed epoch.
    pub early_stopped: bool,
}

/// The epoch cap is separate: a resume can extend it, but cannot reset patience.
#[derive(Clone, Copy)]
pub(crate) struct StoppingRule {
    pub min_delta: f64,
    pub patience: u32,
}

impl StoppingRule {
    pub fn validate(self, epochs: u32) -> Result<()> {
        ensure!(
            (1..=1_000_000).contains(&epochs),
            "epochs must be 1..1000000"
        );
        ensure!(
            self.min_delta.is_finite() && self.min_delta >= 0.,
            "min_delta must be finite and nonnegative"
        );
        Ok(())
    }

    pub fn improves(self, candidate: f64, selected: f64) -> bool {
        candidate < selected - self.min_delta
    }

    pub fn exhausted(self, stale: u32) -> bool {
        self.patience > 0 && stale >= self.patience
    }
}

impl StoppingPreview {
    pub(crate) const EMPTY: Self = Self {
        best_epoch: 0,
        best_score: f64::INFINITY,
        completed_epochs: 0,
        early_stopped: false,
    };

    /// Advance one validated loss. The caller controls the epoch cap.
    pub(crate) fn observe(&mut self, rule: StoppingRule, score: f64) -> bool {
        self.completed_epochs += 1;
        let improved = rule.improves(score, self.best_score);
        if improved {
            self.best_epoch = self.completed_epochs;
            self.best_score = score;
        }
        self.early_stopped = rule.exhausted(self.completed_epochs - self.best_epoch);
        improved
    }
}

impl Training {
    pub(crate) fn stopping_rule(&self) -> StoppingRule {
        StoppingRule {
            min_delta: self.min_delta,
            patience: self.patience,
        }
    }

    pub(super) fn validate_stopping(&self) -> Result<()> {
        self.stopping_rule().validate(self.epochs)
    }

    /// Replay `epochs`, `patience` and `min_delta` without retraining.
    ///
    /// Pass one finite, nonnegative **loss** per epoch, starting at epoch one,
    /// in order. For recorded metrics use `history.iter().map(Metrics::score)`
    /// (ranking uses **1 − NDCG@10**, not NDCG). Keep the data, seed and
    /// optimization settings fixed. A run with no margin and patience disabled
    /// provides the whole curve for trying shorter runs.
    ///
    /// Reads only through the stopping point and uses constant extra space.
    /// Returns an error if the history ends before a decision can be made.
    /// This estimates neither held-out quality nor runtime. To compare
    /// several rules on one saved run use [`crate::StoppingGrid`].
    ///
    /// ```
    /// use tabrivet::config::Training;
    /// let mut plan = Training { epochs: 5, patience: 2, ..Default::default() };
    /// let rmse = [5.0, 4.5, 4.0, 3.5, 3.0];
    /// assert_eq!(plan.preview_stopping(rmse)?.best_epoch, 5);
    /// plan.min_delta = 1.0;
    /// let pick = plan.preview_stopping(rmse)?;
    /// // The gain at epoch 3 equals the margin. It does not reset patience.
    /// assert_eq!((pick.best_epoch, pick.completed_epochs), (1, 3));
    /// assert!(pick.early_stopped);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn preview_stopping(
        &self,
        losses: impl IntoIterator<Item = f64>,
    ) -> Result<StoppingPreview> {
        self.validate_stopping()?;
        let mut losses = losses.into_iter();
        let rule = self.stopping_rule();
        let mut preview = StoppingPreview::EMPTY;
        for completed_epochs in 1..=self.epochs {
            let Some(score) = losses.next() else {
                anyhow::bail!("missing validation loss for epoch {completed_epochs}");
            };
            ensure!(
                score.is_finite() && score >= 0.,
                "invalid validation loss at epoch {completed_epochs}"
            );
            preview.observe(rule, score);
            if preview.early_stopped || completed_epochs == self.epochs {
                return Ok(preview);
            }
        }
        unreachable!("validated positive epoch limit")
    }
}

#[cfg(test)]
#[test]
fn preview_never_extrapolates_or_reads_past_a_decision() -> Result<()> {
    let mut plan = Training {
        epochs: 5,
        patience: 2,
        min_delta: 0.5,
        ..Default::default()
    };
    let mut scores = [3., 2.75, 2.25, 2., 1.75, f64::NAN].into_iter();
    let pick = plan.preview_stopping(&mut scores)?;
    assert_eq!((pick.best_epoch, pick.best_score), (3, 2.25));
    assert!(pick.early_stopped && pick.completed_epochs == 5);
    assert!(scores.next().unwrap().is_nan());
    let mut truncated = [3., 3., 3., 1.].into_iter();
    assert_eq!(plan.preview_stopping(&mut truncated)?.completed_epochs, 3);
    assert_eq!(truncated.next(), Some(1.));
    plan.patience = 0;
    assert!(plan.preview_stopping([3., 3., 3.]).is_err());
    for invalid in [f64::NAN, f64::INFINITY, -0.01] {
        assert!(plan.preview_stopping([3., invalid, 3., 3., 3.]).is_err());
    }
    let capped = plan.preview_stopping([3., 3., 3., 2.5, 2.])?;
    assert!(!capped.early_stopped);
    assert_eq!(capped.best_epoch, 5);
    Ok(())
}
