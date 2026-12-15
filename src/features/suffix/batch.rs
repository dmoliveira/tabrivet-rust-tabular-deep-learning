use super::{SuffixModel, check_ids};
use crate::{Prediction, config::MAX_BATCH_BYTES, model};
use anyhow::{Result, ensure};
use rayon::prelude::*;

impl SuffixModel {
    /// Set a private CPU pool for batch operations. One thread (default)
    /// runs on the caller's thread. Valid range: 1–256.
    pub fn with_threads(mut self, threads: usize) -> Result<Self> {
        self.pool = model::pool(threads)?;
        Ok(self)
    }

    fn check_batch(&self, histories: &[impl AsRef<[u8]>], strength: u32) -> Result<()> {
        ensure!(strength > 0, "suffix strength must be positive");
        ensure!(
            (1..=65_536).contains(&histories.len())
                && histories.len() * self.states <= MAX_BATCH_BYTES / 8,
            "expected 1..=65536 histories and at most 64 MiB of probabilities"
        );
        for h in histories {
            check_ids(self.states, h.as_ref())?;
        }
        Ok(())
    }

    /// Score 1–65,536 histories in input order into a reusable row-major
    /// buffer of `histories.len() * states()` probabilities (up to 64 MiB).
    /// Histories may have different lengths. An error leaves `out` untouched.
    ///
    /// ```
    /// use tabrivet::features::SuffixBuilder;
    /// let mut train = SuffixBuilder::new(2, 3, 1024)?;
    /// train.observe(&[0, 1], 0)?;
    /// let model = train.finish()?.with_threads(2)?;
    /// let histories: [&[u8]; 2] = [&[], &[0, 1]];
    /// let mut p = [0.; 4];
    /// model.probabilities_batch_into(&histories, 2, &mut p)?;
    /// assert!(p[2] > p[0]); // A familiar history increases support for 0.
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn probabilities_batch_into(
        &self,
        histories: &[impl AsRef<[u8]> + Sync],
        strength: u32,
        out: &mut [f64],
    ) -> Result<()> {
        self.check_batch(histories, strength)?;
        ensure!(
            out.len() == histories.len() * self.states,
            "wrong probability buffer size"
        );
        let predict = |(i, row): (usize, &mut [f64])| {
            self.score(histories[i].as_ref(), strength, row);
        };
        if let Some(pool) = &self.pool {
            pool.install(|| {
                out.par_chunks_mut(self.states)
                    .enumerate()
                    .for_each(predict)
            });
        } else {
            out.chunks_mut(self.states).enumerate().for_each(predict);
        }
        Ok(())
    }

    /// Blend a classifier's predictions **in place**, with the same batch
    /// limits as [`Self::probabilities_batch_into`]. Align rows and class IDs
    /// first. The suffix model gets `weight` and the network gets `1 − weight`.
    /// Weight zero keeps the network's original decisions. For positive
    /// weights, ties prefer smaller class IDs. Invalid inputs do not change
    /// any predictions.
    ///
    /// ```no_run
    /// # use tabrivet::{Predictor, Row, features::SuffixModel};
    /// # fn classify(net: &Predictor, counts: &SuffixModel, rows: &[Row<'_>]) -> anyhow::Result<()> {
    /// let histories = [[2, 1, 2], [2, 0, 0]];
    /// let mut predictions = net.predict_mixed_batch(rows)?;
    /// counts.blend_batch(&histories, 100, 0.25, &mut predictions)?;
    /// # Ok(()) }
    /// ```
    pub fn blend_batch(
        &self,
        histories: &[impl AsRef<[u8]> + Sync],
        strength: u32,
        weight: f64,
        predictions: &mut [Prediction],
    ) -> Result<()> {
        ensure!(
            (0.0..=1.).contains(&weight),
            "expected suffix weight in [0, 1]"
        );
        ensure!(
            predictions.len() == histories.len(),
            "expected one prediction per history"
        );
        self.check_batch(histories, strength)?;
        for row in &*predictions {
            let Prediction::Classification {
                prediction,
                probabilities,
            } = row
            else {
                anyhow::bail!("expected classification predictions");
            };
            ensure!(
                *prediction < self.states
                    && probabilities.len() == self.states
                    && probabilities.iter().all(|p| (0.0..=1.).contains(p))
                    && (probabilities.iter().sum::<f64>() - 1.).abs() <= 1e-6,
                "expected one probability per event, summing to one"
            );
        }
        if weight == 0. {
            return Ok(());
        }
        let blend = |scratch: &mut [f64; 256], (i, row): (usize, &mut Prediction)| {
            let Prediction::Classification {
                prediction,
                probabilities,
            } = row
            else {
                unreachable!("classification validated above")
            };
            let p = &mut scratch[..self.states];
            self.score(histories[i].as_ref(), strength, p);
            let mut best = 0;
            for (j, &q) in p.iter().enumerate() {
                probabilities[j] = (1. - weight) * probabilities[j] + weight * q;
                if probabilities[j] > probabilities[best] {
                    best = j;
                }
            }
            *prediction = best;
        };
        if let Some(pool) = &self.pool {
            pool.install(|| {
                predictions
                    .par_iter_mut()
                    .enumerate()
                    .for_each_with([0.; 256], blend)
            });
        } else {
            let mut scratch = [0.; 256];
            for pair in predictions.iter_mut().enumerate() {
                blend(&mut scratch, pair);
            }
        }
        Ok(())
    }
}
