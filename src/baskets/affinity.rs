//! Optional time-weighted rows aligned with ordinary, unweighted history.
use super::{CsrBuilder, CsrMatrix, PurchaseLog, Snapshot};
use anyhow::{Result, ensure};

impl PurchaseLog {
    /// Return the usual [`Self::before`] snapshot and a second shopper ×
    /// item matrix that gives recent purchases more weight. Each distinct
    /// purchase day `d < cutoff` contributes `2^(-(cutoff - d) / half_life_days)`.
    /// For example, with a two-day half-life, days 6 and 8 contribute
    /// `0.25 + 0.5` at day 10. The half-life must be positive.
    ///
    /// `max_bytes` bounds only the extra logical CSR output, as in
    /// [`Self::before_with_affinity`]. Very old purchases can round to zero.
    /// Use [`Snapshot::history`] for seen-item exclusions and discovery.
    ///
    /// ```
    /// use tabrivet::{baskets::PurchaseLog, matrix::DenseMatrix};
    /// let items = DenseMatrix::from_flat(1, vec![1.; 3])?;
    /// let log = PurchaseLog::new(items, [(6, 7, 0), (8, 7, 0), (4, 7, 1), (10, 7, 2)])?;
    /// let (past, recent) = log.before_with_decay(10, 2, 1024)?;
    /// assert_eq!(past.history().row(0)?, [(0, 2.), (1, 1.)]);
    /// assert_eq!(recent.row(0)?, [(0, 0.75), (1, 0.125)]);
    /// let graph = past.history().peer_votes(2, 1024)?;
    /// let pool = past.history().mul_sparse_add_top_k(&graph, &recent, 1., 2, 1024)?;
    /// assert_eq!(pool.ranked_columns().next().unwrap(), [1, 0]);
    /// let labels = log.labels_until(&past, 11)?;
    /// assert_eq!(labels.row(0)?, [(2, 1.)]);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn before_with_decay(
        &self,
        cutoff: u32,
        half_life_days: u32,
        max_bytes: usize,
    ) -> Result<(Snapshot<'_>, CsrMatrix)> {
        ensure!(half_life_days > 0, "expected a positive half-life in days");
        let half_life = f64::from(half_life_days);
        self.before_with_affinity(cutoff, max_bytes, |age| {
            (-f64::from(age) / half_life).exp2()
        })
    }

    /// Supply a custom purchase-day weight as a function of **age in days**.
    /// For each shopper and item, sum the finite, nonnegative weights of
    /// distinct days strictly before `cutoff`, oldest first. Round the `f64`
    /// sum to `f32` once, rejecting overflow and dropping rounded zeros.
    ///
    /// The snapshot and the extra CSR share shopper and catalog order,
    /// even when an entire weighted row is empty. `max_bytes` covers that
    /// CSR's row offsets and entries, separate from the snapshot, per-item
    /// scratch and spare capacity. See [`CsrBuilder`].
    ///
    /// ```
    /// use tabrivet::{baskets::PurchaseLog, matrix::DenseMatrix};
    /// let items = DenseMatrix::from_flat(1, vec![1.; 2])?;
    /// let log = PurchaseLog::new(items, [(1, 7, 0), (30, 8, 1), (60, 7, 1)])?;
    /// // Count only the preceding 30 days, keeping all earlier shoppers.
    /// let (past, month) = log.before_with_affinity(60, 256, |age| f64::from(age <= 30))?;
    /// assert_eq!(past.shoppers(), [7, 8]);
    /// assert!(month.row(0)?.is_empty());
    /// assert_eq!(month.row(1)?, [(1, 1.)]);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn before_with_affinity(
        &self,
        cutoff: u32,
        max_bytes: usize,
        mut weight: impl FnMut(u32) -> f64,
    ) -> Result<(Snapshot<'_>, CsrMatrix)> {
        let width = self.items.shape().0;
        let mut affinity = CsrBuilder::new(width, max_bytes)?;
        // Reuse each item's days across shoppers. A custom FnMut must see
        // the same shopper, item, day order even with interleaved purchases.
        let mut days = vec![Vec::new(); width];
        let snapshot = self.snapshot(cutoff, |seen, past| {
            for &(day, item) in past {
                days[item as usize].push(day);
            }
            affinity.try_push_row(seen.iter().map(|item| {
                let mut sum = 0.;
                for day in days[item].drain(..) {
                    let value = weight(cutoff - day);
                    ensure!(
                        value.is_finite() && value >= 0.,
                        "expected a finite nonnegative purchase weight"
                    );
                    sum += value;
                }
                Ok((item, sum as f32))
            }))
        })?;
        Ok((snapshot, affinity.finish()?))
    }
}

#[cfg(test)]
mod tests;
