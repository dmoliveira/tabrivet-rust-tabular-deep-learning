//! Bounded next-event counts for a fixed catalog.
use crate::matrix::DenseMatrix;
use anyhow::{Context, Result, ensure};

/// A first-order transition table. Rows are current events, columns are
/// next events. Record only training pairs; never connect two visitors.
///
/// ```
/// use tabrivet::features::Transitions;
/// let mut table = Transitions::new(3)?;
/// for session in [[0, 1, 1], [1, 2, 1]] {
///     for pair in session.windows(2) {
///         table.observe(pair[0], pair[1])?;
///     }
/// }
/// assert_eq!(table.counts(1)?, [0, 1, 1]);
/// assert_eq!(table.totals(), [0, 3, 1]);
/// assert_eq!(table.probabilities()?.row(1)?, [0.2, 0.4, 0.4]);
/// # Ok::<(), anyhow::Error>(())
/// ```
#[derive(Debug, Clone)]
pub struct Transitions {
    counts: Vec<u64>,
    totals: Vec<u64>,
}

impl Transitions {
    /// Store 2–256 event types, with zero-based IDs. The square count
    /// buffer takes at most 512 KiB, independent of the number of pairs.
    pub fn new(states: usize) -> Result<Self> {
        ensure!((2..=256).contains(&states), "expected 2..256 event types");
        Ok(Self {
            counts: vec![0; states * states],
            totals: vec![0; states],
        })
    }

    /// Add a training pair. Repeats contribute to the diagonal.
    pub fn observe(&mut self, from: usize, to: usize) -> Result<()> {
        let n = self.totals.len();
        ensure!(from < n && to < n, "event ID out of bounds");
        self.totals[to] = self.totals[to]
            .checked_add(1)
            .context("next-event count overflow")?;
        self.counts[from * n + to] += 1;
        Ok(())
    }

    /// Raw next-event frequencies, ignoring the current event.
    pub fn totals(&self) -> &[u64] {
        &self.totals
    }

    /// Raw next-event frequencies after a particular event.
    pub fn counts(&self, from: usize) -> Result<&[u64]> {
        let n = self.totals.len();
        ensure!(from < n, "event ID out of bounds");
        Ok(&self.counts[from * n..][..n])
    }

    /// Add one pseudocount per possible next event and normalize each row.
    /// An unseen current event therefore gives a uniform distribution.
    pub fn probabilities(&self) -> Result<DenseMatrix> {
        let n = self.totals.len();
        let mut values = Vec::with_capacity(self.counts.len());
        for row in self.counts.chunks_exact(n) {
            let sum = n as f64 + row.iter().map(|&v| v as f64).sum::<f64>();
            values.extend(row.iter().map(|&v| ((v as f64 + 1.) / sum) as f32));
        }
        DenseMatrix::from_flat(n, values)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeats_empty_rows_and_invalid_pairs() -> Result<()> {
        for n in [0, 1, 257, usize::MAX] {
            assert!(Transitions::new(n).is_err());
        }
        let mut t = Transitions::new(4)?;
        for pair in [(3, 3), (3, 0), (1, 3), (3, 3)] {
            t.observe(pair.0, pair.1)?;
        }
        assert!(t.observe(4, 0).is_err());
        assert!(t.observe(0, 4).is_err());
        assert!(t.counts(usize::MAX).is_err());
        assert_eq!(t.totals(), [1, 0, 0, 3]);
        assert_eq!(t.counts(3)?, [1, 0, 0, 2]);
        let p = t.probabilities()?;
        assert_eq!(p.shape(), (4, 4));
        assert_eq!(p.row(2)?, [0.25; 4]);
        assert_eq!(p.row(3)?, [2. / 7., 1. / 7., 1. / 7., 3. / 7.]);
        for row in p.rows() {
            assert!((row.iter().sum::<f32>() - 1.).abs() < 1e-6);
        }
        Ok(())
    }
}
