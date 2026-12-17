//! Multiply a borrowed row on the left by a resident CSR matrix on the right.
use super::{Cell, CsrMatrix, normalize_profile, validate_row};
use anyhow::{Context, Result, ensure};

/// Reusable scratch for one sparse row product, with optional L2 normalization.
/// Create with [`CsrMatrix::product_session`]. Results borrow this caller's
/// buffer until its next mutable use. The right-hand matrix can be shared.
pub struct ProductSession<'a> {
    rhs: &'a CsrMatrix,
    entries: Vec<Cell>,
}

impl CsrMatrix {
    /// Logical budget for [`Self::product_session`]: one eight-byte
    /// `(column, value)` slot per output column, including empty columns.
    pub fn product_session_bytes(&self) -> Result<usize> {
        self.width
            .checked_mul(size_of::<Cell>())
            .filter(|&n| n <= isize::MAX as usize)
            .context("sparse product session size overflow")
    }

    /// Reserve one caller's workspace for `input × self`. Check `max_bytes`
    /// before allocating. Successful calls reuse the same buffer, including
    /// the first call. Each nonempty input requires a scan of the output
    /// width. Prefer [`Self::mul_sparse`] for extremely wide sparse outputs.
    ///
    /// ```
    /// use tabrivet::matrix::CsrMatrix;
    /// let items = CsrMatrix::from_sorted_rows(4, [[(2, 3.)], [(3, 8.)]])?;
    /// let mut product = items.product_session(32)?;
    /// let visits = [(0, 2.), (1, 1.)];
    /// assert_eq!(product.row(&visits)?, [(2, 6.), (3, 8.)]);
    /// assert_eq!(product.normalized_row(&visits)?, [(2, 0.6), (3, 0.8)]);
    /// assert!(product.normalized_row(&[])?.is_empty());
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn product_session(&self, max_bytes: usize) -> Result<ProductSession<'_>> {
        let bytes = self.product_session_bytes()?;
        ensure!(
            bytes <= max_bytes,
            "sparse product session needs {bytes} bytes, budget is {max_bytes}"
        );
        let mut entries = Vec::new();
        entries.try_reserve_exact(self.width)?;
        Ok(ProductSession { rhs: self, entries })
    }
}

impl ProductSession<'_> {
    /// Retained heap capacity in bytes. Excludes the shared matrix,
    /// input row, stack and allocator overhead.
    pub fn buffer_bytes(&self) -> usize {
        self.entries.capacity() * size_of::<Cell>()
    }

    /// Return every nonzero entry of `input × matrix` in column order.
    /// Input IDs select matrix rows and must be unique, increasing and in
    /// range. Weights must be finite and nonzero; negative weights are valid.
    /// Uses the same ordered f32 arithmetic as [`CsrMatrix::mul_sparse`].
    /// An invalid input or overflow leaves the session reusable.
    pub fn row(&mut self, input: &[Cell]) -> Result<&[Cell]> {
        self.multiply(input)?;
        Ok(&self.entries)
    }

    /// Like [`Self::row`], followed by [`CsrMatrix::normalize_rows`].
    /// A borrowed [`crate::baskets::HistorySession::row`] can be the input.
    /// Empty histories, exact cancellation and total underflow return an
    /// empty slice. Handle it before calling a cosine search.
    pub fn normalized_row(&mut self, input: &[Cell]) -> Result<&[Cell]> {
        self.multiply(input)?;
        normalize_profile(&mut self.entries);
        Ok(&self.entries)
    }

    fn multiply(&mut self, input: &[Cell]) -> Result<()> {
        validate_row(input, self.rhs.shape().0)?;
        let row = &mut self.entries;
        row.clear();
        if input.is_empty() {
            return Ok(());
        }
        // Reinitialize every slot, including after a previous overflow.
        // Before compaction, the slot index itself is the column ID.
        row.resize(self.rhs.width, (0, 0.));
        for &(i, weight) in input {
            for &(j, value) in self.rhs.row(i as usize)? {
                row[j as usize].1 += weight * value;
            }
        }
        // `kept` never exceeds `j`, so a write cannot hide an unread sum.
        let mut kept = 0;
        for j in 0..row.len() {
            let sum = row[j].1;
            if sum != 0. {
                ensure!(sum.is_finite(), "matrix product overflow in column {j}");
                row[kept] = (j as u32, sum);
                kept += 1;
            }
        }
        row.truncate(kept);
        Ok(())
    }
}

#[cfg(test)]
mod tests;
