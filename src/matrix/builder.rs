//! Append sorted rows from fallible sources straight into the final CSR storage.
use super::{CsrMatrix, sparse_product::output_limit};
use anyhow::{Result, ensure};

/// Build one sparse matrix from an unknown number of rows. A failed append
/// leaves earlier rows intact and does not advance the row number.
///
/// ```
/// use tabrivet::matrix::CsrBuilder;
/// let mut visits = CsrBuilder::new(10, 1024)?;
/// for line in ["2 4 7", "", "1"] {
///     let ids = line.split_whitespace().map(|s| Ok((s.parse()?, 1.)));
///     visits.try_push_row(ids)?;
/// }
/// let x = visits.finish()?;
/// assert_eq!(x.shape(), (3, 10));
/// assert_eq!(x.row_lengths().collect::<Vec<_>>(), [3, 0, 1]);
/// # Ok::<(), anyhow::Error>(())
/// ```
#[derive(Debug)]
pub struct CsrBuilder {
    matrix: CsrMatrix,
    max_bytes: usize,
}

impl CsrBuilder {
    /// Reserve room in the budget for at least one row. `max_bytes` bounds
    /// the logical CSR output: eight bytes per stored pair plus one `usize`
    /// per row offset, including the initial offset. Spare vector capacity,
    /// the input and the rest of the process are separate.
    pub fn new(columns: usize, max_bytes: usize) -> Result<Self> {
        Self::with_capacity(0, columns, 0, max_bytes)
    }

    /// Reject impossible reservations before allocating. A caller that
    /// knows only the row count can leave the entry capacity at zero.
    pub(crate) fn with_capacity(
        rows: usize,
        columns: usize,
        cells: usize,
        max_bytes: usize,
    ) -> Result<Self> {
        ensure!(columns > 0, "invalid sparse width");
        let limit = output_limit((rows.max(1), columns), None, max_bytes)?;
        ensure!(cells <= limit, "sparse entries exceed byte budget");
        let mut offsets = Vec::new();
        offsets.try_reserve_exact(rows + 1)?;
        offsets.push(0);
        let mut entries = Vec::new();
        entries.try_reserve_exact(cells)?;
        Ok(Self {
            matrix: CsrMatrix {
                width: columns,
                offsets,
                entries,
            },
            max_bytes,
        })
    }

    /// Number of complete rows, including empty ones.
    pub fn rows(&self) -> usize {
        self.matrix.offsets.len() - 1
    }

    /// Append finite values in strictly increasing column order. Zeros
    /// are checked but not stored. An empty row still needs one offset.
    pub fn push_row(&mut self, row: impl IntoIterator<Item = (usize, f32)>) -> Result<()> {
        self.try_push_row(row.into_iter().map(Ok))
    }

    /// Like [`Self::push_row`], but stop at the first input error, invalid
    /// cell or budget violation. The caller can correct and retry that row.
    pub fn try_push_row(
        &mut self,
        row: impl IntoIterator<Item = Result<(usize, f32)>>,
    ) -> Result<()> {
        // The trailing offset is the commit point. Drop an incomplete tail
        // before retry or finish, even if the input iterator unwound.
        self.discard_partial();
        let next = self.matrix.offsets.len();
        let width = self.matrix.width;
        let limit = output_limit((next, width), None, self.max_bytes)?;
        let entries = &mut self.matrix.entries;
        ensure!(
            entries.len() <= limit,
            "sparse output budget cannot fit another row offset"
        );
        self.matrix.offsets.try_reserve(1)?;
        let mut previous = None;
        for cell in row {
            let (column, value) = cell?;
            ensure!(
                column < width && previous.is_none_or(|p| p < column),
                "expected unique, sorted columns in bounds"
            );
            ensure!(value.is_finite(), "non-finite matrix value");
            if value != 0. {
                ensure!(entries.len() < limit, "sparse row exceeds byte budget");
                entries.try_reserve(1)?;
                entries.push((column as u32, value));
            }
            previous = Some(column);
        }
        self.matrix.offsets.push(entries.len());
        Ok(())
    }

    fn discard_partial(&mut self) {
        let end = self.matrix.offsets[self.rows()];
        self.matrix.entries.truncate(end);
    }

    /// Take ownership of the completed rows without copying their buffers.
    /// At least one row must have been successfully appended.
    pub fn finish(mut self) -> Result<CsrMatrix> {
        ensure!(self.rows() > 0, "expected at least one sparse row");
        self.discard_partial();
        Ok(self.matrix)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn partial_rows_do_not_shift_visitors_or_survive_finish() -> Result<()> {
        let budget = 4 * size_of::<usize>() + 2 * 8;
        let mut builder = CsrBuilder::new(5, budget)?;
        builder.push_row([(4, 2.)])?;
        for bad in [
            [(0, 1.), (0, 0.)],
            [(1, -1.), (5, 1.)],
            [(0, 1.), (1, f32::NAN)],
        ] {
            assert!(builder.push_row(bad).is_err());
        }
        let bad_number = "1 x".split(' ').map(|s| Ok((s.parse()?, 1.)));
        let error = builder.try_push_row(bad_number).unwrap_err();
        assert!(error.is::<std::num::ParseIntError>());
        assert_eq!(builder.rows(), 1);
        builder.push_row([])?;
        assert!(builder.push_row([(0, 1.), (1, 2.)]).is_err());
        builder.push_row([(1, -0.), (2, -3.)])?;
        assert!(builder.push_row([]).is_err());
        let x = builder.finish()?;
        assert_eq!(x.summary().sparse_bytes, budget);
        assert_eq!(
            x,
            CsrMatrix::from_triplets(3, 5, [(0, 4, 2.), (2, 2, -3.)])?
        );
        let mut final_error = CsrBuilder::new(2, 256)?;
        final_error.push_row([])?;
        assert!(final_error.push_row([(1, 1.), (0, 1.)]).is_err());
        assert_eq!(final_error.finish()?.summary().nonzero, 0);
        assert!(CsrBuilder::new(1, 256)?.finish().is_err());
        assert!(CsrBuilder::new(0, 256).is_err());
        assert!(CsrBuilder::new(usize::MAX, 256).is_err());
        assert!(CsrBuilder::new(2, 2 * size_of::<usize>() - 1).is_err());
        Ok(())
    }

    proptest! {
        #[test]
        fn every_budget_commits_the_longest_fitting_prefix(
            cells in prop::collection::vec(-1i8..=1, 17 * 9),
            budget in 2 * size_of::<usize>()..1200,
        ) {
            let mut builder = CsrBuilder::new(9, budget).unwrap();
            let mut triples = vec![];
            let mut rows = 0;
            for (i, row) in cells.as_chunks::<9>().0.iter().enumerate() {
                let values = row.iter().map(|&x| f32::from(x)).enumerate();
                let count = row.iter().filter(|&&x| x != 0).count();
                let need = (i + 2) * size_of::<usize>() + 8 * (triples.len() + count);
                let pushed = builder.push_row(values.clone());
                prop_assert_eq!(pushed.is_ok(), need <= budget);
                if pushed.is_err() { break; }
                triples.extend(values.filter(|e| e.1 != 0.).map(|(j, v)| (i, j, v)));
                rows += 1;
            }
            prop_assert_eq!(builder.rows(), rows);
            if rows > 0 {
                let expected = CsrMatrix::from_triplets(rows, 9, triples).unwrap();
                prop_assert_eq!(builder.finish().unwrap(), expected);
            } else {
                prop_assert!(builder.finish().is_err());
            }
        }
    }
}
