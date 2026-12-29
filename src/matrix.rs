//! Numeric feature matrices for Rust and inference-only builds.
//!
//! A sparse purchase matrix **X** times item vectors **V** gives one dense
//! profile per shopper. [`crate::Predictor::embed_batch`] already returns a
//! [`DenseMatrix`], so learned embeddings work as **V** without copying.
//! For a sparse vocabulary use [`CsrMatrix::mul_sparse`] and retrieve
//! candidates directly with [`CsrMatrix::mul_sparse_top_k`] or reuse a
//! [`SparseSearch`] for individual queries against its right side.
//! For one shopper at a time, [`ProductSession`] turns a borrowed row
//! of item counts into a sparse profile without a batch matrix. To find
//! items with similar audiences, use [`CsrMatrix::presence_neighbors`].
//! To account for purchase counts and basket size, use [`CsrMatrix::bm25_neighbors`].
//! To give each basket one vote per source item, use [`CsrMatrix::peer_votes`].
//! Try smaller link limits on the same graph with [`CsrMatrix::top_k`].
//! Adjust scores before retrieval with [`CsrMatrix::mul_sparse_add_top_k`].
//! Combine text and behavioral lists with [`CsrMatrix::fuse_ranks`] or
//! [reuse both indexes](HybridIndex) for many batches. [`HybridQuery`]
//! lets each source use different item weights. For one query at a time,
//! keep a [`HybridSession`] per caller.
//! Stream the best scores in each row with [`CsrMatrix::rank_each`].
//! To keep results for repeated inputs, score each distinct row once with
//! [`DenseMatrix::map_unique_rows`] or [`CsrMatrix::map_unique_rows`].
//! Evaluate a score matrix with [`CsrMatrix::report_recommendations`] or
//! split hits into repeats and discoveries with [`CsrMatrix::report_discovery`].
//! To learn from sparse rows directly, use [`classifier`].
//! [`ridge`] fits a continuous target or one-vs-rest class margins on dense or CSR rows.
//!
//! ```
//! use tabrivet::matrix::{CsrMatrix, DenseMatrix};
//! // (shopper, item, weight) · two visits to item 2
//! let x = CsrMatrix::from_triplets(2, 3, [(0, 2, 1.), (1, 1, 1.), (0, 2, 1.)])?;
//! let items = DenseMatrix::from_flat(2, vec![1., 0., 0., 1., 3., 4.])?;
//! let profiles = x.mul_dense(&items, 1024)?; // allow 1 KiB for the output
//! assert_eq!(profiles.row(0)?, [6., 8.]);
//! assert_eq!(profiles.row(1)?, [0., 1.]);
//! # Ok::<(), anyhow::Error>(())
//! ```

use anyhow::{Context, Result, ensure};

mod bm25;
mod builder;
pub mod classifier;
mod complete_groups;
mod groups;
mod presence;
pub mod ridge;
mod sparse_product;
pub use builder::CsrBuilder;
pub use complete_groups::CompleteGroupRobust;
pub use groups::{GroupedRows, RowGroups};
pub use sparse_product::{HybridIndex, HybridQuery, HybridSession, ProductSession, SparseSearch};
pub(crate) use sparse_product::{length as sparse_norm, validate_row};

/// Contiguous row-major float32 vectors. Also exported as [`crate::Embeddings`].
#[derive(Debug, Clone, PartialEq)]
pub struct DenseMatrix {
    values: Vec<f32>,
    width: usize,
}

impl DenseMatrix {
    /// Take a finite, nonempty row-major buffer without copying it.
    pub fn from_flat(width: usize, values: Vec<f32>) -> Result<Self> {
        ensure!(
            width > 0 && !values.is_empty() && values.len().is_multiple_of(width),
            "expected complete nonempty rows of width {width}"
        );
        ensure!(
            values.iter().all(|v| v.is_finite()),
            "non-finite matrix value"
        );
        Ok(Self { values, width })
    }

    fn empty_buffer(rows: usize, width: usize, max_bytes: usize) -> Result<Vec<f32>> {
        let n = rows
            .checked_mul(width)
            .context("matrix dimensions overflow")?;
        ensure!(
            n <= max_bytes / size_of::<f32>(),
            "dense output {rows} × {width} exceeds {max_bytes} bytes"
        );
        let mut values = Vec::new();
        values.try_reserve_exact(n)?;
        Ok(values)
    }

    fn zeros(rows: usize, width: usize, max_bytes: usize) -> Result<Self> {
        let mut values = Self::empty_buffer(rows, width, max_bytes)?;
        values.resize(rows * width, 0.);
        Ok(Self { values, width })
    }

    /// (Rows, columns).
    pub fn shape(&self) -> (usize, usize) {
        (self.values.len() / self.width, self.width)
    }

    /// Number of components per vector.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Borrow a single zero-based row.
    pub fn row(&self, index: usize) -> Result<&[f32]> {
        self.rows().nth(index).context("dense row out of bounds")
    }

    /// Borrow each vector in input order.
    pub fn rows(&self) -> std::slice::ChunksExact<'_, f32> {
        self.values.chunks_exact(self.width)
    }

    /// Copy a nonempty selection of rows in the requested order, including
    /// duplicates. `max_bytes` bounds the new float32 buffer. Use the same
    /// indices with [`CsrMatrix::select_rows`] to keep sparse labels aligned.
    pub fn select_rows(&self, rows: &[usize], max_bytes: usize) -> Result<Self> {
        check_rows(rows, self.shape().0)?;
        let mut values = Self::empty_buffer(rows.len(), self.width, max_bytes)?;
        for &i in rows {
            values.extend_from_slice(self.row(i)?);
        }
        Ok(Self {
            width: self.width,
            values,
        })
    }

    /// Scale each nonzero vector to unit L2 length. Empty profiles stay zero.
    pub fn normalize_rows(&mut self) {
        for row in self.values.chunks_exact_mut(self.width) {
            normalize(row);
        }
    }

    /// Borrow the contiguous row-major buffer.
    pub fn as_flat(&self) -> &[f32] {
        &self.values
    }

    /// Consume the matrix and return its row-major buffer.
    pub fn into_flat(self) -> Vec<f32> {
        self.values
    }
}

fn check_rows(rows: &[usize], height: usize) -> Result<()> {
    ensure!(!rows.is_empty(), "expected at least one row index");
    ensure!(
        rows.iter().all(|&i| i < height),
        "row selection out of bounds"
    );
    Ok(())
}

pub(crate) fn normalize(row: &mut [f32]) {
    let length = row
        .iter()
        .map(|&x| f64::from(x).powi(2))
        .sum::<f64>()
        .sqrt();
    if length > 0. {
        for x in row {
            *x = (f64::from(*x) / length) as f32;
        }
    }
}

/// Logical sizes of the numeric buffers. Excludes spare capacity, allocator
/// overhead, construction scratch space and other process memory.
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct MatrixSummary {
    pub rows: usize,
    pub columns: usize,
    pub nonzero: usize,
    pub density: f64,
    pub sparse_bytes: usize,
    pub dense_bytes: u64,
}

/// Compressed sparse rows: a row offset table and sorted (column, value) pairs.
/// Omitted cells are zero. Indices are zero-based.
#[derive(Debug, Clone, PartialEq)]
pub struct CsrMatrix {
    width: usize,
    offsets: Vec<usize>,
    entries: Vec<(u32, f32)>,
}

// Scatter canonical rows into sorted columns. A CSR transpose stores
// each pair together; a cosine index splits IDs and values so even an
// Int8 posting needs no padding. Neither path needs a second cursor array.
pub(crate) fn transpose_into<J: Copy + Into<u32>, T: Copy>(
    width: usize,
    rows: &[usize],
    entries: &[(J, T)],
    mut store: impl FnMut(usize, u32, T),
) -> Result<Vec<usize>> {
    let mut offsets = Vec::new();
    offsets.try_reserve_exact(width + 1)?;
    offsets.resize(width + 1, 0usize);
    for &(column, _) in entries {
        offsets[column.into() as usize + 1] += 1;
    }
    for i in 1..offsets.len() {
        offsets[i] += offsets[i - 1];
    }
    for (id, span) in rows.windows(2).enumerate() {
        for &(column, value) in &entries[span[0]..span[1]] {
            let next = &mut offsets[column.into() as usize];
            store(*next, id as u32, value);
            *next += 1;
        }
    }
    // Each insertion cursor is now the end, rather than the start, of a column.
    offsets.rotate_right(1);
    offsets[0] = 0;
    Ok(offsets)
}

impl CsrMatrix {
    fn check_dimensions(rows: usize, columns: usize) -> Result<()> {
        let axis = 1..=i32::MAX as usize;
        ensure!(
            axis.contains(&rows) && axis.contains(&columns),
            "invalid sparse dimensions"
        );
        Ok(())
    }

    /// Take ownership of canonical CSR buffers without sorting or copying.
    /// For `n` rows supply `n + 1` nondecreasing offsets from zero through
    /// `entries.len()`. Stored values must be finite and nonzero. Column
    /// IDs must be in bounds and strictly increasing within each row.
    ///
    /// ```
    /// use tabrivet::matrix::CsrMatrix;
    /// let x = CsrMatrix::from_csr_parts(4, vec![0, 1, 1, 3],
    ///     vec![(3, 1.), (0, 2.), (2, -1.)])?;
    /// assert!(x.row(1)?.is_empty());
    /// assert_eq!(x.csr_parts().0, [0, 1, 1, 3]);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn from_csr_parts(
        columns: usize,
        offsets: Vec<usize>,
        entries: Vec<(u32, f32)>,
    ) -> Result<Self> {
        let rows = offsets
            .len()
            .checked_sub(1)
            .context("missing CSR offsets")?;
        Self::check_dimensions(rows, columns)?;
        ensure!(
            offsets.first() == Some(&0)
                && offsets.last() == Some(&entries.len())
                && offsets.is_sorted(),
            "invalid CSR offsets"
        );
        for pair in offsets.windows(2) {
            sparse_product::validate_row(&entries[pair[0]..pair[1]], columns)?;
        }
        Ok(Self {
            width: columns,
            offsets,
            entries,
        })
    }

    /// Borrow the row offsets and flat `(column, value)` pairs in the
    /// layout accepted by [`Self::from_csr_parts`]. Width is `self.shape().1`.
    pub fn csr_parts(&self) -> (&[usize], &[(u32, f32)]) {
        (&self.offsets, &self.entries)
    }

    /// Build from a stream of rows with strictly increasing column indices.
    /// Unlike [`Self::from_triplets`], this needs no global sort or scratch copy.
    /// For fallible input or a byte budget, use [`CsrBuilder`].
    pub fn from_sorted_rows(
        columns: usize,
        rows: impl IntoIterator<Item = impl IntoIterator<Item = (usize, f32)>>,
    ) -> Result<Self> {
        let mut builder = CsrBuilder::new(columns, usize::MAX)?;
        for row in rows {
            builder.push_row(row)?;
        }
        builder.finish()
    }

    /// Accept unordered coordinates. Sum duplicate weights in input order in
    /// float64, then round to float32 and discard zeros. The shape includes
    /// empty rows and columns. Each axis is limited to 2³¹ − 1.
    pub fn from_triplets(
        rows: usize,
        columns: usize,
        entries: impl IntoIterator<Item = (usize, usize, f32)>,
    ) -> Result<Self> {
        Self::check_dimensions(rows, columns)?;
        let mut coordinates = Vec::new();
        for (r, c, x) in entries {
            ensure!(
                r < rows && c < columns,
                "coordinate ({r}, {c}) out of bounds"
            );
            ensure!(x.is_finite(), "non-finite matrix value");
            if x != 0. {
                coordinates.push((r as u32, c as u32, x));
            }
        }
        coordinates.sort_by_key(|&(r, c, _)| (r, c));
        let mut offsets = Vec::new();
        offsets.try_reserve_exact(rows + 1)?;
        let mut entries = Vec::new();
        for group in coordinates.chunk_by(|a, b| (a.0, a.1) == (b.0, b.1)) {
            let (r, c, _) = group[0];
            let sum = group.iter().map(|e| f64::from(e.2)).sum::<f64>() as f32;
            ensure!(sum.is_finite(), "duplicate matrix weights overflow");
            offsets.resize(r as usize + 1, entries.len());
            if sum != 0. {
                entries.push((c, sum));
            }
        }
        offsets.resize(rows + 1, entries.len());
        Ok(Self {
            width: columns,
            offsets,
            entries,
        })
    }

    /// (Rows, columns), including all-zero rows and columns.
    pub fn shape(&self) -> (usize, usize) {
        (self.offsets.len() - 1, self.width)
    }

    /// Count stored items per row, including empty rows, in query order.
    /// Reads only row offsets. Use this to match the length of a different
    /// recommendation list without sorting or copying the reference scores.
    ///
    /// ```
    /// use tabrivet::matrix::CsrMatrix;
    /// let scores = CsrMatrix::from_triplets(3, 5, [(0, 1, 2.), (0, 4, 1.), (2, 1, -1.)])?;
    /// assert!(scores.row_lengths().eq([2, 0, 1]));
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn row_lengths(&self) -> impl ExactSizeIterator<Item = usize> + '_ {
        self.offsets.windows(2).map(|range| range[1] - range[0])
    }

    /// Inspect density and compare storage costs without allocating a dense matrix.
    pub fn summary(&self) -> MatrixSummary {
        let (rows, columns) = self.shape();
        let cells = rows as u64 * columns as u64;
        MatrixSummary {
            rows,
            columns,
            nonzero: self.entries.len(),
            density: self.entries.len() as f64 / cells as f64,
            sparse_bytes: size_of_val(self.entries.as_slice())
                + size_of_val(self.offsets.as_slice()),
            dense_bytes: cells * size_of::<f32>() as u64,
        }
    }

    /// Nonzero entries of one row in ascending column order.
    pub fn row(&self, index: usize) -> Result<&[(u32, f32)]> {
        Ok(&self.entries[self.row_range(index)?])
    }

    /// Range in the flat entry array, also used by aligned side data.
    pub(crate) fn row_range(&self, index: usize) -> Result<std::ops::Range<usize>> {
        ensure!(index < self.shape().0, "sparse row out of bounds");
        Ok(self.offsets[index]..self.offsets[index + 1])
    }

    /// Copy a nonempty selection of rows without densifying. Preserves
    /// order, duplicates, empty rows and the original column count.
    /// `max_bytes` covers the selected pairs and offsets. For just one row
    /// prefer borrowing with [`Self::row`].
    ///
    /// ```
    /// use tabrivet::matrix::{CsrMatrix, DenseMatrix};
    /// let features = DenseMatrix::from_flat(1, vec![5., 8., 3.])?;
    /// let labels = CsrMatrix::from_triplets(3, 20, [(1, 4, 1.)])?;
    /// let ids = [1, 2, 1]; // e.g. a sample with replacement
    /// assert_eq!(features.select_rows(&ids, 12)?.into_flat(), [8., 3., 8.]);
    /// let y = labels.select_rows(&ids, 48)?;
    /// assert_eq!(y.shape(), (3, 20));
    /// assert!(y.row_lengths().eq([1, 0, 1]));
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn select_rows(&self, rows: &[usize], max_bytes: usize) -> Result<Self> {
        check_rows(rows, self.shape().0)?;
        let limit = sparse_product::output_limit((rows.len(), self.width), None, max_bytes)?;
        let mut offsets = Vec::new();
        offsets.try_reserve_exact(rows.len() + 1)?;
        offsets.push(0usize);
        let mut n = 0;
        for &i in rows {
            let len = self.offsets[i + 1] - self.offsets[i];
            ensure!(
                len <= limit - n,
                "selected rows exceed sparse output budget"
            );
            n += len;
            offsets.push(n);
        }
        let mut entries = Vec::new();
        entries.try_reserve_exact(n)?;
        for &i in rows {
            entries.extend_from_slice(self.row(i)?);
        }
        Ok(Self {
            width: self.width,
            offsets,
            entries,
        })
    }

    /// Look up a single cell. A valid, absent coordinate returns zero.
    pub fn get(&self, row: usize, column: usize) -> Result<f32> {
        ensure!(column < self.width, "sparse column out of bounds");
        let values = self.row(row)?;
        Ok(values
            .binary_search_by_key(&(column as u32), |e| e.0)
            .map_or(0., |i| values[i].1))
    }

    /// Swap rows and columns in linear time, without a dense intermediate.
    pub fn transpose(&self) -> Result<Self> {
        let mut entries = Vec::new();
        entries.try_reserve_exact(self.entries.len())?;
        entries.resize(self.entries.len(), (0, 0.));
        let offsets = transpose_into(self.width, &self.offsets, &self.entries, |i, id, x| {
            entries[i] = (id, x);
        })?;
        Ok(Self {
            width: self.shape().0,
            offsets,
            entries,
        })
    }

    /// Materialize all cells only if the float32 output fits `max_bytes`.
    pub fn to_dense(&self, max_bytes: usize) -> Result<DenseMatrix> {
        let mut out = DenseMatrix::zeros(self.shape().0, self.width, max_bytes)?;
        for (i, row) in out.values.chunks_exact_mut(self.width).enumerate() {
            for &(column, x) in self.row(i)? {
                row[column as usize] = x;
            }
        }
        Ok(out)
    }

    /// Cosines between columns after mapping every nonzero to one. The
    /// `(i, j)` cell counts rows containing both columns, divided by the
    /// geometric mean of their supports. An empty column has zero similarity
    /// to everything. Requires a square float32 output; work grows with the
    /// sum of the squared nonzero counts per row.
    pub fn presence_cosines(&self, max_bytes: usize) -> Result<DenseMatrix> {
        let n = self.width;
        // Store exact integer counts in the upper triangle for up to 2^24
        // rows. Larger matrices need a wider counter, never silently saturate.
        ensure!(
            self.shape().0 <= 1 << 24,
            "presence cosines support up to 2^24 rows"
        );
        let mut out = DenseMatrix::zeros(n, n, max_bytes)?;
        for i in 0..self.shape().0 {
            let row = self.row(i)?;
            for (index, &(col, _)) in row.iter().enumerate() {
                let offset = col as usize * n;
                for &(other, _) in &row[index..] {
                    out.values[offset + other as usize] += 1.;
                }
            }
        }
        for i in 0..n {
            let count = out.values[i * n + i];
            for j in (i + 1)..n {
                let shared = out.values[i * n + j];
                if shared > 0. {
                    let value = shared / (count * out.values[j * n + j]).sqrt();
                    out.values[i * n + j] = value;
                    out.values[j * n + i] = value;
                }
            }
            out.values[i * n + i] = count.min(1.);
        }
        Ok(out)
    }

    /// Multiply one sparse row by a dense matrix into a reusable output buffer.
    /// Replaces the previous contents. Useful for a single online request.
    pub fn mul_dense_row(&self, row: usize, rhs: &DenseMatrix, out: &mut [f32]) -> Result<()> {
        ensure!(
            self.width == rhs.shape().0 && out.len() == rhs.width,
            "matrix shape mismatch"
        );
        let entries = self.row(row)?;
        out.fill(0.);
        for &(column, weight) in entries {
            for (sum, value) in out.iter_mut().zip(rhs.row(column as usize)?) {
                *sum += weight * value;
            }
        }
        ensure!(out.iter().all(|v| v.is_finite()), "matrix product overflow");
        Ok(())
    }

    /// Multiply an m × n sparse matrix by n × k dense vectors. Only the m × k
    /// output is materialized and its buffer is bounded by `max_bytes`.
    pub fn mul_dense(&self, rhs: &DenseMatrix, max_bytes: usize) -> Result<DenseMatrix> {
        ensure!(self.width == rhs.shape().0, "matrix shape mismatch");
        let mut out = DenseMatrix::zeros(self.shape().0, rhs.width, max_bytes)?;
        for (i, row) in out.values.chunks_exact_mut(rhs.width).enumerate() {
            self.mul_dense_row(i, rhs, row)?;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn sampling_with_replacement_keeps_dense_and_sparse_rows_aligned(
            cells in prop::collection::vec(-1i8..=1, 9 * 7),
            ids in prop::collection::vec(0usize..9, 1..32),
        ) {
            let x = DenseMatrix::from_flat(7, cells.iter().copied().map(f32::from).collect()).unwrap();
            let sparse = x.to_sparse(1024).unwrap();
            let expected: Vec<_> = ids.iter().flat_map(|&i| cells[i*7..i*7+7].iter().copied().map(f32::from)).collect();
            let dense_bytes = size_of_val(expected.as_slice());
            let sparse_bytes = (ids.len() + 1) * size_of::<usize>() + 8 * expected.iter().filter(|&&v| v != 0.).count();
            let dense = x.select_rows(&ids, dense_bytes).unwrap();
            let selected = sparse.select_rows(&ids, sparse_bytes).unwrap();
            prop_assert_eq!(selected.to_dense(dense_bytes).unwrap(), dense.clone());
            prop_assert_eq!(dense.into_flat(), expected);
            prop_assert!(x.select_rows(&ids, dense_bytes - 1).is_err());
            prop_assert!(sparse.select_rows(&ids, sparse_bytes - 1).is_err());
        }

        #[test]
        fn sparse_projection_matches_dense_reference(
            entries in prop::collection::vec((0..9usize, 0..7usize, -5..6i16), 0..130),
            weights in prop::collection::vec(-3..4i16, 21),
        ) {
            let mut dense = [[0.; 7]; 9];
            for &(r, c, x) in &entries {
                dense[r][c] += f32::from(x);
            }
            let x = CsrMatrix::from_triplets(9, 7, entries.into_iter().map(|(r, c, x)| (r, c, f32::from(x)))).unwrap();
            let streamed = CsrMatrix::from_sorted_rows(7, dense.iter().map(|row| row.iter().copied().enumerate())).unwrap();
            prop_assert_eq!(&streamed, &x);
            let transposed = x.transpose().unwrap();
            prop_assert_eq!(&transposed.transpose().unwrap(), &x);
            prop_assert_eq!(x.to_dense(252).unwrap().into_flat(), dense.as_flattened());
            let rhs = DenseMatrix::from_flat(3, weights.into_iter().map(f32::from).collect()).unwrap();
            let y = x.mul_dense(&rhs, 108).unwrap();
            for (i, row) in dense.iter().enumerate() {
                for (j, &value) in row.iter().enumerate() {
                    prop_assert_eq!(transposed.get(j, i).unwrap(), value);
                }
                let mut out = [f32::NAN; 3];
                x.mul_dense_row(i, &rhs, &mut out).unwrap();
                for (k, &value) in out.iter().enumerate() {
                    let expected: f32 = row.iter().zip(rhs.rows()).map(|(a, b)| a * b[k]).sum();
                    prop_assert_eq!(value, expected);
                    prop_assert_eq!(value, y.row(i).unwrap()[k]);
                }
            }
        }
    }

    #[test]
    fn csr_parts_reject_invalid_boundaries_and_noncanonical_rows() {
        for offsets in [vec![], vec![0], vec![1, 1], vec![0, 3, 1], vec![0, 0]] {
            assert!(CsrMatrix::from_csr_parts(2, offsets, vec![(0, 1.)]).is_err());
        }
        for width in [0, usize::MAX] {
            assert!(CsrMatrix::from_csr_parts(width, vec![0, 0], vec![]).is_err());
        }
        for row in [
            [(0, 1.), (0, 1.)],
            [(1, 1.), (0, 1.)],
            [(0, 1.), (2, 1.)],
            [(0, 1.), (1, -0.)],
            [(0, 1.), (1, f32::NAN)],
        ] {
            assert!(CsrMatrix::from_csr_parts(2, vec![0, 2], row.to_vec()).is_err());
        }
    }

    #[test]
    fn select_sparse_rows_never_allocates_by_catalog_width() -> Result<()> {
        let width = i32::MAX as usize;
        let x = CsrMatrix::from_triplets(2, width, [(0, width - 1, -2.)])?;
        let y = x.select_rows(&[1, 0, 0], 48)?;
        assert_eq!(y.shape(), (3, width));
        assert!(y.row(0)?.is_empty());
        assert_eq!(y.get(2, width - 1)?, -2.);
        let dense = DenseMatrix::from_flat(1, vec![1., 2.])?;
        for ids in [&[][..], &[2], &[1, usize::MAX]] {
            assert!(dense.select_rows(ids, 128).is_err());
            assert!(x.select_rows(ids, 128).is_err());
        }
        Ok(())
    }

    #[test]
    fn validate_coordinates_arithmetic_and_output_limits() -> Result<()> {
        assert!(CsrMatrix::from_triplets(2, 1, [(0, 1, 0.)]).is_err());
        assert!(CsrMatrix::from_triplets(2, 1, [(0, 0, f32::NAN)]).is_err());
        assert!(CsrMatrix::from_triplets(2, 1, [(1, 0, f32::MAX); 2]).is_err());
        assert!(CsrMatrix::from_sorted_rows(2, [[(1, 1.), (0, 0.)]]).is_err());
        assert!(CsrMatrix::from_sorted_rows(2, [[(1, 0.), (1, 2.)]]).is_err());
        assert!(DenseMatrix::from_flat(2, vec![1.]).is_err());
        assert!(DenseMatrix::from_flat(1, vec![f32::INFINITY]).is_err());
        let x = CsrMatrix::from_triplets(3, 1, [(0, 0, 1.), (0, 0, -1.), (2, 0, 2.)])?;
        assert_eq!(x.summary().nonzero, 1);
        assert!(x.to_dense(11).is_err());
        let v = DenseMatrix::from_flat(2, vec![f32::MAX, 0.])?;
        assert!(x.mul_dense(&v, 24).is_err());
        assert!(x.mul_dense(&x.to_dense(12)?, 100).is_err());
        let mut v = DenseMatrix::from_flat(2, vec![3., 4.])?;
        assert!(x.mul_dense(&v, 23).is_err());
        v.normalize_rows();
        assert_eq!(x.mul_dense(&v, 24)?.row(2)?, [1.2, 1.6]);
        assert!(v.row(usize::MAX).is_err());
        Ok(())
    }

    #[test]
    fn cooccurrence_uses_presence_not_frequency() -> Result<()> {
        let x = CsrMatrix::from_triplets(3, 4, [(0, 0, 2.), (0, 1, 5.), (1, 0, 1.), (2, 2, 1.)])?;
        assert!(x.presence_cosines(63).is_err());
        let products = x.presence_cosines(64)?;
        let similarity = 1. / 2_f32.sqrt();
        assert_eq!(products.row(0)?, [1., similarity, 0., 0.]);
        assert_eq!(products.row(1)?, [similarity, 1., 0., 0.]);
        assert_eq!(products.row(2)?, [0., 0., 1., 0.]);
        assert_eq!(products.row(3)?, [0.; 4]);
        Ok(())
    }
}
