//! Row-wise CSR products. Each touched column has one accumulator, even
//! when a partial sum cancels to zero. Reduce in left-column order, just
//! like `mul_dense_row`, and choose the shortlist only after all additions.
use super::{CsrMatrix, DenseMatrix};
use anyhow::{Context, Result, ensure};
use std::collections::HashMap;

mod candidates;
mod fusion;
mod hybrid;
mod prefix;
mod product;
mod search;
mod source;
pub use hybrid::{HybridIndex, HybridQuery, HybridSession};
pub use product::ProductSession;
pub use search::SparseSearch;

type Cell = (u32, f32);

pub(crate) fn validate_row(row: &[Cell], width: usize) -> Result<()> {
    let mut previous = None;
    for &(item, weight) in row {
        ensure!(
            (item as usize) < width && previous.is_none_or(|p| p < item),
            "expected unique, sorted item IDs in bounds"
        );
        ensure!(
            weight.is_finite() && weight != 0.,
            "expected a finite nonzero item weight"
        );
        previous = Some(item);
    }
    Ok(())
}

fn highest_first(a: &Cell, b: &Cell) -> std::cmp::Ordering {
    b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
}

fn rank_row(cells: &[Cell], scratch: &mut Vec<Cell>) {
    scratch.clear();
    scratch.extend_from_slice(cells);
    scratch.sort_unstable_by(highest_first);
}

fn keep_positive(row: &mut Vec<Cell>, k: usize) {
    row.retain(|&(_, v)| v > 0.);
    if row.len() > k {
        row.select_nth_unstable_by(k, highest_first);
        row.truncate(k);
    }
}

pub(crate) fn length(row: &[Cell]) -> f64 {
    row.iter()
        .map(|&(_, x)| f64::from(x).powi(2))
        .sum::<f64>()
        .sqrt()
}

// Input is already in feature ID order. As in normalize_rows, divide in
// f64 before rounding once, discarding weights that underflow to zero.
fn normalize_profile(row: &mut Vec<Cell>) {
    let norm = length(row);
    row.retain_mut(|(_, v)| {
        *v = (f64::from(*v) / norm) as f32;
        *v != 0.
    });
}

// Index the active row directly for ordinary vocabularies. Extremely wide
// inputs (e.g. hashed features) must not allocate a slot per possible column.
const DIRECT_COLUMNS: usize = 1 << 20;
const EMPTY: u32 = u32::MAX;

enum Positions {
    Direct(Vec<u32>),
    Sparse(HashMap<u32, u32>),
}

impl Positions {
    fn buffer_bytes(&self) -> usize {
        match self {
            Self::Direct(ids) => ids.capacity() * size_of::<u32>(),
            Self::Sparse(map) => map.capacity() * size_of::<(u32, u32)>(),
        }
    }

    fn new(width: usize) -> Self {
        if width <= DIRECT_COLUMNS {
            Self::Direct(vec![EMPTY; width])
        } else {
            Self::Sparse(HashMap::new())
        }
    }

    fn accumulate(&mut self, row: &mut Vec<Cell>, weight: f32, source: &[Cell]) {
        for &(column, value) in source {
            let slot = match self {
                Self::Direct(index) => &mut index[column as usize],
                Self::Sparse(index) => index.entry(column).or_insert(EMPTY),
            };
            if *slot == EMPTY {
                // CSR widths never exceed i32::MAX, leaving EMPTY unambiguous.
                *slot = row.len() as u32;
                row.push((column, weight * value));
            } else {
                row[*slot as usize].1 += weight * value;
            }
        }
    }

    fn reset(&mut self, row: &[Cell]) {
        match self {
            Self::Direct(index) => {
                for &(column, _) in row {
                    index[column as usize] = EMPTY;
                }
            }
            Self::Sparse(index) => index.clear(),
        }
    }

    fn accumulate_product(
        &mut self,
        input: &[Cell],
        rhs: &CsrMatrix,
        row: &mut Vec<Cell>,
    ) -> Result<()> {
        row.clear();
        for &(col, weight) in input {
            self.accumulate(row, weight, rhs.row(col as usize)?);
        }
        Ok(())
    }

    fn product(
        &mut self,
        input: &[Cell],
        rhs: &CsrMatrix,
        excluded: impl IntoIterator<Item = u32>,
        row: &mut Vec<Cell>,
        i: usize,
    ) -> Result<()> {
        self.accumulate_product(input, rhs, row)?;
        ensure!(
            row.iter().all(|&(_, v)| v.is_finite()),
            "matrix product overflow in row {i}"
        );
        // Resolve exclusions through the live accumulator, without a second
        // width-sized bitmap or a lookup per multiply. The top-k selector
        // drops zeros before truncation. Reject overflow even in hidden cells.
        for col in excluded {
            let slot = match self {
                Self::Direct(index) => index[col as usize],
                Self::Sparse(index) => index.get(&col).copied().unwrap_or(EMPTY),
            };
            if slot != EMPTY {
                row[slot as usize].1 = 0.;
            }
        }
        self.reset(row);
        Ok(())
    }
}

fn collect_dense(values: &[f32], row: &mut Vec<Cell>) {
    row.extend(
        values
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| (v != 0.).then_some((i as u32, v))),
    );
}

impl DenseMatrix {
    /// Convert a dense matrix to CSR. Keep every nonzero value and reject
    /// output pairs and row offsets exceeding `max_bytes`.
    pub fn to_sparse(&self, max_bytes: usize) -> Result<CsrMatrix> {
        self.compress(None, max_bytes)
    }

    /// Keep the largest `k` positive values in each row. Ties prefer
    /// smaller column IDs. As in [`CsrMatrix::mul_sparse_top_k`], output
    /// uses column order and `max_bytes` bounds its pairs and offsets.
    pub fn to_sparse_top_k(&self, k: usize, max_bytes: usize) -> Result<CsrMatrix> {
        self.compress(Some(k), max_bytes)
    }

    fn compress(&self, k: Option<usize>, max_bytes: usize) -> Result<CsrMatrix> {
        build_rows(self.shape(), k, max_bytes, |i, row| {
            collect_dense(self.row(i)?, row);
            Ok(())
        })
    }
}

impl CsrMatrix {
    /// Yield the stored column IDs of each row in descending score order.
    /// Ties prefer smaller IDs. Absent cells are never returned; stored
    /// negatives follow positives. The matrix stays in column order.
    /// To borrow just the best `k` pairs per row, use [`Self::rank_each`].
    /// For evaluation alone, [`Self::report_shortlists`] reuses prefix
    /// buffers without allocating a list for each query.
    ///
    /// ```
    /// use tabrivet::matrix::CsrMatrix;
    /// let scores = CsrMatrix::from_triplets(2, 5, [(0, 0, -1.), (0, 2, 3.), (0, 4, 3.)])?;
    /// assert_eq!(scores.ranked_columns().collect::<Vec<_>>(), [vec![2, 4, 0], vec![]]);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn ranked_columns(&self) -> impl ExactSizeIterator<Item = Vec<u32>> + '_ {
        let mut scratch = Vec::new();
        self.offsets.windows(2).map(move |range| {
            rank_row(&self.entries[range[0]..range[1]], &mut scratch);
            scratch.iter().map(|&(id, _)| id).collect()
        })
    }

    /// L2-normalize rows in place, leaving empty rows empty. Accumulate
    /// squared lengths in float64 and remove weights that round to zero.
    pub fn normalize_rows(&mut self) {
        let mut start = 0;
        let mut write = 0;
        for end in &mut self.offsets[1..] {
            let norm = length(&self.entries[start..*end]);
            for read in start..*end {
                let (col, x) = self.entries[read];
                let value = (f64::from(x) / norm) as f32;
                if value != 0. {
                    self.entries[write] = (col, value);
                    write += 1;
                }
            }
            start = *end;
            *end = write;
        }
        self.entries.truncate(write);
    }

    /// Multiply m × n by n × p, keeping every nonzero result in CSR.
    /// Products and sums use float32 in ascending inner-index order.
    /// `max_bytes` bounds output pairs and row offsets. Separate scratch
    /// holds one row of touched columns and a lookup table (up to 4 MiB
    /// for direct indexing, or a sparse map for widths over 2²⁰).
    /// To supply one borrowed input row at a time and reuse the output,
    /// create a [`product_session`](Self::product_session) on `rhs`.
    ///
    /// ```
    /// use tabrivet::matrix::CsrMatrix;
    /// let visits = CsrMatrix::from_sorted_rows(2, [[(0, 2.), (1, 1.)]])?;
    /// let items = CsrMatrix::from_sorted_rows(4, [[(2, 3.)], [(3, 8.)]])?;
    /// let mut profile = visits.mul_sparse(&items, 1024)?;
    /// assert_eq!(profile.row(0)?, [(2, 6.), (3, 8.)]);
    /// profile.normalize_rows();
    /// assert_eq!(profile.row(0)?, [(2, 0.6), (3, 0.8)]);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn mul_sparse(&self, rhs: &Self, max_bytes: usize) -> Result<Self> {
        self.sparse_product(rhs, None, None, max_bytes)
    }

    /// Multiply one row by a sparse right-hand side. Overwrite a reusable
    /// **dense** buffer with one float per output column. Both matrices
    /// stay sparse. For very wide outputs use [`Self::mul_sparse`] instead.
    ///
    /// ```
    /// use tabrivet::matrix::CsrMatrix;
    /// let purchases = CsrMatrix::from_sorted_rows(2, [[(0, 3.), (1, 1.)]])?;
    /// let text = CsrMatrix::from_sorted_rows(4, [[(0, 1.)], [(3, 1.)]])?;
    /// let mut profile = [0.; 4];
    /// purchases.mul_sparse_row(0, &text, &mut profile)?;
    /// assert_eq!(profile, [3., 0., 0., 1.]);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn mul_sparse_row(&self, row: usize, rhs: &Self, out: &mut [f32]) -> Result<()> {
        ensure!(
            self.width == rhs.shape().0 && out.len() == rhs.width,
            "matrix shape mismatch"
        );
        let input = self.row(row)?;
        out.fill(0.);
        for &(col, weight) in input {
            for &(j, value) in rhs.row(col as usize)? {
                out[j as usize] += weight * value;
            }
        }
        ensure!(out.iter().all(|v| v.is_finite()), "matrix product overflow");
        Ok(())
    }

    /// Keep up to `k` **positive** scores per product row, without forming
    /// the full matrix. Ties prefer smaller column IDs. Result rows retain
    /// CSR column order, not score order. Empty queries stay empty.
    /// `k` must be 1–65,536. The byte budget and scratch are as in
    /// [`Self::mul_sparse`]. For signed features use that method if you
    /// also need nonpositive scores.
    ///
    /// ```
    /// use tabrivet::features::Tfidf;
    /// let items = ["red cup", "green cup", "blue plate"];
    /// let tf = Tfidf::fit(items, 100)?;
    /// let words_to_items = tf.transform(items)?.transpose()?;
    /// let queries = tf.transform(["cup", "unknown"])?;
    /// let hits = queries.mul_sparse_top_k(&words_to_items, 1, 1024)?;
    /// assert_eq!(hits.row(0)?[0].0, 0); // equally similar cups: lower ID wins
    /// assert!(hits.row(1)?.is_empty());
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn mul_sparse_top_k(&self, rhs: &Self, k: usize, max_bytes: usize) -> Result<Self> {
        self.sparse_product(rhs, None, Some(k), max_bytes)
    }

    /// Keep up to `k` positive scores per row of `self × rhs + weight × extra`.
    /// Add the sparse adjustment **before** truncation: even a column absent
    /// from the product can win. `extra` must match the output shape. The
    /// weight can be any finite float, including a negative penalty.
    ///
    /// Each product accumulates in ascending inner-index order, followed by
    /// the weighted addition, all in float32. No full product is stored.
    /// To reuse a full product across weights, see [`Self::add_scaled_top_k`].
    /// The byte budget, scratch, tie order and limits on `k` are as in
    /// [`Self::mul_sparse_top_k`]. Use [`Self::fuse_ranks`] instead when
    /// scores from different sources are hard to compare.
    ///
    /// ```
    /// use tabrivet::matrix::CsrMatrix;
    /// // A shopper bought a mug on two days. The graph suggests tea.
    /// let past = CsrMatrix::from_sorted_rows(2, [[(0, 2.)]])?;
    /// let graph = CsrMatrix::from_sorted_rows(2, [[(1, 0.25)], [(0, 1.)]])?;
    /// assert_eq!(past.mul_sparse_top_k(&graph, 1, 256)?.row(0)?, [(1, 0.5)]);
    /// // Let repeat purchases compete with the suggestions.
    /// let hits = past.mul_sparse_add_top_k(&graph, &past, 0.5, 1, 256)?;
    /// assert_eq!(hits.row(0)?, [(0, 1.)]);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn mul_sparse_add_top_k(
        &self,
        rhs: &Self,
        extra: &Self,
        weight: f32,
        k: usize,
        max_bytes: usize,
    ) -> Result<Self> {
        let shape = self.product_shape(rhs.shape(), None)?;
        ensure!(
            extra.shape() == shape,
            "adjustment must match product shape {shape:?}"
        );
        ensure!(weight.is_finite(), "non-finite adjustment weight");
        if weight == 0. {
            return self.mul_sparse_top_k(rhs, k, max_bytes);
        }
        let mut positions = Positions::new(rhs.width);
        build_rows(shape, Some(k), max_bytes, |i, row| {
            positions.accumulate_product(self.row(i)?, rhs, row)?;
            positions.accumulate(row, weight, extra.row(i)?);
            positions.reset(row);
            ensure!(
                row.iter().all(|&(_, v)| v.is_finite()),
                "adjusted product overflow in row {i}"
            );
            Ok(())
        })
    }

    /// Like [`Self::mul_sparse_top_k`], but remove the nonzero locations in
    /// `exclude` **before** selecting the best positive scores. The mask must
    /// have the output shape (query × item); its signs and magnitudes do not
    /// matter. Masked scores still undergo overflow checks. No mask copy.
    ///
    /// ```
    /// use tabrivet::matrix::CsrMatrix;
    /// // Two visitors ask the same question, but the first has seen item 0.
    /// let queries = CsrMatrix::from_sorted_rows(1, [[(0, 1.)], [(0, 1.)]])?;
    /// let catalog = CsrMatrix::from_sorted_rows(3, [[(0, 5.), (1, 3.), (2, 3.)]])?;
    /// let seen = CsrMatrix::from_triplets(2, 3, [(0, 0, 1.)])?;
    /// let hits = queries.mul_sparse_top_k_excluding(&catalog, &seen, 1, 256)?;
    /// assert_eq!(hits.row(0)?, [(1, 3.)]); // tie: smaller ID
    /// assert_eq!(hits.row(1)?, [(0, 5.)]);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn mul_sparse_top_k_excluding(
        &self,
        rhs: &Self,
        exclude: &Self,
        k: usize,
        max_bytes: usize,
    ) -> Result<Self> {
        self.sparse_product(rhs, Some(exclude), Some(k), max_bytes)
    }

    /// Multiply by a dense right-hand matrix, keeping only the `k` largest
    /// positive scores per row. Equivalent to [`Self::mul_dense`] followed by
    /// [`DenseMatrix::to_sparse_top_k`] but reuses one dense score row.
    /// `max_bytes` bounds the CSR output, separate from that scratch row.
    pub fn mul_dense_top_k(&self, rhs: &DenseMatrix, k: usize, max_bytes: usize) -> Result<Self> {
        self.dense_top_k(rhs, None, k, max_bytes)
    }

    /// Like [`Self::mul_dense_top_k`], with a sparse query × item mask.
    /// Remove all stored locations in `exclude` before top-k selection,
    /// with the same semantics as [`Self::mul_sparse_top_k_excluding`].
    pub fn mul_dense_top_k_excluding(
        &self,
        rhs: &DenseMatrix,
        exclude: &Self,
        k: usize,
        max_bytes: usize,
    ) -> Result<Self> {
        self.dense_top_k(rhs, Some(exclude), k, max_bytes)
    }

    fn product_shape(
        &self,
        (inner, width): (usize, usize),
        exclude: Option<&Self>,
    ) -> Result<(usize, usize)> {
        ensure!(self.width == inner, "matrix shape mismatch");
        let shape = (self.shape().0, width);
        ensure!(
            exclude.is_none_or(|m| m.shape() == shape),
            "exclusion mask must match product shape {shape:?}"
        );
        Ok(shape)
    }

    fn dense_top_k(
        &self,
        rhs: &DenseMatrix,
        exclude: Option<&Self>,
        k: usize,
        max_bytes: usize,
    ) -> Result<Self> {
        let shape = self.product_shape(rhs.shape(), exclude)?;
        let mut scores = Vec::new();
        build_rows(shape, Some(k), max_bytes, |i, row| {
            scores.resize(rhs.width, 0.);
            self.mul_dense_row(i, rhs, &mut scores)?;
            if let Some(mask) = exclude {
                for &(col, _) in mask.row(i)? {
                    scores[col as usize] = 0.;
                }
            }
            collect_dense(&scores, row);
            Ok(())
        })
    }

    fn sparse_product(
        &self,
        rhs: &Self,
        exclude: Option<&Self>,
        k: Option<usize>,
        max_bytes: usize,
    ) -> Result<Self> {
        let shape = self.product_shape(rhs.shape(), exclude)?;
        let mut positions = Positions::new(rhs.width);
        build_rows(shape, k, max_bytes, |i, row| {
            let excluded = match exclude {
                Some(mask) => mask.row(i)?,
                None => &[],
            };
            positions.product(self.row(i)?, rhs, excluded.iter().map(|e| e.0), row, i)
        })
    }
}

fn validate_k(k: usize) -> Result<()> {
    ensure!((1..=65_536).contains(&k), "top-k must be 1..65536");
    Ok(())
}

pub(super) fn output_limit(
    (rows, width): (usize, usize),
    k: Option<usize>,
    max_bytes: usize,
) -> Result<usize> {
    ensure!(
        rows.max(width) <= i32::MAX as usize,
        "invalid sparse dimensions"
    );
    if let Some(k) = k {
        validate_k(k)?;
    }
    Ok((rows + 1)
        .checked_mul(size_of::<usize>())
        .and_then(|n| max_bytes.checked_sub(n))
        .context("row offsets exceed sparse output budget")?
        / size_of::<Cell>())
}

// The callback fills one row with unique, in-bounds, finite cells. It may
// leave exact zeros (cancellations) and does not need to sort.
pub(super) fn build_rows(
    (rows, width): (usize, usize),
    k: Option<usize>,
    max_bytes: usize,
    mut fill: impl FnMut(usize, &mut Vec<Cell>) -> Result<()>,
) -> Result<CsrMatrix> {
    let mut output = Output::new((rows, width), k, max_bytes)?;
    let mut row = Vec::new();
    for i in 0..rows {
        row.clear();
        fill(i, &mut row)?;
        if let Some(k) = k {
            keep_positive(&mut row, k);
        } else {
            row.retain(|&(_, v)| v != 0.);
        }
        row.sort_unstable_by_key(|e| e.0);
        output.push(&row)?;
    }
    Ok(output.matrix)
}

// One output budget shared by all rows, including results produced in parallel.
struct Output {
    matrix: CsrMatrix,
    limit: usize,
    max_bytes: usize,
}

impl Output {
    fn new(shape: (usize, usize), k: Option<usize>, max_bytes: usize) -> Result<Self> {
        let limit = output_limit(shape, k, max_bytes)?;
        let mut offsets = Vec::new();
        offsets.try_reserve_exact(shape.0 + 1)?;
        offsets.push(0);
        Ok(Self {
            matrix: CsrMatrix {
                width: shape.1,
                offsets,
                entries: Vec::new(),
            },
            limit,
            max_bytes,
        })
    }

    fn push(&mut self, row: &[Cell]) -> Result<()> {
        let entries = &mut self.matrix.entries;
        ensure!(
            row.len() <= self.limit - entries.len(),
            "sparse output exceeds {} bytes at row {}",
            self.max_bytes,
            self.matrix.offsets.len() - 1
        );
        let required = entries.len() + row.len();
        if required > entries.capacity() {
            let target = required
                .max(entries.capacity().saturating_mul(2))
                .min(self.limit);
            entries.try_reserve_exact(target - entries.len())?;
        }
        entries.extend_from_slice(row);
        self.matrix.offsets.push(entries.len());
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn full_and_truncated_products_match_independent_dense_dots(
            a in prop::collection::vec(-2..=2i16, 7 * 5),
            b in prop::collection::vec(-2..=2i16, 5 * 11),
            mask in prop::collection::vec(-1..=1i16, 7 * 11),
            weight in -4i16..=4,
            k in 1..=14usize,
        ) {
            let csr = |v: &[i16], width| CsrMatrix::from_sorted_rows(
                width, v.chunks_exact(width).map(|row| row.iter().copied().map(f32::from).enumerate())
            ).unwrap();
            let left = csr(&a, 5);
            let right = csr(&b, 11);
            let result = left.mul_sparse(&right, 1024).unwrap();
            let short = left.mul_sparse_top_k(&right, k, 1024).unwrap();
            let dense = right.to_dense(1024).unwrap();
            let exclude = csr(&mask, 11);
            let adjusted = left.mul_sparse_add_top_k(&right, &exclude, f32::from(weight), k, 1024).unwrap();
            prop_assert_eq!(result.add_scaled_top_k(&exclude, f32::from(weight), k, 1024).unwrap(), adjusted.clone());
            let visible = left.mul_sparse_top_k_excluding(&right, &exclude, k, 1024).unwrap();
            let streamed = left.mul_dense_top_k_excluding(&dense, &exclude, k, 1024).unwrap();
            prop_assert_eq!(&visible, &streamed);
            let full = left.mul_dense(&dense, 1024).unwrap();
            prop_assert_eq!(full.to_sparse(1024).unwrap(), result.clone());
            prop_assert_eq!(full.to_sparse_top_k(k, 1024).unwrap(), short.clone());
            prop_assert_eq!(left.mul_dense_top_k(&dense, k, 1024).unwrap(), short.clone());
            prop_assert_eq!(result.shape(), (7, 11));
            prop_assert_eq!(short.shape(), result.shape());
            let mut buffer = [f32::NAN; 11];
            for (i, row) in a.as_chunks::<5>().0.iter().enumerate() {
                left.mul_sparse_row(i, &right, &mut buffer).unwrap();
                let mut expected = Vec::new();
                let mut with_extra = Vec::new();
                for col in 0..11 {
                    let dot = (0..5).map(|j| row[j] * b[j * 11 + col]).sum::<i16>();
                    let sum = dot + weight * mask[i * 11 + col];
                    if sum > 0 {
                        with_extra.push((col as u32, f32::from(sum)));
                    }
                    prop_assert_eq!(buffer[col], f32::from(dot));
                    if dot != 0 {
                        expected.push((col as u32, f32::from(dot)));
                    }
                }
                prop_assert_eq!(result.row(i).unwrap(), expected.as_slice());
                with_extra.sort_by(|a, b| b.1.total_cmp(&a.1));
                with_extra.truncate(k);
                with_extra.sort_by_key(|e| e.0);
                prop_assert_eq!(adjusted.row(i).unwrap(), with_extra.as_slice());
                expected.retain(|e| e.1 > 0.);
                expected.sort_by(|a, b| b.1.total_cmp(&a.1));
                let mut allowed = expected.iter().copied()
                    .filter(|&(col, _)| mask[i * 11 + col as usize] == 0)
                    .take(k).collect::<Vec<_>>();
                allowed.sort_by_key(|e| e.0);
                prop_assert_eq!(visible.row(i).unwrap(), allowed.as_slice());
                expected.truncate(k);
                expected.sort_by_key(|e| e.0);
                prop_assert_eq!(short.row(i).unwrap(), expected.as_slice());
            }
        }
    }

    #[test]
    fn sparse_vocabulary_keeps_column_order_and_checks_output_bytes() -> Result<()> {
        let width = i32::MAX as usize;
        let left = CsrMatrix::from_sorted_rows(
            3,
            [vec![(0, 1.), (1, 1.), (2, 1.)], vec![], vec![(0, 1.)]],
        )?;
        for n in [7, width] {
            let last = n - 1;
            let right = CsrMatrix::from_sorted_rows(
                n,
                [
                    vec![(3, 1.), (last, 2.)],
                    vec![(1, 1.), (last, -2.)],
                    vec![(5, -1.), (last, 3.)],
                ],
            )?;
            let bytes = 4 * size_of::<usize>() + 4 * size_of::<Cell>();
            let top = left.mul_sparse_top_k(&right, 2, bytes)?;
            assert_eq!(top.summary().sparse_bytes, bytes);
            assert_eq!(top.row(0)?, [(1, 1.), (last as u32, 3.)]);
            assert!(top.row(1)?.is_empty());
            assert_eq!(top.row(2)?, [(3, 1.), (last as u32, 2.)]);
            assert!(left.mul_sparse_top_k(&right, 2, bytes - 1).is_err());
            let mask = CsrMatrix::from_triplets(
                3,
                n,
                [(0, last, -1.), (0, 0, 2.), (1, 3, 1.), (2, 3, 1.)],
            )?;
            let exact = bytes - size_of::<Cell>();
            let adjusted_bytes = bytes + size_of::<Cell>();
            let adjusted = left.mul_sparse_add_top_k(&right, &mask, 1., 2, adjusted_bytes)?;
            assert_eq!(adjusted.row(0)?, [(0, 2.), (last as u32, 2.)]);
            assert_eq!(adjusted.row(1)?, [(3, 1.)]);
            assert_eq!(adjusted.row(2)?, [(3, 2.), (last as u32, 2.)]);
            assert!(
                left.mul_sparse_add_top_k(&right, &mask, 1., 2, adjusted_bytes - 1)
                    .is_err()
            );
            let filtered = left.mul_sparse_top_k_excluding(&right, &mask, 2, exact)?;
            assert_eq!(filtered.row(0)?, [(1, 1.), (3, 1.)]);
            assert!(filtered.row(1)?.is_empty());
            assert_eq!(filtered.row(2)?, [(last as u32, 2.)]);
            assert!(
                left.mul_sparse_top_k_excluding(&right, &mask, 2, exact - 1)
                    .is_err()
            );
            assert!(left.mul_sparse(&right, bytes).is_err());
            assert!(left.mul_sparse_top_k(&right, 0, bytes).is_err());
            assert!(left.mul_sparse_top_k(&right, 65_537, bytes).is_err());
            let product = left.mul_sparse(&right, bytes + 2 * size_of::<Cell>())?;
            assert_eq!(
                product.add_scaled_top_k(&mask, 1., 2, adjusted_bytes)?,
                adjusted
            );
            assert!(
                product
                    .add_scaled_top_k(&mask, 1., 2, adjusted_bytes - 1)
                    .is_err()
            );
            assert_eq!(
                product.row(0)?,
                [(1, 1.), (3, 1.), (5, -1.), (last as u32, 3.)]
            );
        }
        Ok(())
    }

    #[test]
    fn apply_adjustments_after_accumulation_but_before_selection() -> Result<()> {
        let x = CsrMatrix::from_sorted_rows(2, [[(0, 1.), (1, 1.)]])?;
        let y =
            CsrMatrix::from_sorted_rows(3, [vec![(0, 1e20), (1, 2.), (2, 1.)], vec![(0, -1e20)]])?;
        // The product cancels at column 0. Adding 3 before the dot product
        // finishes would lose it to rounding. Column 1 gets a penalty.
        let z = CsrMatrix::from_sorted_rows(3, [[(0, -3.), (1, 1.)]])?;
        let adjusted = x.mul_sparse_add_top_k(&y, &z, -1., 2, 256)?;
        assert_eq!(adjusted.row(0)?, [(0, 3.), (1, 1.)]);
        assert!(x.mul_sparse_add_top_k(&y, &x, 0., 2, 256).is_err());
        let product = x.mul_sparse(&y, 256)?;
        assert!(product.add_scaled_top_k(&x, 0., 2, 256).is_err());
        for w in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX] {
            assert!(x.mul_sparse_add_top_k(&y, &z, w, 1, 256).is_err());
            assert!(product.add_scaled_top_k(&z, w, 1, 256).is_err());
        }
        Ok(())
    }

    #[test]
    fn normalize_preserves_empty_rows_and_compacts_underflow() -> Result<()> {
        let mut x = CsrMatrix::from_sorted_rows(
            3,
            [
                vec![(0, f32::MIN_POSITIVE), (2, -f32::MAX)],
                vec![],
                vec![(0, 3.), (1, -4.)],
                vec![(1, f32::from_bits(1))],
            ],
        )?;
        let mut dense = x.to_dense(48)?;
        dense.normalize_rows();
        x.normalize_rows();
        assert_eq!(x.summary().nonzero, 4);
        assert_eq!(x.row(0)?, [(2, -1.)]);
        assert!(x.row(1)?.is_empty());
        assert_eq!(x.to_dense(48)?, dense);
        Ok(())
    }

    #[test]
    fn reject_shape_budget_and_overflow_even_outside_top_k() -> Result<()> {
        let x = CsrMatrix::from_sorted_rows(1, [[(0, 2.)]])?;
        let y = CsrMatrix::from_sorted_rows(2, [[(0, 1.), (1, -f32::MAX)]])?;
        assert!(y.mul_sparse(&x, 1024).is_err());
        assert!(x.mul_sparse(&x, 0).is_err());
        assert!(x.mul_sparse_top_k(&y, 1, 1024).is_err());
        let dense = y.to_dense(8)?;
        // Both cells are excluded, but the product must still be finite.
        assert!(x.mul_sparse_top_k_excluding(&y, &y, 1, 1024).is_err());
        assert!(x.mul_dense_top_k_excluding(&dense, &y, 1, 1024).is_err());
        let mask = CsrMatrix::from_triplets(2, 1, [])?;
        for invalid in [&mask, &y] {
            assert!(x.mul_sparse_top_k_excluding(&x, invalid, 1, 1024).is_err());
            assert!(
                x.mul_dense_top_k_excluding(&x.to_dense(4)?, invalid, 1, 1024)
                    .is_err()
            );
        }
        assert!(x.mul_sparse(&y, 1024).is_err());
        assert!(x.mul_sparse_row(0, &y, &mut [0.; 2]).is_err());
        assert!(x.mul_sparse_row(1, &x, &mut [0.]).is_err());
        assert!(x.mul_sparse_row(0, &x, &mut []).is_err());
        assert!(y.mul_sparse_row(0, &x, &mut [0.]).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "requires the pinned Lean toolchain"]
    fn lean_excludes_before_selecting_positive_scores() -> Result<()> {
        let out = std::process::Command::new("lean")
            .current_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("proofs"))
            .args(["--run", "Exclusion.lean"])
            .output()?;
        ensure!(
            out.status.success(),
            "Lean failed\n{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let text = std::str::from_utf8(&out.stdout)?;
        ensure!(text.lines().count() == 1536, "missing exclusion fixtures");
        let query = CsrMatrix::from_sorted_rows(1, [[(0, 1.)]])?;
        for line in text.lines() {
            let fields = line
                .split_whitespace()
                .map(str::parse::<i32>)
                .collect::<Result<Vec<_>, _>>()?;
            let [a, b, c, mask, k, expected @ ..] = fields.as_slice() else {
                anyhow::bail!("bad exclusion fixture: {line}");
            };
            let scores = DenseMatrix::from_flat(3, vec![*a as f32, *b as f32, *c as f32])?;
            let exclude = CsrMatrix::from_sorted_rows(
                3,
                [(0..3).map(|col| (col, ((mask >> col) & 1) as f32))],
            )?;
            let budget = 2 * size_of::<usize>() + expected.len() * size_of::<Cell>();
            let k = *k as usize;
            let dense = query.mul_dense_top_k_excluding(&scores, &exclude, k, budget)?;
            let sparse =
                query.mul_sparse_top_k_excluding(&scores.to_sparse(128)?, &exclude, k, budget)?;
            assert_eq!(dense, sparse);
            let ids = sparse.ranked_columns().next().unwrap();
            assert!(
                ids.iter().map(|&id| id as i32).eq(expected.iter().copied()),
                "{line}"
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the pinned Lean toolchain"]
    fn lean_sparse_dots_and_output_budget_match_rust() -> Result<()> {
        let out = std::process::Command::new("lean")
            .current_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("proofs"))
            .args(["--run", "Sparse.lean"])
            .output()?;
        ensure!(
            out.status.success(),
            "Lean failed\n{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let text = std::str::from_utf8(&out.stdout)?;
        ensure!(text.lines().count() == 625, "expected 625 sparse fixtures");
        for line in text.lines() {
            let fields = line
                .split_whitespace()
                .map(str::parse::<i32>)
                .collect::<Result<Vec<_>, _>>()?;
            let [a, b, c, d, x, y, bytes] = fields[..] else {
                anyhow::bail!("bad sparse fixture: {line}");
            };
            let left = CsrMatrix::from_sorted_rows(2, [[(0, a as f32), (1, b as f32)]])?;
            let right = CsrMatrix::from_sorted_rows(
                2,
                [
                    [(0, c as f32), (1, d as f32)],
                    [(0, d as f32), (1, c as f32)],
                ],
            )?;
            let budget = 2 * size_of::<usize>() + bytes as usize;
            let mut single = [f32::NAN; 2];
            left.mul_sparse_row(0, &right, &mut single)?;
            assert_eq!(single, [x as f32, y as f32]);
            let product = left.mul_sparse(&right, budget)?;
            assert_eq!(product.to_dense(8)?.row(0)?, [x as f32, y as f32]);
            assert!(left.mul_sparse(&right, budget - 1).is_err());
            let mut builder = crate::matrix::CsrBuilder::new(2, budget)?;
            builder.push_row(single.into_iter().enumerate())?;
            assert_eq!(builder.finish()?, product);
            assert!(
                crate::matrix::CsrBuilder::new(2, budget - 1)
                    .and_then(|mut b| b.push_row(single.into_iter().enumerate()))
                    .is_err()
            );
        }
        Ok(())
    }
}
