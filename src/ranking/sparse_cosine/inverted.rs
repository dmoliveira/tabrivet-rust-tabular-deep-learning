//! Store a list of original product IDs and values for each feature.
use super::{
    Catalog, Cell, IndexPrecision, Scan, SparseCosineIndex, SparseCosineSession, max_abs, pack,
    pack_at, quantized, scratch, session_bytes, sparse_norm, validate_query,
};
use crate::matrix::{CsrMatrix, transpose_into};
use anyhow::{Result, ensure};

// Separate arrays avoid padding each (u32, i8) up to eight bytes.
pub(super) struct Lists<T> {
    offsets: Vec<usize>,
    ids: Vec<u32>,
    values: Vec<T>,
}

impl<T: Copy + Default> Lists<T> {
    fn build<J: Copy + Into<u32>>(
        width: usize,
        rows: &[usize],
        entries: &[(J, T)],
    ) -> Result<Self> {
        let mut ids = scratch(entries.len())?;
        let mut values = scratch(entries.len())?;
        let offsets = transpose_into(width, rows, entries, |p, id, x| {
            ids[p] = id;
            values[p] = x;
        })?;
        Ok(Self {
            offsets,
            ids,
            values,
        })
    }

    fn column(&self, j: usize) -> (&[u32], &[T]) {
        let span = self.offsets[j]..self.offsets[j + 1];
        (&self.ids[span.clone()], &self.values[span])
    }

    fn get(&self, j: u32, id: usize) -> Option<T> {
        let (ids, values) = self.column(j as usize);
        ids.binary_search(&(id as u32)).ok().map(|p| values[p])
    }

    fn bytes(&self) -> usize {
        size_of_val(self.offsets.as_slice())
            + size_of_val(self.ids.as_slice())
            + size_of_val(self.values.as_slice())
    }
}

enum Columns {
    F32(Lists<f32>, Vec<u32>),
    Int8(Lists<i8>),
}

/// A feature-first layout of a [`SparseCosineIndex`]. Convert once with
/// [`SparseCosineIndex::into_inverted`]. Reuse the same search, batch,
/// streaming and explanation methods through [`Self::session`].
///
/// For a nonempty candidate set, one search clears a sum per product,
/// visits the full posting lists of the encoded query and ranks the
/// eligible IDs. This can avoid reading many unrelated features. Prefer
/// the row layout for very narrow candidate lists or when the per-caller
/// sums would be too large. Both layouts include zero and negative scores
/// unless [`SparseCosineSession::set_positive_only`] is enabled.
pub struct InvertedCosineIndex {
    columns: Columns,
    norms: Vec<f64>,
}

impl SparseCosineIndex {
    /// Logical bytes for the converted index, including norms. Checks
    /// sizes without allocating the feature offsets or any posting list.
    pub fn inverted_bytes(&self) -> Result<usize> {
        let (cells, per_cell, per_row) = match &self.catalog {
            Catalog::F32(items) => (items.csr_parts().1.len(), 8, 12),
            Catalog::Int8(items) => (items.cells.len(), 5, 8),
        };
        let bytes = (self.width as u64 + 1) * size_of::<usize>() as u64
            + self.norms.len() as u64 * per_row
            + cells as u64 * per_cell;
        ensure!(bytes <= isize::MAX as u64, "inverted index size overflow");
        Ok(bytes as usize)
    }

    /// Group the stored weights or codes by feature without rounding them
    /// again. Retain original product IDs and norms. Check `max_bytes`
    /// against [`Self::inverted_bytes`] before allocating. This limits
    /// the new index, excluding allocator overhead and the original rows,
    /// which coexist with it during conversion. To reuse Float32 product
    /// rows for projection, use [`Self::into_inverted_with_items`].
    ///
    /// ```
    /// use tabrivet::{matrix::CsrMatrix, ranking::SparseCosineIndex};
    /// let items = CsrMatrix::from_sorted_rows(3, [
    ///     vec![(0, 1.)], vec![(2, -1.)], vec![(2, 1.)],
    /// ])?;
    /// let rows = SparseCosineIndex::new(items)?;
    /// let bytes = rows.inverted_bytes()?;
    /// let words = rows.into_inverted(bytes)?;
    /// assert_eq!(words.storage_bytes(), bytes);
    /// let q = [(2, 1.)];
    /// assert_eq!(words.posting_counts(&q)?, (1, 2));
    /// let mut s = words.session(2, words.session_bytes(2)?)?;
    /// assert_eq!(s.search(&q)?, [(2, 1.), (0, 0.)]);
    /// assert_eq!(s.search_within(&q, &[0, 1])?, [(0, 0.), (1, -1.)]);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn into_inverted(self, max_bytes: usize) -> Result<InvertedCosineIndex> {
        Ok(self.into_inverted_with_items(max_bytes)?.0)
    }

    /// As [`Self::into_inverted`], but return the original Float32 matrix
    /// alongside the new index without copying its buffers. Use these rows
    /// to project new queries while searching the posting lists. As with
    /// [`Self::float_items`], Int8 returns `None`: keep the matrix passed to
    /// [`Self::quantized`]. The budget covers only the new index.
    ///
    /// ```
    /// use tabrivet::{matrix::CsrMatrix, ranking::SparseCosineIndex};
    /// let products = CsrMatrix::from_sorted_rows(2, [[(0, 2.)], [(1, 1.)], [(0, 1.)]])?;
    /// let rows = SparseCosineIndex::new(products)?;
    /// let bytes = rows.inverted_bytes()?;
    /// let (words, original) = rows.into_inverted_with_items(bytes)?;
    /// let items = original.unwrap();
    /// let mut profiles = items.product_session(16)?;
    /// let query = profiles.normalized_row(&[(0, 2.)])?;
    /// let mut search = words.session(1, words.session_bytes(1)?)?;
    /// assert_eq!(search.search_within(query, &[1, 2])?, [(2, 1.)]);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn into_inverted_with_items(
        self,
        max_bytes: usize,
    ) -> Result<(InvertedCosineIndex, Option<CsrMatrix>)> {
        let bytes = self.inverted_bytes()?;
        ensure!(
            bytes <= max_bytes,
            "inverted index needs {bytes} bytes, budget is {max_bytes}"
        );
        let (columns, original) = match self.catalog {
            Catalog::F32(items) => {
                let (rows, entries) = items.csr_parts();
                let mut negative = scratch(self.norms.len())?;
                for (len, range) in negative.iter_mut().zip(rows.windows(2)) {
                    let row = &entries[range[0]..range[1]];
                    if row.iter().all(|&(_, x)| x < 0.) {
                        *len = row.len() as u32;
                    }
                }
                let lists = Lists::build(self.width, rows, entries)?;
                (Columns::F32(lists, negative), Some(items))
            }
            Catalog::Int8(items) => (
                Columns::Int8(Lists::build(self.width, &items.offsets, &items.cells)?),
                None,
            ),
        };
        let index = InvertedCosineIndex {
            columns,
            norms: self.norms,
        };
        Ok((index, original))
    }
}

impl InvertedCosineIndex {
    /// Original `(products, features)` shape, including empty features.
    pub fn shape(&self) -> (usize, usize) {
        let offsets = match &self.columns {
            Columns::F32(lists, _) => &lists.offsets,
            Columns::Int8(lists) => &lists.offsets,
        };
        (self.norms.len(), offsets.len() - 1)
    }

    /// Encoding inherited from the original row index.
    pub fn precision(&self) -> IndexPrecision {
        match self.columns {
            Columns::F32(..) => IndexPrecision::F32,
            Columns::Int8(_) => IndexPrecision::Int8,
        }
    }

    /// Bytes in the offsets, IDs, weights or codes, norms and Float32
    /// sign records. Excludes spare capacity and caller buffers.
    pub fn storage_bytes(&self) -> usize {
        let bytes = match &self.columns {
            Columns::F32(lists, negative) => lists.bytes() + size_of_val(negative.as_slice()),
            Columns::Int8(lists) => lists.bytes(),
        };
        bytes + size_of_val(self.norms.as_slice())
    }

    /// Inspect the lists a nonempty search would visit, without scoring
    /// or allocating a session. Each pair holds a query column and a
    /// borrowed slice of original product IDs, both in ascending order.
    /// Lists include ineligible products and can be empty. Int8 omits
    /// features and product coordinates rounded to zero.
    ///
    /// The entire query is validated before returning the iterator.
    /// Stop at any time or keep the slices while the index lives.
    /// A product on several lists contributes several terms to its dot
    /// product. A product on no list can still win with a zero score.
    ///
    /// ```
    /// use tabrivet::{matrix::CsrMatrix, ranking::SparseCosineIndex};
    /// let items = CsrMatrix::from_sorted_rows(4, [
    ///     vec![(0, 1.), (2, -2.)], vec![(1, 1.)], vec![(2, 3.)],
    /// ])?;
    /// let words = SparseCosineIndex::new(items)?.into_inverted(256)?;
    /// let query = [(0, 1.), (2, 4.), (3, 3.)];
    /// let lists: Vec<_> = words.posting_lists(&query)?.collect();
    /// assert_eq!(lists, [(0, &[0][..]), (2, &[0, 2]), (3, &[])]);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn posting_lists<'a>(
        &'a self,
        query: &[Cell],
    ) -> Result<impl Iterator<Item = (u32, &'a [u32])>> {
        validate_query(query, self.shape().1)?;
        let (offsets, ids, max) = match &self.columns {
            Columns::F32(lists, _) => (&lists.offsets, &lists.ids, None),
            Columns::Int8(lists) => (&lists.offsets, &lists.ids, Some(max_abs(query))),
        };
        Ok(query.iter().filter_map(move |&(column, x)| {
            if max.is_some_and(|m| quantized::code(x, m) == 0) {
                return None;
            }
            let j = column as usize;
            Some((column, &ids[offsets[j]..offsets[j + 1]]))
        }))
    }

    /// Return `(nonzero encoded features, posting visits)` without
    /// scoring. A product counts once per shared feature, including
    /// products outside any candidate list. Int8 skips rounded zeros.
    pub fn posting_counts(&self, query: &[Cell]) -> Result<(usize, usize)> {
        Ok(self
            .posting_lists(query)?
            .fold((0, 0), |(n, visits), (_, ids)| (n + 1, visits + ids.len())))
    }

    /// One f64 sum per product for Float32, or one i32 sum for Int8,
    /// plus the heap and results for `min(k, products)` hits.
    pub fn session_bytes(&self, k: usize) -> Result<usize> {
        let bytes = match self.columns {
            Columns::F32(..) => size_of::<f64>(),
            Columns::Int8(_) => size_of::<i32>(),
        };
        session_bytes(k, self.norms.len(), self.norms.len(), bytes)
    }

    /// Reserve reusable buffers for one caller. `k` is in `1..=65_536`.
    /// The budget covers [`Self::session_bytes`], separately from the
    /// index, input slices, stack and allocator overhead.
    pub fn session(&self, k: usize, max_bytes: usize) -> Result<SparseCosineSession<'_>> {
        let bytes = self.session_bytes(k)?;
        ensure!(
            bytes <= max_bytes,
            "inverted cosine session needs {bytes} bytes, budget is {max_bytes}"
        );
        let work = match &self.columns {
            Columns::F32(lists, negative) => {
                Workspace::F32(lists, negative, scratch(self.norms.len())?)
            }
            Columns::Int8(lists) => Workspace::Int8(lists, scratch(self.norms.len())?),
        };
        SparseCosineSession::new(Scan::Inverted(work), &self.norms, k)
    }
}

pub(super) enum Workspace<'a> {
    F32(&'a Lists<f32>, &'a [u32], Vec<f64>),
    Int8(&'a Lists<i8>, Vec<i32>),
}

// Only disjoint supports can yield -0. All present values must be
// negative and the two supports must cover the width (ZeroSign.lean).
// For two all-negative vectors any shared term is strictly positive
// even at f32::from_bits(1), since we multiply in f64. Thus a zero sum
// suffices to establish disjointness in this case.
fn complement(query: &[Cell], width: usize) -> Option<u32> {
    (query.len() < width && query.iter().all(|&(_, x)| x < 0.))
        .then_some((width - query.len()) as u32)
}

impl Workspace<'_> {
    pub(super) fn width(&self) -> usize {
        match self {
            Self::F32(lists, ..) => lists.offsets.len() - 1,
            Self::Int8(lists, _) => lists.offsets.len() - 1,
        }
    }

    pub(super) fn buffer_bytes(&self) -> usize {
        match self {
            Self::F32(_, _, sums) => sums.capacity() * size_of::<f64>(),
            Self::Int8(_, sums) => sums.capacity() * size_of::<i32>(),
        }
    }

    pub(super) fn visit(
        &mut self,
        query: &[Cell],
        ids: impl Iterator<Item = usize>,
        preserve_zero_sign: bool,
        mut consider: impl FnMut(usize, f64, f64) -> Result<()>,
    ) -> Result<()> {
        match self {
            Self::F32(lists, negative, sums) => {
                sums.fill(0.);
                // Ascending query features give each item the original
                // multiplication and addition order, even on cancellation.
                for &(j, q) in query {
                    let (products, values) = lists.column(j as usize);
                    for (&id, &x) in products.iter().zip(values) {
                        sums[id as usize] += f64::from(x) * f64::from(q);
                    }
                }
                if preserve_zero_sign
                    && let Some(needed) = complement(query, lists.offsets.len() - 1)
                {
                    for (sum, &length) in sums.iter_mut().zip(*negative) {
                        if *sum == 0. && length == needed {
                            *sum = -0.;
                        }
                    }
                }
                let scale = sparse_norm(query);
                for id in ids {
                    consider(id, sums[id], scale)?;
                }
            }
            Self::Int8(lists, sums) => {
                sums.fill(0);
                let scale = pack(query, |j, q| {
                    let (products, values) = lists.column(j as usize);
                    for (&id, &x) in products.iter().zip(values) {
                        sums[id as usize] += i32::from(x) * i32::from(q);
                    }
                });
                for id in ids {
                    consider(id, f64::from(sums[id]), scale)?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn explain(
        &self,
        query: &[Cell],
        id: usize,
        mut term: impl FnMut(u32, f64, f64, f64) -> Result<()>,
    ) -> Result<(f64, f64)> {
        match self {
            Self::F32(lists, negative, _) => {
                let scale = sparse_norm(query);
                let mut sum = 0.;
                for &(j, q) in query {
                    if let Some(x) = lists.get(j, id) {
                        sum += f64::from(x) * f64::from(q);
                        term(j, f64::from(x), f64::from(q), scale)?;
                    }
                }
                if sum == 0. && complement(query, self.width()) == Some(negative[id]) {
                    sum = -0.;
                }
                Ok((sum, scale))
            }
            Self::Int8(lists, _) => {
                let max = max_abs(query);
                let scale = pack_at(query, max, |_, _| {});
                let mut sum = 0i32;
                for &(j, q) in query {
                    let q = quantized::code(q, max);
                    if q != 0
                        && let Some(x) = lists.get(j, id)
                    {
                        sum += i32::from(x) * i32::from(q);
                        term(j, f64::from(x), f64::from(q), scale)?;
                    }
                }
                Ok((f64::from(sum), scale))
            }
        }
    }
}
