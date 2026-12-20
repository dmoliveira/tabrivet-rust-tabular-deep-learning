//! Store a list of original product IDs and values for each feature.
use super::{
    Catalog, Cell, IndexPrecision, Scan, SparseCosineIndex, SparseCosineSession, TopK, max_abs,
    pack_at, quantized, scratch, session_bytes, similarity, sparse_norm, validate_query,
};
use crate::matrix::{CsrMatrix, transpose_into};
use anyhow::{Result, ensure};
use std::ops::Range;

mod tiles;
pub use tiles::PostingTile;
use tiles::{accumulate, clip};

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

    // The ordinary session needs neither bound search. IDs and values
    // always use the same positions, including an empty intersection.
    fn window<const TILED: bool>(&self, j: usize, span: &Range<usize>) -> (&[u32], &[T]) {
        let (ids, values) = self.column(j);
        if !TILED {
            return (ids, values);
        }
        let range = clip(ids, span);
        (&ids[range.clone()], &values[range])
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
/// For a nonempty candidate set, the default session clears a sum per product,
/// visits the full posting lists of the encoded query and ranks the
/// eligible IDs. This can avoid reading many unrelated features. Prefer
/// the row layout for very narrow candidate lists. Use [`Self::tiled_session`]
/// to cap the sums per caller. Both layouts include zero and negative scores
/// unless [`SparseCosineSession::set_positive_only`] is enabled.
/// On selective positive-only Float32 queries covering the full catalog,
/// an untiled session can clear and rank just the IDs on the query's lists.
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

    /// Inspect the full lists for a query, before any tiling, without scoring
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
    ) -> Result<impl Iterator<Item = (u32, &'a [u32])> + Clone> {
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

    /// Return `(nonzero encoded features, whole-list posting visits)` without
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
        self.tiled_session_bytes(k, self.norms.len())
    }

    /// Budget for [`Self::tiled_session`]. Allow one sum per product in
    /// a tile (8 bytes for Float32, 4 for Int8), plus the same top-`k`
    /// storage as [`Self::session`]. `tile_products` must be positive;
    /// larger values are capped at the number of products.
    pub fn tiled_session_bytes(&self, k: usize, tile_products: usize) -> Result<usize> {
        ensure!(tile_products > 0, "expected a positive product tile width");
        let bytes = match self.columns {
            Columns::F32(..) => size_of::<f64>(),
            Columns::Int8(_) => size_of::<i32>(),
        };
        session_bytes(
            k,
            self.norms.len(),
            tile_products.min(self.norms.len()),
            bytes,
        )
    }

    /// Reserve reusable buffers for one caller. `k` is in `1..=65_536`.
    /// The budget covers [`Self::session_bytes`], separately from the
    /// index, input slices, stack and allocator overhead.
    pub fn session(&self, k: usize, max_bytes: usize) -> Result<SparseCosineSession<'_>> {
        self.tiled_session(k, self.norms.len(), max_bytes)
    }

    /// Reuse at most `tile_products` sums across the catalog. Each tile
    /// starts at the next eligible ID and covers a span of at most that
    /// width, including gaps. One heap ranks all eligible IDs, even those
    /// with no shared features. Scores and ties match [`Self::session`].
    ///
    /// A smaller tile reduces caller memory but repeats list lookups and
    /// can cost time. A width at least as large as the catalog uses the
    /// ordinary whole-list search. `max_bytes` is checked before allocation.
    ///
    /// ```
    /// use tabrivet::{matrix::CsrMatrix, ranking::SparseCosineIndex};
    /// let items = CsrMatrix::from_sorted_rows(2, [
    ///     [(0, -1.)], [(1, 1.)], [(0, 1.)], [(0, 1.)], [(1, 2.)],
    /// ])?;
    /// let words = SparseCosineIndex::new(items)?.into_inverted(256)?;
    /// let bytes = words.tiled_session_bytes(3, 2)?;
    /// let mut search = words.tiled_session(3, 2, bytes)?;
    /// let hits = search.search_within(&[(0, 1.)], &[0, 1, 3, 4])?;
    /// assert_eq!(hits, [(3, 1.), (1, 0.), (4, 0.)]);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn tiled_session(
        &self,
        k: usize,
        tile_products: usize,
        max_bytes: usize,
    ) -> Result<SparseCosineSession<'_>> {
        let bytes = self.tiled_session_bytes(k, tile_products)?;
        ensure!(
            bytes <= max_bytes,
            "inverted cosine session needs {bytes} bytes, budget is {max_bytes}"
        );
        let slots = tile_products.min(self.norms.len());
        let work = match &self.columns {
            Columns::F32(lists, negative) => Workspace::F32(lists, negative, scratch(slots)?),
            Columns::Int8(lists) => Workspace::Int8(lists, scratch(slots)?),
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
    // Unvisited products score zero and cannot enter a positive-only
    // result. Reuse the existing sums; no per-caller ID list or bitset.
    pub(super) fn try_positive_postings(
        &mut self,
        query: &[Cell],
        norms: &[f64],
        top: &mut TopK<usize>,
    ) -> Result<bool> {
        let Self::F32(lists, _, sums) = self else {
            return Ok(false);
        };
        let limit = norms.len() / 16;
        if sums.len() != norms.len() || norms.len() < 256 || query.len() > limit {
            return Ok(false);
        }
        // Distinct query columns: visits never exceed the index length.
        let mut visits = 0;
        for &(j, _) in query {
            visits += lists.column(j as usize).0.len();
            if visits > limit {
                return Ok(false);
            }
        }
        // A preceding dense, filtered or failed request can leave nonzero
        // sums. Reset all touched slots *before* the first contribution.
        let ids = || query.iter().flat_map(|&(j, _)| lists.column(j as usize).0);
        for &id in ids() {
            sums[id as usize] = 0.;
        }
        for &(j, q) in query {
            let (products, values) = lists.column(j as usize);
            for (&id, &x) in products.iter().zip(values) {
                sums[id as usize] += f64::from(x) * f64::from(q);
            }
        }
        let scale = sparse_norm(query);
        for &id in ids() {
            let i = id as usize;
            // Repeated IDs now read zero, including after cancellation.
            let dot = std::mem::take(&mut sums[i]);
            if dot > 0. {
                top.add_by_id(similarity(dot, scale, norms[i]), i)?;
            }
        }
        Ok(true)
    }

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
        ids: impl ExactSizeIterator<Item = usize> + Clone,
        products: usize,
        preserve_zero_sign: bool,
        consider: impl FnMut(usize, f64, f64) -> Result<()>,
    ) -> Result<()> {
        let slots = match self {
            Self::F32(_, _, sums) => sums.len(),
            Self::Int8(_, sums) => sums.len(),
        };
        if slots < products {
            self.scan::<true>(query, ids, preserve_zero_sign, consider)
        } else {
            self.scan::<false>(query, ids, preserve_zero_sign, consider)
        }
    }

    fn scan<const TILED: bool>(
        &mut self,
        query: &[Cell],
        ids: impl ExactSizeIterator<Item = usize> + Clone,
        preserve_zero_sign: bool,
        consider: impl FnMut(usize, f64, f64) -> Result<()>,
    ) -> Result<()> {
        match self {
            Self::F32(lists, negative, sums) => {
                let scale = sparse_norm(query);
                let needed = if preserve_zero_sign {
                    complement(query, lists.offsets.len() - 1)
                } else {
                    None
                };
                // Ascending query features give each item the original
                // multiplication and addition order, even on cancellation.
                let fill = |span: Range<usize>, scratch: &mut [f64]| {
                    for &(j, q) in query {
                        let (products, values) = lists.window::<TILED>(j as usize, &span);
                        for (&id, &x) in products.iter().zip(values) {
                            scratch[id as usize - span.start] += f64::from(x) * f64::from(q);
                        }
                    }
                    if let Some(needed) = needed {
                        for (sum, &length) in scratch.iter_mut().zip(&negative[span]) {
                            if *sum == 0. && length == needed {
                                *sum = -0.;
                            }
                        }
                    }
                    scale
                };
                accumulate::<TILED, _>(ids, sums, fill, consider)
            }
            Self::Int8(lists, sums) => {
                // Re-encode against one maximum rather than reserving a
                // second workspace proportional to the query width.
                let max = max_abs(query);
                let fill = |span: Range<usize>, scratch: &mut [i32]| {
                    pack_at(query, max, |j, q| {
                        let (products, values) = lists.window::<TILED>(j as usize, &span);
                        for (&id, &x) in products.iter().zip(values) {
                            scratch[id as usize - span.start] += i32::from(x) * i32::from(q);
                        }
                    })
                };
                accumulate::<TILED, _>(ids, sums, fill, consider)
            }
        }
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
