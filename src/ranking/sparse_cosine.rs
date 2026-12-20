//! Exhaustive cosine search without expanding a sparse catalog or query batch.
use super::{Entry, IndexPrecision, TopK, check_k, quantized, search::validate_ids, similarity};
use crate::matrix::{CsrMatrix, sparse_norm, validate_row};
use anyhow::{Context, Result, ensure};

mod batch;
mod explain;
mod inverted;
pub use explain::CosineTerm;
pub use inverted::{InvertedCosineIndex, PostingTile};
#[cfg(test)]
mod tests;

type Cell = (u32, f32);
type Hit = (usize, f64);

// Int8 width is capped at 65,536, so the largest column ID fits in u16.
struct Packed {
    offsets: Vec<usize>,
    cells: Vec<(u16, i8)>,
}

impl Packed {
    fn row(&self, id: usize) -> &[(u16, i8)] {
        &self.cells[self.offsets[id]..self.offsets[id + 1]]
    }
}

enum Catalog {
    F32(CsrMatrix),
    Int8(Packed),
}

/// Cosine search over an **item × feature** CSR matrix. Keep one shared
/// index and create a [`session`](Self::session) for each caller. Only
/// the current query needs a dense scratch row. To accumulate by feature
/// instead, convert once with [`Self::into_inverted`].
///
/// Use this when you want [`super::CosineIndex`] scores on sparse data,
/// including negative and zero cosines by default. To stop at the last
/// positive cosine, use [`SparseCosineSession::set_positive_only`].
/// For unnormalized f32 products, see [`CsrMatrix::search_session`].
///
/// ```
/// use tabrivet::{matrix::CsrMatrix, ranking::SparseCosineIndex};
/// let items = CsrMatrix::from_sorted_rows(4, [
///     vec![(0, 3.)], vec![(2, 1.)], vec![(0, -2.)],
/// ])?;
/// let index = SparseCosineIndex::new(items)?;
/// let mut shopper = index.session(2, 1024)?;
/// let query = [(0, 1.)];
/// assert_eq!(shopper.search(&query)?, [(0, 1.), (1, 0.)]);
/// assert_eq!(shopper.search_within(&query, &[1, 2])?, [(1, 0.), (2, -1.)]);
/// # Ok::<(), anyhow::Error>(())
/// ```
pub struct SparseCosineIndex {
    width: usize,
    norms: Vec<f64>,
    catalog: Catalog,
}

fn max_abs(row: &[Cell]) -> f32 {
    row.iter().fold(0f32, |m, &(_, x)| m.max(x.abs()))
}

// A validated, nonempty CSR row has a strictly positive maximum. Use
// the same i32 bound as dense Int8, even when no code rounds to zero.
fn pack(row: &[Cell], store: impl FnMut(u16, i8)) -> f64 {
    pack_at(row, max_abs(row), store)
}

fn pack_at(row: &[Cell], max: f32, mut store: impl FnMut(u16, i8)) -> f64 {
    let mut squared = 0i32;
    for &(j, x) in row {
        let code = quantized::code(x, max);
        if code != 0 {
            store(j as u16, code);
            squared += i32::from(code).pow(2);
        }
    }
    f64::from(squared).sqrt()
}

impl SparseCosineIndex {
    /// Take ownership of the original CSR buffers. Every product must
    /// have at least one nonzero coordinate. Norms and scores use f64.
    pub fn new(items: CsrMatrix) -> Result<Self> {
        let (rows, width) = items.shape();
        let mut norms = Vec::new();
        norms.try_reserve_exact(rows)?;
        for i in 0..rows {
            let row = items.row(i)?;
            ensure!(!row.is_empty(), "empty catalog row {i}");
            norms.push(sparse_norm(row));
        }
        Ok(Self {
            width,
            norms,
            catalog: Catalog::F32(items),
        })
    }

    /// Round products and queries independently as in
    /// [`super::CosineIndex::quantized`]. Omit codes that round to zero.
    /// Requires nonempty rows of width at most 65,536. The returned
    /// index owns its codes and does not borrow `items`.
    ///
    /// ```
    /// use tabrivet::{matrix::CsrMatrix, ranking::SparseCosineIndex};
    /// let items = CsrMatrix::from_sorted_rows(2, [vec![(0, 1.), (1, 0.001)], vec![(0, 1.)]])?;
    /// let index = SparseCosineIndex::quantized(&items)?;
    /// let mut search = index.session(1, index.session_bytes(1)?)?;
    /// // Both products become [127, 0], so the smaller ID wins.
    /// assert_eq!(search.search(&[(0, 1.)])?, [(0, 1.)]);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn quantized(items: &CsrMatrix) -> Result<Self> {
        let (rows, width) = items.shape();
        IndexPrecision::Int8.row_bytes(width)?;
        let mut norms = Vec::new();
        norms.try_reserve_exact(rows)?;
        let mut offsets = Vec::new();
        offsets.try_reserve_exact(rows + 1)?;
        let mut cells = Vec::new();
        offsets.push(0);
        for i in 0..rows {
            let row = items.row(i)?;
            ensure!(!row.is_empty(), "empty catalog row {i}");
            cells.try_reserve(row.len())?;
            norms.push(pack(row, |j, x| cells.push((j, x))));
            offsets.push(cells.len());
        }
        cells.shrink_to_fit();
        Ok(Self {
            width,
            norms,
            catalog: Catalog::Int8(Packed { offsets, cells }),
        })
    }

    /// Catalog row count and number of feature columns, including omitted zeros.
    pub fn shape(&self) -> (usize, usize) {
        (self.norms.len(), self.width)
    }

    /// Coordinate encoding for both item and query vectors.
    pub fn precision(&self) -> IndexPrecision {
        match self.catalog {
            Catalog::F32(_) => IndexPrecision::F32,
            Catalog::Int8(_) => IndexPrecision::Int8,
        }
    }

    /// Borrow the original product rows of a Float32 index, for example
    /// to build shopper profiles without keeping another catalog copy.
    /// An Int8 index holds only codes and returns `None`; keep the original
    /// matrix if you need it for [`CsrMatrix::product_session`].
    ///
    /// ```
    /// use tabrivet::{matrix::CsrMatrix, ranking::SparseCosineIndex};
    /// let items = CsrMatrix::from_sorted_rows(2, [[(0, 1.)], [(1, 1.)], [(0, 1.)]])?;
    /// let index = SparseCosineIndex::new(items)?;
    /// let mut profiles = index.float_items().unwrap().product_session(16)?;
    /// let mut search = index.session(1, 128)?;
    /// let query = profiles.normalized_row(&[(0, 3.)])?;
    /// assert_eq!(search.search_within(query, &[1, 2])?, [(2, 1.)]);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn float_items(&self) -> Option<&CsrMatrix> {
        match &self.catalog {
            Catalog::F32(items) => Some(items),
            Catalog::Int8(_) => None,
        }
    }

    /// Logical bytes for row offsets, stored column/value pairs (including
    /// padding) and f64 norms. Excludes spare capacity and caller buffers.
    pub fn storage_bytes(&self) -> usize {
        let rows = match &self.catalog {
            Catalog::F32(items) => items.summary().sparse_bytes,
            Catalog::Int8(items) => {
                size_of_val(items.offsets.as_slice()) + size_of_val(items.cells.as_slice())
            }
        };
        rows + size_of_val(self.norms.as_slice())
    }

    /// Required logical budget for one session: one query, plus heap
    /// and result slots for `min(k, catalog_rows)` hits. No catalog mask.
    pub fn session_bytes(&self, k: usize) -> Result<usize> {
        let per_cell = match self.catalog {
            Catalog::F32(_) => size_of::<f32>(),
            Catalog::Int8(_) => size_of::<i8>(),
        };
        session_bytes(k, self.norms.len(), self.width, per_cell)
    }

    /// Reserve a workspace for repeated top-`k` requests (`1..=65_536`).
    /// Check [`Self::session_bytes`] against `max_bytes` before allocating.
    /// This bounds logical buffers, separate from the index, caller inputs,
    /// allocator overhead and stack.
    pub fn session(&self, k: usize, max_bytes: usize) -> Result<SparseCosineSession<'_>> {
        let bytes = self.session_bytes(k)?;
        ensure!(
            bytes <= max_bytes,
            "sparse cosine session needs {bytes} bytes, budget is {max_bytes}"
        );
        let scan = match &self.catalog {
            Catalog::F32(items) => Scan::F32(items, scratch(self.width)?),
            Catalog::Int8(items) => Scan::Int8(items, scratch(self.width)?),
        };
        SparseCosineSession::new(scan, &self.norms, k)
    }
}

fn session_bytes(k: usize, rows: usize, slots: usize, per_slot: usize) -> Result<usize> {
    check_k(k)?;
    let selections = k.min(rows) * (size_of::<Entry<usize>>() + size_of::<Hit>());
    slots
        .checked_mul(per_slot)
        .filter(|&n| n <= isize::MAX as usize)
        .and_then(|n| n.checked_add(selections))
        .context("sparse cosine session size overflow")
}

fn validate_query(query: &[Cell], width: usize) -> Result<()> {
    ensure!(!query.is_empty(), "empty cosine query");
    validate_row(query, width)
}

fn scratch<T: Default + Clone>(width: usize) -> Result<Vec<T>> {
    let mut values = Vec::new();
    values.try_reserve_exact(width)?;
    values.resize(width, T::default());
    Ok(values)
}

enum Scan<'a> {
    F32(&'a CsrMatrix, Vec<f32>),
    Int8(&'a Packed, Vec<i8>),
    Inverted(inverted::Workspace<'a>),
}

fn expand(query: &[Cell], q: &mut [f32]) -> (f64, usize) {
    q.fill(0.);
    let mut negatives = 0;
    for &(j, x) in query {
        q[j as usize] = x;
        negatives += usize::from(x < 0.);
    }
    (sparse_norm(query), negatives)
}

fn expand_codes(query: &[Cell], q: &mut [i8]) -> f64 {
    q.fill(0);
    pack(query, |j, x| q[j as usize] = x)
}

#[inline]
fn dot(item: &[Cell], q: &[f32], negatives: usize) -> f64 {
    // Dense sum starts at -0. If any omitted product coordinate multiplies
    // a nonnegative query value, the sum of otherwise all -0 terms becomes
    // +0. A nonzero product makes the initial sign irrelevant.
    let mut value = if item.len() + negatives < q.len() {
        0.
    } else {
        -0.
    };
    for &(j, x) in item {
        value += f64::from(x) * f64::from(q[j as usize]);
    }
    value
}

#[inline]
fn dot_codes(item: &[(u16, i8)], q: &[i8]) -> f64 {
    let value: i32 = item
        .iter()
        .map(|&(j, x)| i32::from(x) * i32::from(q[j as usize]))
        .sum();
    f64::from(value)
}

/// One caller's reusable buffers. Create with [`SparseCosineIndex::session`]
/// or [`InvertedCosineIndex::session`].
/// Results borrow the session until the next mutable access. A failed
/// validation leaves the caller free to retry.
pub struct SparseCosineSession<'a> {
    scan: Scan<'a>,
    norms: &'a [f64],
    top: TopK<usize>,
    hits: Vec<Hit>,
    positive_only: bool,
}

impl<'a> SparseCosineSession<'a> {
    fn new(scan: Scan<'a>, norms: &'a [f64], k: usize) -> Result<Self> {
        let k = k.min(norms.len());
        let mut hits = Vec::new();
        hits.try_reserve_exact(k)?;
        Ok(Self {
            scan,
            norms,
            top: TopK::reserved(k)?,
            hits,
            positive_only: false,
        })
    }

    fn width(&self) -> usize {
        match &self.scan {
            Scan::F32(_, q) => q.len(),
            Scan::Int8(_, q) => q.len(),
            Scan::Inverted(work) => work.width(),
        }
    }

    /// Retained capacity in bytes for scratch space, top-k heap and output.
    pub fn buffer_bytes(&self) -> usize {
        let scratch = match &self.scan {
            Scan::F32(_, q) => q.capacity() * size_of::<f32>(),
            Scan::Int8(_, q) => q.capacity() * size_of::<i8>(),
            Scan::Inverted(work) => work.buffer_bytes(),
        };
        scratch + self.top.buffer_bytes() + self.hits.capacity() * size_of::<Hit>()
    }

    /// Keep only cosines strictly above zero in subsequent searches.
    /// Defaults to `false` (fill all available places up to `k`). Enabling
    /// this returns the exact positive prefix, possibly empty, even for
    /// signed inputs or Int8 codes. A shared coordinate alone is not enough:
    /// positive and negative contributions can cancel.
    ///
    /// Applies to both layouts, including batch and streaming methods.
    /// Changes no buffer or output budgets. [`Self::explain`] still works
    /// for excluded items. Pass `false` to restore full lists.
    ///
    /// ```
    /// use tabrivet::{matrix::CsrMatrix, ranking::SparseCosineIndex};
    /// let rows = CsrMatrix::from_sorted_rows(2, [[(0, 1.)], [(1, 1.)], [(0, -1.)]])?;
    /// let index = SparseCosineIndex::new(rows)?;
    /// let mut search = index.session(3, 256)?;
    /// let q = [(0, 1.)];
    /// search.set_positive_only(true);
    /// assert_eq!(search.search(&q)?, [(0, 1.)]);
    /// assert!(search.search_within(&q, &[1, 2])?.is_empty());
    /// search.set_positive_only(false);
    /// assert_eq!(search.search_within(&q, &[1, 2])?, [(1, 0.), (2, -1.)]);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn set_positive_only(&mut self, enabled: bool) {
        self.positive_only = enabled;
    }

    /// Search all items for a nonempty [`CsrMatrix::row`]. Supply sorted,
    /// unique, in-range feature IDs and finite nonzero weights. Omitted
    /// values mean positive zero. Higher cosine wins, then smaller item ID.
    pub fn search(&mut self, query: &[Cell]) -> Result<&[Hit]> {
        self.check_query(query)?;
        self.select_validated(query, 0..self.norms.len())
    }

    /// Rank only the given catalog rows. Use ascending, unique original
    /// IDs as in [`super::CosineIndex::search_within`]. By default returns
    /// `min(k, eligible.len())` hits, including zero and negative scores.
    /// [`Self::set_positive_only`] can shorten that list.
    /// An empty list still needs a valid query. A row index reads only
    /// eligible rows. An inverted session accumulates whole posting
    /// lists or [bounded spans](InvertedCosineIndex::tiled_session) of
    /// them, but considers only eligible IDs for selection.
    pub fn search_within(&mut self, query: &[Cell], eligible: &[usize]) -> Result<&[Hit]> {
        validate_ids(eligible, self.norms.len())?;
        self.check_query(query)?;
        self.select_validated(query, eligible.iter().copied())
    }

    fn check_query(&self, query: &[Cell]) -> Result<()> {
        validate_query(query, self.width())
    }

    // The single-row entry points check raw slices. Batch callers already
    // have canonical CSR rows and check the common ID list once.
    fn select_validated(
        &mut self,
        query: &[Cell],
        ids: impl ExactSizeIterator<Item = usize> + Clone,
    ) -> Result<&[Hit]> {
        if ids.len() == 0 {
            return Ok(&[]);
        }
        // Choose once per query so the default loop has no score filter.
        if self.positive_only {
            self.select::<true>(query, ids)?;
        } else {
            self.select::<false>(query, ids)?;
        }
        self.hits.clear();
        self.top.with_sorted(|entries| {
            self.hits.extend(entries.iter().map(|e| (e.value, e.score)));
        });
        Ok(&self.hits)
    }

    fn select<const POSITIVE: bool>(
        &mut self,
        query: &[Cell],
        ids: impl ExactSizeIterator<Item = usize> + Clone,
    ) -> Result<()> {
        self.top.clear();
        // A checked, strictly increasing list of catalog length is the
        // whole catalog. A partial list must never admit other posting IDs.
        if POSITIVE
            && ids.len() == self.norms.len()
            && let Scan::Inverted(work) = &mut self.scan
            && work.try_positive_postings(query, self.norms, &mut self.top)?
        {
            return Ok(());
        }
        let mut consider = |id: usize, product: f64, scale: f64| {
            // Both lengths are strictly positive. Test the completed dot
            // before division, never individual terms or partial sums.
            if POSITIVE && product <= 0. {
                return Ok(());
            }
            self.top.add(similarity(product, scale, self.norms[id]), id)
        };
        match &mut self.scan {
            Scan::F32(items, q) => {
                let (scale, negatives) = expand(query, q);
                let (offsets, cells) = items.csr_parts();
                for id in ids {
                    let item = &cells[offsets[id]..offsets[id + 1]];
                    consider(id, dot(item, q, negatives), scale)?;
                }
            }
            Scan::Int8(items, q) => {
                let scale = expand_codes(query, q);
                for id in ids {
                    consider(id, dot_codes(items.row(id), q), scale)?;
                }
            }
            Scan::Inverted(work) => {
                work.visit(query, ids, self.norms.len(), !POSITIVE, consider)?
            }
        }
        Ok(())
    }
}
