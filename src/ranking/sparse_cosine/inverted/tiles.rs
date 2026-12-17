//! One product range at a time, sharing a single global selection heap.
use super::{Cell, InvertedCosineIndex};
use crate::ranking::search::validate_ids;
use anyhow::{Result, ensure};
use std::ops::Range;

/// One accumulation window from [`InvertedCosineIndex::posting_tiles_within`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PostingTile {
    /// Half-open interval of original product IDs. Its length is the
    /// number of sums cleared, including any gaps in eligibility.
    pub span: Range<usize>,
    /// How many IDs in this interval compete for the global shortlist.
    pub eligible: usize,
    /// Number of encoded query features looked up, even for empty lists.
    pub lists: usize,
    /// Number of weight products added inside this interval, including gaps.
    pub visits: usize,
}

impl InvertedCosineIndex {
    /// Inspect the work of [`Self::tiled_session`] without allocating a
    /// workspace or scoring. Validates the whole query and sorted eligible
    /// IDs up front. Empty eligibility yields no tiles. Widths at least the
    /// catalog size use a single whole-catalog span, like [`Self::session`].
    ///
    /// ```
    /// use tabrivet::{matrix::CsrMatrix, ranking::SparseCosineIndex};
    /// let items = CsrMatrix::from_sorted_rows(2, [
    ///     [(0, 1.)], [(1, 1.)], [(0, 1.)], [(1, 1.)], [(0, 1.)],
    /// ])?;
    /// let words = SparseCosineIndex::new(items)?.into_inverted(256)?;
    /// let work: Vec<_> = words.posting_tiles_within(&[(0, 1.)], &[1, 3, 4], 3)?
    ///     .map(|t| (t.span, t.eligible, t.visits)).collect();
    /// // Product 2 receives a term but cannot win a place.
    /// assert_eq!(work, [(1..4, 2, 1), (4..5, 1, 1)]);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn posting_tiles_within(
        &self,
        query: &[Cell],
        eligible: &[usize],
        tile_products: usize,
    ) -> Result<impl Iterator<Item = PostingTile>> {
        ensure!(tile_products > 0, "expected a positive product tile width");
        let products = self.shape().0;
        validate_ids(eligible, products)?;
        let lists = self.posting_lists(query)?;
        let whole = tile_products >= products;
        Ok(
            tiles(eligible.iter().copied(), tile_products).map(move |(span, ids)| {
                let span = if whole { 0..products } else { span };
                let mut tile = PostingTile {
                    span,
                    eligible: ids.len(),
                    lists: 0,
                    visits: 0,
                };
                for (_, list) in lists.clone() {
                    tile.lists += 1;
                    tile.visits += if whole {
                        list.len()
                    } else {
                        clip(list, &tile.span).len()
                    };
                }
                tile
            }),
        )
    }
}

// The catalog axis is bounded by i32::MAX, including the exclusive end.
pub(super) fn clip(ids: &[u32], span: &Range<usize>) -> Range<usize> {
    let start = ids.partition_point(|&id| id < span.start as u32);
    let end = start + ids[start..].partition_point(|&id| id < span.end as u32);
    start..end
}

// Both iterator types are cheap cursors over borrowed IDs or a range.
// Save the starting cursor, so no tile needs its own ID buffer.
fn tiles(
    ids: impl ExactSizeIterator<Item = usize> + Clone,
    slots: usize,
) -> impl Iterator<Item = (Range<usize>, impl ExactSizeIterator<Item = usize>)> {
    debug_assert!(slots > 0);
    let mut rest = ids.peekable();
    std::iter::from_fn(move || {
        let &first = rest.peek()?;
        let start = rest.clone();
        let mut last = first;
        while let Some(id) = rest.next_if(|&id| id - first < slots) {
            last = id;
        }
        let count = start.len() - rest.len();
        Some((first..last + 1, start.take(count)))
    })
}

// Keep whole-list reads free of clipping and offset arithmetic. For
// tiled searches, clear only the span between the first and last IDs.
pub(super) fn accumulate<const TILED: bool, T: Copy + Default + Into<f64>>(
    ids: impl ExactSizeIterator<Item = usize> + Clone,
    sums: &mut [T],
    mut fill: impl FnMut(Range<usize>, &mut [T]) -> f64,
    mut consider: impl FnMut(usize, f64, f64) -> Result<()>,
) -> Result<()> {
    if TILED {
        for (span, candidates) in tiles(ids, sums.len()) {
            let base = span.start;
            let scratch = &mut sums[..span.len()];
            scratch.fill(T::default());
            let scale = fill(span, scratch);
            for id in candidates {
                consider(id, scratch[id - base].into(), scale)?;
            }
        }
    } else {
        sums.fill(T::default());
        let scale = fill(0..sums.len(), sums);
        for id in ids {
            consider(id, sums[id].into(), scale)?;
        }
    }
    Ok(())
}
