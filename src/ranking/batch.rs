//! Cosine neighbors for many rows, without a query × catalog matrix.
use super::{
    Coordinates, CosineIndex, TopK, check_k, dot, norm, quantized, search::Candidates, similarity,
};
use crate::Embeddings;
use anyhow::{Result, ensure};
use rayon::prelude::*;

const LANES: usize = 8;
type Column = [f64; LANES];
type Hit = (usize, f64);

// Dense and CSR callers retain the same IDs and f64 scores. Account for
// one Vec header even when no eligible items can be returned.
pub(super) fn reserve_lists(rows: usize, hits: usize, max_bytes: usize) -> Result<Vec<Vec<Hit>>> {
    debug_assert!(hits <= 65_536);
    let bytes = size_of::<Vec<Hit>>() + hits * size_of::<Hit>();
    ensure!(
        rows <= max_bytes / bytes,
        "neighbor lists exceed {max_bytes} bytes"
    );
    let mut output = Vec::new();
    output.try_reserve_exact(rows)?;
    Ok(output)
}

// Accumulate independent queries side by side, not partial sums of one
// query. Even where the compiler vectorizes this loop, each lane sees the
// same sequence of float64 operations as the single-query iterator sum.
fn dots(columns: &[Column], item: &[f32]) -> Column {
    let mut sums = [-0.; LANES];
    for (&x, column) in item.iter().zip(columns) {
        for (sum, &q) in sums.iter_mut().zip(column) {
            *sum += f64::from(x) * q;
        }
    }
    sums
}

struct Tile {
    columns: Vec<Column>,
    codes: Vec<i8>,
    lists: Vec<TopK<usize>>,
}

impl Tile {
    fn new(lanes: usize, k: usize) -> Result<Self> {
        Ok(Self {
            columns: Vec::new(),
            codes: Vec::new(),
            lists: (0..lanes).map(|_| TopK::new(k)).collect::<Result<_>>()?,
        })
    }

    // `first` is the first query's catalog ID for an item-to-item search.
    fn exact<'a>(
        &mut self,
        index: &CosineIndex,
        catalog: &[f32],
        mut rows: impl ExactSizeIterator<Item = &'a [f32]>,
        first: Option<usize>,
        candidates: &Candidates<'_>,
    ) -> Result<()> {
        let count = rows.len();
        if count == 1 {
            let top = &mut self.lists[0];
            if let Some(i) = first {
                return index.scan_other(catalog, i, top, dot);
            }
            let row = rows.next().expect("one query");
            return candidates.scan(index, catalog, row, norm(row)?, top, dot);
        }

        self.columns.resize(index.width, [0.; LANES]);
        let mut scales = [0.; LANES];
        for (lane, row) in rows.enumerate() {
            scales[lane] = match first {
                Some(i) => index.norms[i + lane],
                None => norm(row)?,
            };
            for (column, &x) in self.columns.iter_mut().zip(row) {
                column[lane] = f64::from(x);
            }
        }
        let lists = &mut self.lists[..count];
        candidates.walk(index, catalog, |id, item, length| {
            let sums = dots(&self.columns, item);
            for (lane, list) in lists.iter_mut().enumerate() {
                if first.is_none_or(|i| i + lane != id) {
                    list.add(similarity(sums[lane], scales[lane], length), id)?;
                }
            }
            Ok(())
        })
    }

    // Integer dots can reduce independent coordinates in parallel. Pack
    // just one query per worker; item-to-item search borrows its own codes.
    fn compact(
        &mut self,
        index: &CosineIndex,
        catalog: &[i8],
        queries: Option<&Embeddings>,
        ids: impl Iterator<Item = usize>,
        candidates: &Candidates<'_>,
    ) -> Result<()> {
        for (i, top) in ids.zip(&mut self.lists) {
            if let Some(queries) = queries {
                self.codes.clear();
                let scale = quantized::append(queries.row(i)?, &mut self.codes)?;
                candidates.scan(index, catalog, &self.codes, scale, top, quantized::dot)?;
            } else {
                index.scan_other(catalog, i, top, quantized::dot)?;
            }
        }
        Ok(())
    }
}

impl CosineIndex {
    /// `(catalog row, cosine)` lists in query order. Like [`Self::search`],
    /// returns up to `k` hits per query, including ties and negative scores.
    /// Earlier catalog rows win ties. All query vectors must be nonzero.
    ///
    /// `max_bytes` bounds logical output storage: one `Vec` header per query
    /// plus `min(k, catalog rows)` pairs each. To process the lists without
    /// keeping them all, use [`Self::search_each`].
    ///
    /// ```
    /// use tabrivet::{Embeddings, ranking::CosineIndex};
    /// let books = CosineIndex::new([[1., 0.], [0., 1.], [1., 0.]])?;
    /// let readers = Embeddings::from_flat(2, vec![2., 0., 0., 3.])?;
    /// let matches = books.search_batch(&readers, 2, 1024)?;
    /// assert_eq!(matches[0], [(0, 1.), (2, 1.)]);
    /// assert_eq!(matches[1], [(1, 1.), (0, 0.)]);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn search_batch(
        &self,
        queries: &Embeddings,
        k: usize,
        max_bytes: usize,
    ) -> Result<Vec<Vec<Hit>>> {
        self.collect_hits(queries, &self.catalog(), k, max_bytes)
    }

    /// Collect [`Self::search_within`] results in query order, scoring the
    /// same eligible catalog rows for every query. As in [`Self::search_batch`],
    /// `max_bytes` bounds the logical output, separate from worker scratch.
    /// Budget one `Vec` header and `min(k, eligible.len())` pairs per query.
    /// An empty ID list still needs the headers.
    ///
    /// ```
    /// use tabrivet::{Embeddings, ranking::CosineIndex};
    /// let books = CosineIndex::quantized([[1., 0.], [1., 1.], [0., 1.]])?;
    /// let readers = Embeddings::from_flat(2, vec![1., 0., 0., 1.])?;
    /// let lists = books.search_batch_within(&readers, &[0, 2], 1, 256)?;
    /// assert_eq!(lists, [vec![(0, 1.)], vec![(2, 1.)]]);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn search_batch_within(
        &self,
        queries: &Embeddings,
        eligible: &[usize],
        k: usize,
        max_bytes: usize,
    ) -> Result<Vec<Vec<Hit>>> {
        self.collect_hits(queries, &self.candidates(eligible)?, k, max_bytes)
    }

    fn collect_hits(
        &self,
        queries: &Embeddings,
        candidates: &Candidates<'_>,
        k: usize,
        max_bytes: usize,
    ) -> Result<Vec<Vec<Hit>>> {
        self.check_queries(queries, k)?;
        let mut output = reserve_lists(queries.shape().0, k.min(candidates.len()), max_bytes)?;
        self.visit(Some(queries), None, candidates, k, |_, hits| {
            output.push(hits.to_vec());
            Ok(())
        })?;
        Ok(output)
    }

    /// Stream the same best-first hits as [`Self::search_batch`] on the
    /// caller's thread. `emit` receives the zero-based query ID and a
    /// borrowed shortlist. Returning an error stops delivery immediately.
    ///
    /// With [`Self::with_threads`], workers process different queries.
    /// Each worker packs at most 64 KiB of query coordinates and buffers at
    /// most `max(k, 8192)` heap entries. Oversized rows and long lists use
    /// single-query scans. An [int8 index](Self::quantized) uses one packed
    /// row per worker and returns approximate scores. The caller reuses a buffer of up to `k` pairs.
    /// `k` must be 1–65,536.
    pub fn search_each(
        &self,
        queries: &Embeddings,
        k: usize,
        emit: impl FnMut(usize, &[Hit]) -> Result<()>,
    ) -> Result<()> {
        self.check_queries(queries, k)?;
        self.visit(Some(queries), None, &self.catalog(), k, emit)
    }

    /// Stream [`Self::search_batch_within`] without storing all lists.
    /// `eligible` selects **catalog rows** for every query, unlike the query
    /// IDs of [`Self::search_selected_each`]. Supply strictly increasing
    /// original IDs. For a different list per query, use [`Self::search_within`].
    ///
    /// Validate the IDs once and check every query before the first callback.
    /// An empty slice emits one empty list per query. Delivery is in query
    /// order on the caller's thread and stops on the first callback error.
    /// Worker scratch follows [`Self::search_each`] with the heap limit
    /// reduced to `min(k, eligible.len())` per query.
    pub fn search_each_within(
        &self,
        queries: &Embeddings,
        eligible: &[usize],
        k: usize,
        emit: impl FnMut(usize, &[Hit]) -> Result<()>,
    ) -> Result<()> {
        let candidates = self.candidates(eligible)?;
        self.check_queries(queries, k)?;
        self.visit(Some(queries), None, &candidates, k, emit)
    }

    /// Search only the requested zero-based query IDs, without copying their
    /// matrix. The callback receives the original ID, in selection order,
    /// including repeats. An empty selection produces no callbacks. All
    /// selected rows must exist and be nonzero; other rows are ignored.
    ///
    /// ```
    /// use tabrivet::{Embeddings, ranking::CosineIndex};
    /// let index = CosineIndex::new([[1., 0.], [0., 1.]])?;
    /// let rows = Embeddings::from_flat(2, vec![2., 0., 0., 0., 0., 3.])?;
    /// let mut matches = Vec::new();
    /// index.search_selected_each(&rows, &[2, 0], 1, |id, hits| {
    ///     matches.push((id, hits[0].0));
    ///     Ok(())
    /// })?;
    /// assert_eq!(matches, [(2, 1), (0, 0)]);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn search_selected_each(
        &self,
        queries: &Embeddings,
        ids: &[usize],
        k: usize,
        emit: impl FnMut(usize, &[Hit]) -> Result<()>,
    ) -> Result<()> {
        check_k(k)?;
        ensure!(queries.width() == self.width, "embedding width mismatch");
        for &id in ids {
            ensure!(
                queries.row(id)?.iter().any(|&x| x != 0.),
                "expected a finite, nonzero embedding in query {id}"
            );
        }
        if ids.is_empty() {
            return Ok(());
        }
        self.visit(Some(queries), Some(ids), &self.catalog(), k, emit)
    }

    fn check_queries(&self, queries: &Embeddings, k: usize) -> Result<()> {
        check_k(k)?;
        ensure!(queries.width() == self.width, "embedding width mismatch");
        // DenseMatrix guarantees finite components. Reject zero rows before
        // any callback, without materializing a second array of query norms.
        ensure!(
            queries.rows().all(|r| r.iter().any(|&x| x != 0.)),
            "expected a finite, nonzero embedding"
        );
        Ok(())
    }

    /// Find the nearest **other** catalog rows for every item. Skips each
    /// row's own ID before selection, keeping other rows with equal vectors.
    /// A one-row catalog emits one empty list. Callbacks and scratch bounds
    /// are as in [`Self::search_each`]. A full catalog pass is quadratic in
    /// the number of rows; it does not store a square similarity matrix.
    ///
    /// ```
    /// use tabrivet::ranking::CosineIndex;
    /// let books = CosineIndex::new([[1., 0.], [1., 0.], [-1., 0.]])?;
    /// let mut pairs = Vec::new();
    /// books.related_each(1, |id, hits| {
    ///     pairs.push((id, hits[0].0));
    ///     Ok(())
    /// })?;
    /// assert_eq!(pairs, [(0, 1), (1, 0), (2, 0)]);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn related_each(
        &self,
        k: usize,
        emit: impl FnMut(usize, &[Hit]) -> Result<()>,
    ) -> Result<()> {
        check_k(k)?;
        self.visit(None, None, &self.catalog(), k, emit)
    }

    fn visit(
        &self,
        queries: Option<&Embeddings>,
        ids: Option<&[usize]>,
        candidates: &Candidates<'_>,
        k: usize,
        mut emit: impl FnMut(usize, &[Hit]) -> Result<()>,
    ) -> Result<()> {
        let rows = ids.map_or_else(
            || queries.map_or(self.norms.len(), |q| q.shape().0),
            <[usize]>::len,
        );
        let id = |i: usize| ids.map_or(i, |selected| selected[i]);
        let k = k.min(candidates.len());
        if k == 0 {
            return (0..rows).try_for_each(|i| emit(id(i), &[]));
        }
        let threads = self.pool.as_ref().map_or(1, |p| p.current_num_threads());
        let lanes = if self.width > 1024 || k > 1024 {
            1
        } else if matches!(self.vectors, Coordinates::Int8(_)) {
            // No cross-query vectorization here: spread even short batches
            // over the available workers instead of queueing eight on one.
            LANES.min(rows.div_ceil(threads))
        } else {
            LANES.min(rows)
        };
        let workers = threads
            .min(rows.div_ceil(lanes))
            .min((1 << 20) / (lanes * k));
        let mut tiles = (0..workers)
            .map(|_| Tile::new(lanes, k))
            .collect::<Result<Vec<_>>>()?;
        let mut hits = Vec::new();
        let block = workers * lanes;
        for base in (0..rows).step_by(block) {
            let count = block.min(rows - base);
            let active = &mut tiles[..count.div_ceil(lanes)];
            let search = |(i, tile): (usize, &mut Tile)| {
                let start = base + i * lanes;
                let end = (start + lanes).min(rows);
                let ids = (start..end).map(id);
                match &self.vectors {
                    Coordinates::F32(catalog) => {
                        let flat = queries.map_or(catalog.as_slice(), Embeddings::as_flat);
                        let inputs = ids.map(|i| {
                            let offset = i * self.width;
                            &flat[offset..offset + self.width]
                        });
                        tile.exact(
                            self,
                            catalog,
                            inputs,
                            queries.is_none().then_some(start),
                            candidates,
                        )
                    }
                    Coordinates::Int8(catalog) => {
                        tile.compact(self, catalog, queries, ids, candidates)
                    }
                }
            };
            if let Some(pool) = &self.pool
                && active.len() > 1
            {
                pool.install(|| active.par_iter_mut().enumerate().try_for_each(search))?;
            } else {
                search((0, &mut active[0]))?;
            }
            let lists = active.iter_mut().flat_map(|t| &mut t.lists);
            for (offset, list) in lists.take(count).enumerate() {
                list.with_sorted(|entries| {
                    hits.clear();
                    hits.extend(entries.iter().map(|e| (e.value, e.score)));
                    emit(id(base + offset), &hits)
                })?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ranking::neighbors;

    fn bits(hits: &[Hit]) -> Vec<(usize, u64)> {
        hits.iter().map(|&(i, s)| (i, s.to_bits())).collect()
    }

    #[test]
    fn ordered_scans_match_single_queries_across_tiles_and_worker_tails() -> Result<()> {
        // Repeated rows, cancellation, signed zero and very different scales.
        let values = [
            1.,
            -1.,
            -0.,
            0.,
            f32::MAX,
            f32::from_bits(1),
            -1e-17,
            3.5,
            1e20,
        ];
        for (width, rows, k) in [
            (1, 73, 4),
            (13, 65, 9),
            (96, 35, 62),
            (1024, 8, 4),
            (1025, 3, 5),
        ] {
            let vectors = (0..rows)
                .flat_map(|i| {
                    (0..width).map(move |j| {
                        if j == 0 {
                            if i % 2 == 0 { 1. } else { -1. }
                        } else {
                            values[(i * 7 + j * j + j * i) % values.len()]
                        }
                    })
                })
                .collect();
            let queries = Embeddings::from_flat(width, vectors)?;
            let catalog = queries.rows().take(37).collect::<Vec<_>>();
            let expected = queries
                .rows()
                .map(|q| {
                    Ok(neighbors(q, &catalog, k)?
                        .into_iter()
                        .map(|(id, s)| (id as usize, s.to_bits()))
                        .collect::<Vec<_>>())
                })
                .collect::<Result<Vec<_>>>()?;
            for threads in [1, 4] {
                let index = CosineIndex::new(&catalog)?.with_threads(threads)?;
                let caller = std::thread::current().id();
                let mut seen = 0;
                index.search_each(&queries, k, |i, hits| {
                    assert_eq!(std::thread::current().id(), caller);
                    assert_eq!(i, seen);
                    assert_eq!(bits(hits), expected[i]);
                    seen += 1;
                    Ok(())
                })?;
                assert_eq!(seen, rows);
            }
        }
        Ok(())
    }

    #[test]
    fn selected_rows_keep_original_ids_and_validate_before_delivery() -> Result<()> {
        let index = CosineIndex::new([[1., 2.], [3., -1.], [1., 2.]])?.with_threads(4)?;
        let queries = Embeddings::from_flat(2, vec![0., 0., 1., -2., 0., 3., -4., 2.])?;
        let mut selected = [3, 1, 2, 1, 3].repeat(13);
        let mut calls = 0;
        index.search_selected_each(&queries, &selected, 2, |i, hits| {
            assert_eq!(i, selected[calls]);
            assert_eq!(bits(hits), bits(&index.search(queries.row(i)?, 2)?));
            calls += 1;
            Ok(())
        })?;
        assert_eq!(calls, selected.len());
        index.search_selected_each(&queries, &[], 2, |_, _| panic!())?;
        for bad in [0, 4, usize::MAX] {
            selected.push(bad);
            assert!(
                index
                    .search_selected_each(&queries, &selected, 2, |_, _| panic!())
                    .is_err()
            );
            selected.pop();
        }
        Ok(())
    }

    #[test]
    fn exclude_by_id_before_ranking_even_when_self_is_not_the_first_tie() -> Result<()> {
        for count in [1, 2, 8, 33, 67] {
            let rows = (0..count)
                .map(|i| [1., (i % 5) as f32 - 2.])
                .collect::<Vec<_>>();
            let index = CosineIndex::new(&rows)?.with_threads(4)?;
            for k in [1, 9, 65_536] {
                let mut seen = 0;
                index.related_each(k, |i, hits| {
                    assert_eq!(i, seen);
                    let mut expected = index.search(&rows[i], count)?;
                    expected.retain(|&(id, _)| id != i);
                    expected.truncate(k);
                    assert_eq!(bits(hits), bits(&expected));
                    seen += 1;
                    Ok(())
                })?;
                assert_eq!(seen, count);
            }
        }
        Ok(())
    }

    #[test]
    fn long_lists_keep_negative_matches_and_respect_the_exact_output_budget() -> Result<()> {
        let index = CosineIndex::new((0..1025).map(|_| [-1.]))?.with_threads(3)?;
        let q = Embeddings::from_flat(1, vec![1.; 5])?;
        let bytes = 5 * (size_of::<Vec<Hit>>() + 1025 * size_of::<Hit>());
        assert!(index.search_batch(&q, 65_536, bytes - 1).is_err());
        let lists = index.search_batch(&q, 65_536, bytes)?;
        let expected: Vec<_> = (0..1025).map(|i| (i, -1.)).collect();
        assert_eq!(lists, vec![expected; 5]);
        Ok(())
    }

    #[test]
    fn validate_before_delivery_and_stop_on_the_first_callback_error() -> Result<()> {
        let index = CosineIndex::new([[1., 0.]])?.with_threads(3)?;
        let queries = Embeddings::from_flat(2, vec![1.; 100])?;
        let wrong_width = Embeddings::from_flat(1, vec![1.])?;
        let mut values = queries.as_flat().to_vec();
        values.extend([0., -0.]);
        let zero = Embeddings::from_flat(2, values)?;
        for (q, k) in [
            (&zero, 1),
            (&wrong_width, 1),
            (&queries, 0),
            (&queries, 65_537),
        ] {
            assert!(index.search_each(q, k, |_, _| panic!()).is_err());
        }
        assert!(index.related_each(0, |_, _| panic!()).is_err());
        let mut ids = vec![];
        let error = index
            .search_each(&queries, 1, |id, _| {
                ids.push(id);
                ensure!(id != 9, "enough");
                Ok(())
            })
            .unwrap_err();
        assert_eq!(error.to_string(), "enough");
        assert_eq!(ids, (0..10).collect::<Vec<_>>());
        Ok(())
    }

    #[test]
    #[ignore = "requires the pinned Lean toolchain"]
    fn lean_eight_lane_dot_products_match_rust() -> Result<()> {
        let out = std::process::Command::new("lean")
            .current_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("proofs"))
            .args(["--run", "Tile.lean"])
            .output()?;
        ensure!(
            out.status.success(),
            "Lean failed\n{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let text = std::str::from_utf8(&out.stdout)?;
        assert_eq!(text.lines().count(), 24);
        for (i, line) in text.lines().enumerate() {
            let fields = line
                .split_ascii_whitespace()
                .map(str::parse::<i32>)
                .collect::<Result<Vec<_>, _>>()?;
            let width = [1, 2, 3, 13, 32, 96][i / 4];
            assert_eq!(fields[0] as usize, width);
            assert_eq!(fields.len(), 1 + (LANES + 1) * width + LANES);
            let (inputs, expected) = fields[1..].split_at((LANES + 1) * width);
            let mut item = vec![];
            let mut columns = vec![];
            for col in inputs.as_chunks::<{ LANES + 1 }>().0 {
                item.push(col[0] as f32);
                columns.push(std::array::from_fn(|j| f64::from(col[j + 1])));
            }
            assert_eq!(
                dots(&columns, &item),
                std::array::from_fn(|j| f64::from(expected[j]))
            );
        }
        Ok(())
    }
}
