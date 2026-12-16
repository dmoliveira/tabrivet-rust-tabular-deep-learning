//! Reuse a catalog, its inverted index and a behavioral graph. Fuse a
//! query's two lists before moving on, instead of storing either matrix.
mod query;
mod within;

use super::{
    Cell, CsrMatrix, Output, Positions,
    candidates::{CandidateTable, Candidates},
    fusion, highest_first, keep_positive, length, output_limit,
    source::{Source, rank_key},
    validate_k, validate_row,
};
use crate::model;
use anyhow::{Context, Result, ensure};
pub use query::HybridQuery;
use rayon::prelude::*;

// See proofs/Workers.lean for per-lane row and pair bounds, including tails.
fn block_size(workers: usize, k: usize) -> usize {
    workers * (8192 / k).clamp(1, 64)
}

/// Search item features and a neighborhood graph together. Each query is
/// a sparse row of item weights, for example the number of days purchased.
/// Use [`HybridQuery`] to give the two searches different signals.
/// The graph can come from a different, earlier set of shoppers. Only the
/// **item order** must match. Rebuild it when the reference history changes.
///
/// ```
/// use tabrivet::{features::Tfidf, matrix::{CsrMatrix, HybridIndex}};
/// let names = ["red mug", "green mug", "teapot"];
/// let items = Tfidf::fit(names, 64)?.transform(names)?;
/// let past = CsrMatrix::from_sorted_rows(3, [[(0, 1.), (2, 1.)]])?;
/// let graph = past.presence_neighbors(10, 1, 1024)?;
/// let index = HybridIndex::new(items, graph, 4096)?.with_threads(2)?;
/// let queries = CsrMatrix::from_triplets(2, 3, [(0, 0, 1.)])?;
/// let hits = index.search(&queries, 3, 1024)?;
/// // Mug 0 and teapot 2 tie for first; then the other mug.
/// assert!(hits.ranked_columns().eq([vec![0, 2, 1], vec![]]));
/// # Ok::<(), anyhow::Error>(())
/// ```
pub struct HybridIndex {
    items: CsrMatrix,
    inverted: CsrMatrix,
    graph: CsrMatrix,
    weights: [f32; 2],
    constant: u16,
    exclude_seen: bool,
    pool: model::Pool,
}

impl HybridIndex {
    /// Take item × feature vectors and an item × item graph. Keep both as
    /// supplied. Use unit-length vectors (e.g. [`crate::features::Tfidf`])
    /// for cosine search. `max_bytes` bounds the logical CSR bytes of both
    /// matrices **and** the new feature × item transpose, checked before
    /// allocating it. Defaults: one thread, equal weights, rank constant 60.
    pub fn new(items: CsrMatrix, graph: CsrMatrix, max_bytes: usize) -> Result<Self> {
        let (n, features) = items.shape();
        ensure!(graph.shape() == (n, n), "expected an {n} × {n} item graph");
        let remaining = max_bytes
            .checked_sub(items.summary().sparse_bytes)
            .and_then(|b| b.checked_sub(graph.summary().sparse_bytes))
            .context("catalog and graph exceed index budget")?;
        ensure!(
            items.entries.len() <= output_limit((features, n), None, remaining)?,
            "inverted index exceeds index budget"
        );
        Ok(Self {
            inverted: items.transpose()?,
            items,
            graph,
            weights: [1., 1.],
            constant: 60,
            exclude_seen: false,
            pool: None,
        })
    }

    /// Logical bytes for all three CSR buffers, excluding spare capacity,
    /// worker threads, temporary rows and output.
    pub fn sparse_bytes(&self) -> usize {
        self.items.summary().sparse_bytes
            + self.inverted.summary().sparse_bytes
            + self.graph.summary().sparse_bytes
    }

    /// Set `[content, graph]` weights and the reciprocal rank constant.
    /// A zero weight skips that search. Use at least one positive weight.
    pub fn with_fusion(mut self, weights: [f32; 2], rank_constant: u16) -> Result<Self> {
        fusion::validate_weights(weights.into_iter())?;
        self.weights = weights;
        self.constant = rank_constant;
        Ok(self)
    }

    /// Recommend only items absent from the query's original history.
    /// Remove those IDs from **both** source lists before truncation and
    /// rank voting. [`HybridQuery`] can replace the scoring inputs without
    /// changing this mask. History weights and signs do not affect the mask.
    /// Applies to batch and session searches. By default, repeat
    /// recommendations are allowed (e.g. for recurring purchases).
    #[must_use]
    pub fn exclude_seen(mut self) -> Self {
        self.exclude_seen = true;
        self
    }

    /// Use 1–256 threads. A local pool lives as long as the index. One
    /// thread runs on the caller without a pool. Only queries are split:
    /// arithmetic and tie order within a row are independent of scheduling.
    pub fn with_threads(mut self, threads: usize) -> Result<Self> {
        self.pool = model::pool(threads)?;
        Ok(self)
    }

    /// Reuse one worker's buffers across individual requests. Create a
    /// session per concurrent caller; all borrow the same read-only index.
    /// Use [`Self::search_each`] to split a batch across the thread pool.
    pub fn session(&self) -> HybridSession<'_> {
        HybridSession {
            index: self,
            scratch: Scratch::new(self),
            table: CandidateTable::default(),
        }
    }

    /// For queries **X**, item features **T** and graph **G**, take up to
    /// `k` positive scores each from **normalize(X T) Tᵀ** and **X G**.
    /// Apply [`CsrMatrix::fuse_ranks`] and return up to `k` items per query
    /// in CSR column order. `k` is 1–65,536. Smaller IDs win ties.
    ///
    /// `max_bytes` covers only final pairs and offsets. Each active worker
    /// reuses one profile, two score rows, a vote row and two lookup tables
    /// as in [`CsrMatrix::mul_sparse`]. Parallel search also stages at most
    /// 64 shortlists (at most `max(k, 8192)` pairs) per worker.
    pub fn search(&self, queries: &CsrMatrix, k: usize, max_bytes: usize) -> Result<CsrMatrix> {
        self.search_with(HybridQuery::new(queries), k, max_bytes)
    }

    /// Like [`Self::search`], with separate sparse inputs for content and
    /// behavior. Given content weights **X** and behavior weights **Z**, the
    /// sources are **normalize(X T) Tᵀ** and **Z G**. Each defaults to the
    /// history in [`HybridQuery::new`]. The index and output budget are shared
    /// exactly as in a single-input search.
    pub fn search_with(
        &self,
        queries: HybridQuery<&CsrMatrix>,
        k: usize,
        max_bytes: usize,
    ) -> Result<CsrMatrix> {
        self.validate(queries, k)?;
        let mut output = Output::new(queries.history.shape(), Some(k), max_bytes)?;
        self.visit(queries, None, k, false, |_, row| output.push(row))?;
        Ok(output.matrix)
    }

    /// Stream `(query row, best-first scores)` in input order, including
    /// empty lists. Does not allocate the full output. `emit` runs on the
    /// caller and may stop the search by returning an error. Earlier rows
    /// may already have been emitted if a later row fails.
    pub fn search_each(
        &self,
        queries: &CsrMatrix,
        k: usize,
        emit: impl FnMut(usize, &[(u32, f32)]) -> Result<()>,
    ) -> Result<()> {
        self.search_each_with(HybridQuery::new(queries), k, emit)
    }

    /// Stream the results of [`Self::search_with`] in best-first order
    /// without materializing either source or the final CSR. All input
    /// shapes are checked before the first call to `emit`. Row order and
    /// error handling are the same as in [`Self::search_each`].
    pub fn search_each_with(
        &self,
        queries: HybridQuery<&CsrMatrix>,
        k: usize,
        emit: impl FnMut(usize, &[(u32, f32)]) -> Result<()>,
    ) -> Result<()> {
        self.validate(queries, k)?;
        self.visit(queries, None, k, true, emit)
    }

    fn validate(&self, queries: HybridQuery<&CsrMatrix>, k: usize) -> Result<()> {
        ensure!(
            queries.history.width == self.graph.width,
            "query item count mismatch"
        );
        queries.check_shapes()?;
        validate_k(k)
    }

    fn visit(
        &self,
        queries: HybridQuery<&CsrMatrix>,
        candidates: Option<Candidates<'_>>,
        k: usize,
        ranked: bool,
        mut emit: impl FnMut(usize, &[Cell]) -> Result<()>,
    ) -> Result<()> {
        let rows = queries.history.shape().0;
        let query = |scratch: &mut Scratch, i| -> Result<()> {
            scratch.score(self, queries.aligned_row(i)?, candidates, i, k, ranked)
        };
        let Some(pool) = self.pool.as_ref().filter(|_| rows > 1) else {
            let mut scratch = Scratch::new(self);
            for i in 0..rows {
                query(&mut scratch, i)?;
                emit(i, &scratch.votes)?;
            }
            return Ok(());
        };

        // Keep one workspace per worker across blocks. Bound staging even
        // for large k; collect each contiguous shard in original row order.
        let workers = pool.current_num_threads().min(rows);
        let block = block_size(workers, k);
        let mut lanes: Vec<_> = (0..workers)
            .map(|_| (Scratch::new(self), Vec::<Vec<Cell>>::new()))
            .collect();
        for base in (0..rows).step_by(block) {
            let count = block.min(rows - base);
            pool.install(|| {
                lanes
                    .par_iter_mut()
                    .enumerate()
                    .try_for_each(|(w, (scratch, lists))| {
                        let range = model::shard(count, workers, w);
                        lists.resize_with(range.len(), Vec::new);
                        for (offset, list) in range.zip(lists) {
                            query(scratch, base + offset)?;
                            list.clone_from(&scratch.votes);
                        }
                        Ok::<_, anyhow::Error>(())
                    })
            })?;
            for (offset, row) in lanes.iter().flat_map(|(_, lists)| lists).enumerate() {
                emit(base + offset, row)?;
            }
        }
        Ok(())
    }
}

/// A single caller's working memory for a [`HybridIndex`]. Query weights
/// are independent across calls. The session keeps the lookup tables and
/// row capacities as they grow. Drop it to release those buffers.
///
/// ```
/// use tabrivet::{features::Tfidf, matrix::{CsrMatrix, HybridIndex}};
/// let text = Tfidf::fit(["red mug", "green mug", "tea"], 16)?
///     .transform(["red mug", "green mug", "tea"])?;
/// let past = CsrMatrix::from_sorted_rows(3, [[(0, 1.), (2, 1.)]])?;
/// let graph = past.presence_neighbors(10, 1, 1024)?;
/// let index = HybridIndex::new(text, graph, 4096)?.exclude_seen();
/// let mut session = index.session();
/// // The other mug and the tea tie. Smaller item ID wins.
/// let hits = session.search(&[(0, 2.)], 2)?;
/// assert_eq!(hits, [(1, 1. / 61.), (2, 1. / 61.)]);
/// assert!(session.search(&[], 2)?.is_empty());
/// # Ok::<(), anyhow::Error>(())
/// ```
pub struct HybridSession<'a> {
    index: &'a HybridIndex,
    scratch: Scratch,
    table: CandidateTable,
}

impl HybridSession<'_> {
    /// Search one sparse history on the caller's thread. Supply `(item,
    /// weight)` pairs in strictly increasing item order, as returned by
    /// [`CsrMatrix::row`]. Weights must be finite and nonzero. An empty
    /// history returns an empty list. `k` must be 1–65,536.
    ///
    /// Returns the same best-first scores as [`HybridIndex::search_each`].
    /// The slice borrows session storage; use `.to_vec()` to keep it across
    /// searches. After an error the session can handle the next request.
    pub fn search(&mut self, history: &[(u32, f32)], k: usize) -> Result<&[(u32, f32)]> {
        self.search_with(HybridQuery::new(history), k)
    }

    /// Like [`Self::search`], with separate content and behavior inputs.
    /// Pass [`HybridQuery::row`] from a batch or construct a query from
    /// borrowed slices. Every supplied row must have strictly increasing
    /// in-range item IDs and finite, nonzero weights, even for a disabled
    /// source. An explicitly empty row turns off that source for this call.
    pub fn search_with(
        &mut self,
        query: HybridQuery<&[(u32, f32)]>,
        k: usize,
    ) -> Result<&[(u32, f32)]> {
        self.request(query, None, k)
    }

    fn request(
        &mut self,
        query: HybridQuery<&[Cell]>,
        eligible: Option<&[u32]>,
        k: usize,
    ) -> Result<&[Cell]> {
        validate_k(k)?;
        let width = self.index.graph.width;
        query.check_rows(width)?;
        let candidates = eligible
            .map(|ids| self.table.prepare(ids, width))
            .transpose()?;
        if let Err(error) = self
            .scratch
            .score(self.index, query, candidates, 0, k, true)
        {
            // A failed product or vote can leave partially filled lookup
            // tables. Never let a subsequent request see those positions.
            self.scratch = Scratch::new(self.index);
            return Err(error);
        }
        Ok(&self.scratch.votes)
    }
}

struct Scratch {
    features: Positions,
    products: Option<Positions>,
    profile: Vec<Cell>,
    scores: [Vec<Cell>; 2],
    votes: Vec<Cell>,
}

impl Scratch {
    fn new(index: &HybridIndex) -> Self {
        Self {
            features: Positions::new(if index.weights[0] == 0. {
                0
            } else {
                index.items.width
            }),
            products: None,
            profile: Vec::new(),
            scores: [Vec::new(), Vec::new()],
            votes: Vec::new(),
        }
    }

    fn score(
        &mut self,
        index: &HybridIndex,
        query: HybridQuery<&[Cell]>,
        candidates: Option<Candidates<'_>>,
        i: usize,
        k: usize,
        ranked: bool,
    ) -> Result<()> {
        if index.weights[0] > 0. {
            self.features
                .product(query.content(), &index.items, [], &mut self.profile, i)?;
            // The materialized CSR path normalizes in feature ID order and
            // drops both exact cancellations and weights rounded to zero.
            self.profile.retain(|e| e.1 != 0.);
            self.profile.sort_unstable_by_key(|e| e.0);
            let norm = length(&self.profile);
            self.profile.retain_mut(|(_, v)| {
                *v = (f64::from(*v) / norm) as f32;
                *v != 0.
            });
        }
        let seen = if index.exclude_seen {
            query.history
        } else {
            &[]
        };
        let inputs = [
            (self.profile.as_slice(), &index.inverted),
            (query.behavior(), &index.graph),
        ];
        // Reuse the vote row for the full candidate product. Only the k
        // survivors need to live across the two retrievals.
        for ((row, weight), (input, rhs)) in self.scores.iter_mut().zip(index.weights).zip(inputs) {
            if weight == 0. {
                continue;
            }
            let excluded = seen.iter().map(|e| e.0);
            if let Some(set) = candidates {
                set.shortlist(input, rhs, excluded, &mut self.votes, k)?;
                row.clone_from(&self.votes);
            } else {
                Source {
                    positions: self
                        .products
                        .get_or_insert_with(|| Positions::new(index.graph.width)),
                    work: &mut self.votes,
                    excluded,
                    i,
                    k,
                }
                .shortlist(input, rhs, row)?;
            }
            row.sort_unstable_by_key(rank_key);
            fusion::votes(row, weight, index.constant, i)?;
        }
        if let Some(set) = candidates {
            set.fuse(&self.scores, &mut self.votes)?;
        } else {
            let products = self.products.as_mut().expect("at least one active source");
            self.votes.clear();
            for row in &self.scores {
                products.accumulate(&mut self.votes, 1., row);
            }
            products.reset(&self.votes);
        }
        ensure!(
            self.votes.iter().all(|e| e.1.is_finite()),
            "rank fusion overflow in row {i}"
        );
        keep_positive(&mut self.votes, k);
        if ranked {
            self.votes.sort_unstable_by(highest_first);
        } else {
            self.votes.sort_unstable_by_key(|e| e.0);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix::DenseMatrix;
    use proptest::prelude::*;

    #[test]
    #[ignore = "requires the pinned Lean toolchain"]
    fn lean_hybrid_staging_matches_rust() -> Result<()> {
        let out = std::process::Command::new("lean")
            .current_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("proofs"))
            .args(["--run", "Workers.lean", "hybrid"])
            .output()?;
        ensure!(
            out.status.success(),
            "Lean failed\n{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let text = std::str::from_utf8(&out.stdout)?;
        ensure!(text.lines().count() == 9576, "incomplete staging fixture");
        for line in text.lines() {
            let values = line
                .split_ascii_whitespace()
                .map(str::parse::<usize>)
                .collect::<Result<Vec<_>, _>>()?;
            let [k, workers, block, n, i, pairs] = values[..] else {
                anyhow::bail!("malformed staging fixture")
            };
            assert_eq!(block_size(workers, k), block);
            assert_eq!(model::shard(n, workers, i).len() * k, pairs);
            assert!(pairs <= k.max(8192));
        }
        Ok(())
    }

    proptest! {
        #[test]
        fn matches_separate_searches_with_signed_features_and_ties(
            cells in prop::collection::vec(-2i8..=2, 3 * 9 * 7 + 7 * 5 + 7 * 7),
            overrides in any::<[bool; 2]>(),
            weights in prop_oneof![[0u8..=5, 1u8..=5], [1u8..=5, 0u8..=5]],
            k in 1..=10usize,
            constant in 0..=u16::MAX,
            exclude_seen in any::<bool>(),
            available in any::<[bool; 7]>(),
        ) {
            let matrix = |data: &[i8], width| CsrMatrix::from_sorted_rows(
                width, data.chunks_exact(width).map(|r| r.iter().copied().map(f32::from).enumerate())
            ).unwrap();
            let (history, rest) = cells.split_at(9 * 7);
            let (content, rest) = rest.split_at(9 * 7);
            let (behavior, rest) = rest.split_at(9 * 7);
            let (items, graph) = rest.split_at(7 * 5);
            let h = matrix(history, 7);
            let text = matrix(content, 7);
            let buyers = matrix(behavior, 7);
            let t = matrix(items, 5);
            let g = matrix(graph, 7);
            let mut query = HybridQuery::new(&h);
            if overrides[0] { query = query.with_content(&text); }
            if overrides[1] { query = query.with_behavior(&buyers); }
            let x = if overrides[0] { &text } else { &h };
            let z = if overrides[1] { &buyers } else { &h };
            let weights = weights.map(f32::from);
            // Reference: materialize every intermediate, use dense dot
            // products and only then convert to positive CSR shortlists.
            let mut profile = x.mul_dense(&t.to_dense(1024).unwrap(), 1024).unwrap();
            profile.normalize_rows();
            let mut scores = Vec::new();
            for p in profile.rows() {
                for id in 0..7 {
                    scores.push(t.row(id).unwrap().iter().map(|&(j,w)| p[j as usize] * w).sum::<f32>());
                }
            }
            let select = |values: &[f32], within: bool| {
                let mut scores = values.to_vec();
                for (i, (score, &input)) in scores.iter_mut().zip(history).enumerate() {
                    if (exclude_seen && input != 0) || (within && !available[i % 7]) { *score = 0.; }
                }
                DenseMatrix::from_flat(7, scores).unwrap().to_sparse_top_k(k, 1024).unwrap()
            };
            let behavior = z.mul_dense(&g.to_dense(1024).unwrap(), 1024).unwrap().into_flat();
            let fuse = |within| CsrMatrix::fuse_ranks(
                &[(&select(&scores, within), weights[0]), (&select(&behavior, within), weights[1])], k, constant, 1024
            ).unwrap();
            let expected = fuse(false);
            let restricted = fuse(true);
            let ids = (0..7).filter(|&id|available[id as usize]).collect::<Vec<u32>>();
            let index = HybridIndex::new(t, g, 2048).unwrap().with_fusion(weights, constant).unwrap();
            let index = if exclude_seen { index.exclude_seen() } else { index };
            let size = expected.summary().sparse_bytes;
            let mut session = index.session();
            for i in 0..x.shape().0 {
                let mut row = expected.row(i).unwrap().to_vec();
                row.sort_unstable_by(highest_first);
                prop_assert_eq!(session.search_with(query.row(i).unwrap(), k).unwrap(), &row);
                if !overrides.contains(&true) {
                    prop_assert_eq!(session.search(h.row(i).unwrap(), k).unwrap(), &row);
                }
                let mut subset = restricted.row(i).unwrap().to_vec();
                subset.sort_unstable_by(highest_first);
                prop_assert_eq!(session.search_within(query.row(i).unwrap(), &ids, k).unwrap(), &subset);
            }
            let bound = restricted.summary().sparse_bytes;
            prop_assert_eq!(index.search_within(query, &ids, k, bound).unwrap(), restricted);
            prop_assert!(index.search_within(query, &ids, k, bound - 1).is_err());
            prop_assert_eq!(index.search_with(query, k, size).unwrap(), expected);
            prop_assert!(index.search_with(query, k, size - 1).is_err());
        }
    }

    #[test]
    fn session_isolates_requests_after_invalid_input_overflow_and_underflow() -> Result<()> {
        let text = CsrMatrix::from_sorted_rows(2, [[(0, f32::MAX)], [(1, 1.)]])?;
        let graph = CsrMatrix::from_sorted_rows(2, [vec![(0, 1.), (1, 1.)], vec![(0, 1.)]])?;
        let index = HybridIndex::new(text, graph, 1024)?
            .with_fusion([1., f32::from_bits(1)], 0)?
            .with_threads(2)?;
        let mut session = index.session();
        let valid = [(1, -1.)];
        for invalid in [
            &[(0, 1.), (0, 1.)][..],
            &[(1, 1.), (0, 1.)],
            &[(2, 1.)],
            &[(0, 0.)],
            &[(0, -0.)],
            &[(0, f32::NAN)],
            &[(0, f32::INFINITY)],
        ] {
            assert!(session.search(invalid, 2).is_err());
        }
        for k in [0, 65_537] {
            assert!(session.search(&valid, k).is_err());
        }
        let expected = [(1, 1.), (0, f32::from_bits(1))];
        for (weight, cause) in [(2., "overflow"), (1., "underflow")] {
            let err = session.search(&[(0, weight)], 2).unwrap_err();
            assert!(err.to_string().contains(cause));
            assert!(session.search(&valid, 1)?.is_empty());
            assert_eq!(session.search(&[(1, 1.)], 65_536)?, expected);
            assert_eq!(session.search(&[(0, 1.)], 1)?, [(0, 1.)]);
            assert!(session.search(&[], 2)?.is_empty());
        }
        Ok(())
    }

    #[test]
    fn exclude_seen_refills_both_sources_before_they_vote() -> Result<()> {
        let text = CsrMatrix::from_sorted_rows(1, [[(0, 1.)]; 3])?;
        let graph = CsrMatrix::from_sorted_rows(3, [vec![(0, 2.), (1, 1.)], vec![], vec![]])?;
        let x = CsrMatrix::from_sorted_rows(
            3,
            [vec![(0, 1.)], vec![(0, 1.), (1, -1.), (2, 1.)], vec![]],
        )?;
        let index = HybridIndex::new(text, graph, 1024)?.with_threads(2)?;
        assert_eq!(index.search(&x, 1, 1024)?.row(0)?, [(0, 2. / 61.)]);
        let index = index.exclude_seen();
        let masked = index.search(&x, 1, 1024)?;
        assert_eq!(masked.row(0)?, [(1, 2. / 61.)]);
        assert_eq!(masked.row_lengths().collect::<Vec<_>>(), [1, 0, 0]);
        let mut expected = 0;
        index.search_each(&x, 1, |row, hits| {
            assert_eq!(row, expected);
            assert_eq!(hits, masked.row(row)?);
            expected += 1;
            Ok(())
        })?;
        assert_eq!(expected, 3);
        Ok(())
    }

    #[test]
    fn parallel_search_preserves_order_across_partial_blocks_and_reuse() -> Result<()> {
        let items = CsrMatrix::from_sorted_rows(3, [[(0, 1.)], [(0, 1.)], [(2, 1.)]])?;
        let graph = CsrMatrix::from_sorted_rows(3, [[(2, 1.)], [(0, 1.)], [(1, 1.)]])?;
        let index = HybridIndex::new(items, graph, 1024)?;
        let queries = CsrMatrix::from_sorted_rows(3, (0..517).map(|i| [(i % 3, (i % 5) as f32)]))?;
        let expected = index.search(&queries, 2, 1 << 16)?;
        let size = expected.summary().sparse_bytes;
        let index = index.with_threads(4)?;
        assert_eq!(index.search(&queries, 2, size)?, expected);
        assert!(index.search(&queries, 2, size - 1).is_err());
        for k in [2, 65_536, 1] {
            let mut n = 0;
            index.search_each(&queries, k, |i, hits| {
                assert_eq!(i, n);
                n += 1;
                if i % 5 == 0 {
                    assert!(hits.is_empty());
                } else if k == 2 {
                    let mut row = expected.row(i)?.to_vec();
                    row.sort_by(highest_first);
                    assert_eq!(hits, row);
                } else {
                    assert_eq!(hits.len(), k.min(if i % 3 == 0 { 3 } else { 2 }));
                }
                Ok(())
            })?;
            assert_eq!(n, queries.shape().0);
        }
        let mut seen = 0;
        let err = index
            .search_each(&queries, 2, |i, _| {
                seen += 1;
                ensure!(i < 257, "stop");
                Ok(())
            })
            .unwrap_err();
        assert_eq!(err.to_string(), "stop");
        assert_eq!(seen, 258);
        // A new request need not be one of the shoppers that built the graph.
        let other = CsrMatrix::from_sorted_rows(3, [[(2, 1.)]])?;
        assert_eq!(index.search(&other, 2, 64)?.row(0)?, expected.row(2)?);
        Ok(())
    }

    #[test]
    fn checks_index_before_transposing_and_rejects_invalid_settings() -> Result<()> {
        let x = CsrMatrix::from_sorted_rows(1, [[(0, 1.)]])?;
        let wide = CsrMatrix::from_sorted_rows(i32::MAX as usize, [[(1, 1.)]])?;
        assert!(HybridIndex::new(wide, x.clone(), 1024).is_err());
        let other = CsrMatrix::from_triplets(1, 2, [])?;
        assert!(HybridIndex::new(x.clone(), other.clone(), 1024).is_err());
        let bytes = 3 * x.summary().sparse_bytes;
        assert!(HybridIndex::new(x.clone(), x.clone(), bytes - 1).is_err());
        let build = || HybridIndex::new(x.clone(), x.clone(), bytes);
        assert_eq!(build()?.sparse_bytes(), bytes);
        assert!(build()?.with_threads(0).is_err());
        assert!(build()?.with_threads(257).is_err());
        assert!(build()?.search(&other, 1, 1024).is_err());
        assert!(build()?.search_each(&x, 0, |_, _| Ok(())).is_err());
        assert!(build()?.search(&x, 65537, 1024).is_err());
        for weights in [[0., 0.], [-1., 1.], [f32::NAN, 1.], [1., f32::INFINITY]] {
            assert!(build()?.with_fusion(weights, 0).is_err());
        }
        for weights in [[f32::MAX; 2], [0., f32::from_bits(1)]] {
            let index = build()?.with_fusion(weights, if weights[0] > 0. { 0 } else { 60 })?;
            assert!(index.search(&x, 1, 1024).is_err());
        }
        let big = CsrMatrix::from_sorted_rows(1, [[(0, f32::MAX)]])?;
        let queries = CsrMatrix::from_sorted_rows(1, [[(0, 1.)], [(0, 2.)]])?;
        let index = HybridIndex::new(x.clone(), big, 1024)?.with_threads(2)?;
        assert!(index.search(&queries, 1, 1024).is_err());
        let text_only = index.with_fusion([1., 0.], 0)?;
        assert_eq!(text_only.search(&queries, 1, 1024)?.row(1)?, [(0, 1.)]);
        Ok(())
    }
}
