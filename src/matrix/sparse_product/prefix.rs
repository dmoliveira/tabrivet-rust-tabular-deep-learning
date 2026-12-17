//! Reduce an existing sparse result without rebuilding the graph, computing
//! another product or allocating scratch proportional to the catalog width.
use super::{Cell, CsrMatrix, Output, highest_first, rank_row, validate_k};
use anyhow::{Result, ensure};

// Consume a column-ordered stream. Once a block is full, later columns
// also lose ties with every entry on the retained score boundary.
fn select(
    kept: &mut Vec<Cell>,
    k: usize,
    bound: usize,
    mut floor: f32,
    cells: impl Iterator<Item = Cell>,
) -> Result<()> {
    kept.clear();
    if kept.capacity() < bound.min(2 * k) {
        kept.try_reserve_exact(bound.max(2 * kept.capacity()).min(2 * k))?;
    }
    for (id, score) in cells {
        if score > floor {
            kept.push((id, score));
            if kept.len() == 2 * k {
                let (_, worst, _) = kept.select_nth_unstable_by(k - 1, highest_first);
                floor = worst.1;
                kept.truncate(k);
            }
        }
    }
    if kept.len() > k {
        kept.select_nth_unstable_by(k, highest_first);
        kept.truncate(k);
    }
    Ok(())
}

impl CsrMatrix {
    /// Stream up to `k` stored `(column, score)` pairs per row, best first.
    /// Higher scores win and smaller column IDs break ties. Unlike
    /// [`Self::top_k`], this includes stored negative scores and never
    /// builds a second matrix. Absent cells do not participate.
    ///
    /// `k` must be 1–65,536. One reusable buffer holds at most `2 * k`
    /// pairs plus spare capacity. `emit` runs on this thread in input
    /// order, including empty rows. An error stops delivery immediately.
    /// For complete lists of IDs use [`Self::ranked_columns`].
    ///
    /// ```
    /// use tabrivet::matrix::CsrMatrix;
    /// let scores = CsrMatrix::from_triplets(2, 5, [
    ///     (0, 1, -3.), (0, 2, -3.), (0, 4, 2.),
    /// ])?;
    /// scores.rank_each(2, |row, hits| {
    ///     if row == 0 {
    ///         assert_eq!(hits, [(4, 2.), (1, -3.)]);
    ///     } else {
    ///         assert!(hits.is_empty());
    ///     }
    ///     Ok(())
    /// })?;
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn rank_each(
        &self,
        k: usize,
        mut emit: impl FnMut(usize, &[(u32, f32)]) -> Result<()>,
    ) -> Result<()> {
        validate_k(k)?;
        let mut kept = Vec::new();
        for row in 0..self.shape().0 {
            self.ranked_prefix(row, k, &mut kept)?;
            emit(row, &kept)?;
        }
        Ok(())
    }

    // Unlike top_k, a ranking report counts every stored score, even
    // negatives. Return the original row length alongside the sorted prefix.
    pub(crate) fn ranked_prefix(
        &self,
        row: usize,
        k: usize,
        kept: &mut Vec<Cell>,
    ) -> Result<usize> {
        let cells = self.row(row)?;
        if cells.len() <= k {
            rank_row(cells, kept);
        } else {
            select(
                kept,
                k,
                cells.len(),
                f32::NEG_INFINITY,
                cells.iter().copied(),
            )?;
            kept.sort_unstable_by(highest_first);
        }
        Ok(cells.len())
    }

    /// Keep each row's largest `k` **positive** entries, preferring smaller
    /// column IDs on ties. Weights stay unchanged. The result has the same
    /// shape and column order. Use [`Self::ranked_columns`] for score order.
    ///
    /// For `1 <= k <= m <= 65_536`, selecting `k` from the best `m` gives
    /// exactly the same pairs as selecting `k` directly. This lets you try
    /// smaller [`Self::peer_votes`], [`Self::presence_neighbors`] or
    /// [`Self::bm25_neighbors`] graphs
    /// without counting shared histories again. Recompute the product with
    /// each graph: removing links can change the final recommendation order.
    ///
    /// `max_bytes` covers the new CSR pairs and row offsets. The original
    /// matrix stays live. Separate selection scratch holds at most `2 * k`
    /// pairs, even for a row with millions of entries.
    ///
    /// ```
    /// use tabrivet::matrix::CsrMatrix;
    /// let scores = CsrMatrix::from_sorted_rows(5, [
    ///     vec![(0, 0.2), (1, 0.2), (3, 0.6)], vec![(4, -1.)],
    /// ])?;
    /// let two = scores.top_k(2, 128)?;
    /// assert_eq!(two.row(0)?, [(0, 0.2), (3, 0.6)]);
    /// assert!(two.row(1)?.is_empty());
    /// assert_eq!(two.top_k(1, 128)?, scores.top_k(1, 128)?);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn top_k(&self, k: usize, max_bytes: usize) -> Result<Self> {
        let mut output = Output::new(self.shape(), Some(k), max_bytes)?;
        let mut kept = Vec::<Cell>::new();
        for range in self.offsets.windows(2) {
            let source = &self.entries[range[0]..range[1]];
            if source.len() <= k && source.iter().all(|&(_, score)| score > 0.) {
                output.push(source)?;
                continue;
            }

            select(&mut kept, k, source.len(), 0., source.iter().copied())?;
            kept.sort_unstable_by_key(|e| e.0);
            output.push(&kept)?;
        }
        Ok(output.matrix)
    }

    /// Keep the `k` largest positive entries of `self + weight × extra` in
    /// each row. Both matrices must have the same shape. The weight may be
    /// any finite float. Ties, order and output budget match [`Self::top_k`].
    ///
    /// Merges sorted rows with at most `2 * k` pairs of selection scratch.
    /// Use this when you can cache a **full** product across many weights.
    /// To skip storing that product use [`Self::mul_sparse_add_top_k`].
    ///
    /// ```
    /// use tabrivet::matrix::CsrMatrix;
    /// let scores = CsrMatrix::from_sorted_rows(3, [[(0, 4.), (1, 3.)]])?;
    /// let extra = CsrMatrix::from_sorted_rows(3, [[(1, 4.), (2, 6.)]])?;
    /// let hits = scores.add_scaled_top_k(&extra, 0.5, 1, 128)?;
    /// assert_eq!(hits.row(0)?, [(1, 5.)]);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn add_scaled_top_k(
        &self,
        extra: &Self,
        weight: f32,
        k: usize,
        max_bytes: usize,
    ) -> Result<Self> {
        ensure!(self.shape() == extra.shape(), "adjustment shape mismatch");
        ensure!(weight.is_finite(), "non-finite adjustment weight");
        if weight == 0. {
            return self.top_k(k, max_bytes);
        }
        let mut output = Output::new(self.shape(), Some(k), max_bytes)?;
        let mut kept = Vec::new();
        for i in 0..self.shape().0 {
            let (mut a, mut b) = (self.row(i)?, extra.row(i)?);
            let bound = a.len() + b.len();
            let mut overflow = false;
            let merged = std::iter::from_fn(|| {
                let (id, score) = match (a.first(), b.first()) {
                    (Some(&(x, v)), Some(&(y, w))) if x == y => {
                        a = &a[1..];
                        b = &b[1..];
                        (x, v + weight * w)
                    }
                    (Some(&(x, v)), right) if right.is_none_or(|&(y, _)| x < y) => {
                        a = &a[1..];
                        return Some((x, v));
                    }
                    (_, Some(&(y, w))) => {
                        b = &b[1..];
                        (y, weight * w)
                    }
                    _ => return None,
                };
                overflow |= !score.is_finite();
                Some((id, score))
            });
            select(&mut kept, k, bound, 0., merged)?;
            ensure!(!overflow, "adjusted sum overflow in row {i}");
            kept.sort_unstable_by_key(|e| e.0);
            output.push(&kept)?;
        }
        Ok(output.matrix)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    #[ignore = "requires the pinned Lean toolchain"]
    fn lean_prefix_keeps_the_same_columns_directly_and_in_stages() -> Result<()> {
        let out = std::process::Command::new("lean")
            .current_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("proofs"))
            .args(["--run", "Prefix.lean"])
            .output()?;
        anyhow::ensure!(
            out.status.success(),
            "Lean failed\n{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let text = std::str::from_utf8(&out.stdout)?;
        assert_eq!(text.lines().count(), 1024 * 5);
        for (index, line) in text.lines().enumerate() {
            let fields = line
                .split_whitespace()
                .map(str::parse::<usize>)
                .collect::<Result<Vec<_>, _>>()?;
            let (code, k) = (index / 5, index % 5 + 1);
            assert_eq!(&fields[..2], [code, k]);
            let score = |j: usize| ((code >> (2 * j)) & 3) as f32 - 1.;
            let row = CsrMatrix::from_sorted_rows(5, [(0..5).map(|j| (j, score(j)))])?;
            let expected: Vec<_> = fields[2..].iter().map(|&j| (j as u32, score(j))).collect();
            assert_eq!(row.top_k(k, 64)?.row(0)?, expected);
            for m in k..=5 {
                assert_eq!(row.top_k(m, 64)?.top_k(k, 64)?.row(0)?, expected);
            }
        }
        Ok(())
    }

    proptest! {
        #[test]
        fn streamed_pairs_match_a_stable_full_sort(
            rows in prop::collection::vec(
                prop::collection::vec(prop_oneof![
                    4 => (-4i8..=4).prop_map(f32::from),
                    1 => any::<u32>().prop_map(f32::from_bits),
                ], 0..180), 1..7
            ),
            k in 1..=45usize,
        ) {
            let scores = CsrMatrix::from_sorted_rows(180, rows.iter().map(|values| {
                values.iter().copied().enumerate().filter(|(_, x)| x.is_finite())
            })).unwrap();
            let mut seen = 0;
            scores.rank_each(k, |i, pairs| {
                assert_eq!(i, seen);
                let mut expected = scores.row(i)?.to_vec();
                expected.sort_by(|a, b| b.1.total_cmp(&a.1));
                expected.truncate(k);
                assert_eq!(pairs, expected);
                seen += 1;
                Ok(())
            }).unwrap();
            prop_assert_eq!(seen, rows.len());
        }

        #[test]
        fn smaller_prefix_matches_stable_sort_of_original_scores(
            scores in prop::collection::vec(-2i8..=6, 513),
            a in 1..=60usize, b in 1..=60usize,
        ) {
            let (k, m) = (a.min(b), a.max(b));
            let rows = scores.as_chunks::<171>().0;
            let x = CsrMatrix::from_sorted_rows(171, rows.iter()
                .map(|row| row.iter().copied().map(f32::from).enumerate())).unwrap();
            let mut expected = Vec::new();
            for row in rows {
                let mut best: Vec<_> = row.iter().copied().map(f32::from).enumerate()
                    .filter(|&(_, score)| score > 0.).collect();
                best.sort_by(|a, b| b.1.total_cmp(&a.1));
                best.truncate(k);
                best.sort_unstable_by_key(|p| p.0);
                expected.push(best);
            }
            let expected = CsrMatrix::from_sorted_rows(171, expected).unwrap();
            let bytes = expected.summary().sparse_bytes;
            prop_assert!(x.top_k(k, bytes - 1).is_err());
            prop_assert_eq!(x.top_k(k, bytes).unwrap(), expected.clone());
            let larger = x.top_k(m, x.summary().sparse_bytes).unwrap();
            prop_assert_eq!(larger.top_k(k, bytes).unwrap(), expected);
        }
    }

    #[test]
    fn stream_rejects_bad_limits_and_stops_on_an_empty_row() -> Result<()> {
        let scores = CsrMatrix::from_triplets(4, 2, [(0, 0, 2.), (2, 1, -1.)])?;
        for k in [0, 65_537, usize::MAX] {
            assert!(scores.rank_each(k, |_, _| panic!("invalid k")).is_err());
        }
        let mut visited = vec![];
        let result = scores.rank_each(65_536, |row, hits| {
            visited.push(row);
            ensure!(!hits.is_empty(), "stopped at {row}");
            Ok(())
        });
        assert_eq!(visited, [0, 1]);
        assert_eq!(result.unwrap_err().to_string(), "stopped at 1");
        Ok(())
    }

    #[test]
    fn very_wide_rows_keep_exact_positive_scores_and_smallest_tied_ids() -> Result<()> {
        let width = i32::MAX as usize;
        let tiny = f32::from_bits(1);
        let x = CsrMatrix::from_sorted_rows(
            width,
            [
                vec![(0, -f32::MAX), (1, tiny)],
                vec![],
                (0..100_000)
                    .map(|i| (i, 2.))
                    .chain([(width - 1, f32::MAX)])
                    .collect(),
                vec![(2, -1.)],
            ],
        )?;
        let bytes = 5 * size_of::<usize>() + 4 * size_of::<Cell>();
        let y = x.top_k(3, bytes)?;
        assert_eq!(y.shape(), (4, width));
        assert_eq!(y.row(0)?, [(1, tiny)]);
        assert_eq!(y.row(2)?, [(0, 2.), (1, 2.), (width as u32 - 1, f32::MAX)]);
        assert!(y.row_lengths().eq([1, 0, 3, 0]));
        assert!(x.top_k(0, bytes).is_err());
        assert!(x.top_k(65_537, bytes).is_err());
        assert!(x.top_k(1, 5 * size_of::<usize>() - 1).is_err());
        let large = x.top_k(65_536, x.summary().sparse_bytes)?;
        assert_eq!(large.row(2)?.len(), 65_536);
        assert_eq!(large.top_k(3, bytes)?, y);
        Ok(())
    }
}
