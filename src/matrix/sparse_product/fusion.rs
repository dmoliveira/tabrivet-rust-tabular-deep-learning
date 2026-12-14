//! Rank fusion and reserved positions for aligned CSR shortlists.
use super::{Cell, CsrMatrix, Positions, build_rows, rank_row, validate_k};
use anyhow::{Result, ensure};
use std::collections::HashSet;

pub(super) fn validate_weights(weights: impl Iterator<Item = f32>) -> Result<()> {
    let mut positive = false;
    for weight in weights {
        ensure!(
            weight.is_finite() && weight >= 0.,
            "expected finite nonnegative rank weights"
        );
        positive |= weight > 0.;
    }
    ensure!(positive, "rank fusion needs a positive weight");
    Ok(())
}

pub(super) fn votes(ranked: &mut [Cell], weight: f32, constant: u16, i: usize) -> Result<()> {
    for (j, (_, vote)) in ranked.iter_mut().enumerate() {
        let denominator = usize::from(constant) + j + 1;
        *vote = (f64::from(weight) / denominator as f64) as f32;
        ensure!(*vote > 0., "rank vote underflow in row {i}");
    }
    Ok(())
}

impl CsrMatrix {
    /// Reserve positions at regular intervals for a second retrieval source.
    /// Return up to `k` unique IDs per row, in **display order**. For
    /// `every = 3`, slots 3, 6, 9, … prefer `alternate`. Other slots
    /// prefer `self`. Always take the best remaining ID, falling back to
    /// the other source if needed. Both matrices must have the same shape.
    ///
    /// Like [`Self::ranked_columns`], each source independently includes
    /// all stored scores and breaks ties by smaller ID. It suffices to
    /// supply each source's own top `k`: at most `k - 1` IDs could have
    /// been taken before the final slot. Use `1 <= every <= k <= 65_536`.
    /// Scratch holds one ranked row from each source and up to `k` seen IDs.
    ///
    /// ```
    /// use tabrivet::matrix::CsrMatrix;
    /// let main = CsrMatrix::from_sorted_rows(5, [[(0, 3.), (1, 2.), (2, 1.)]])?;
    /// let other = CsrMatrix::from_sorted_rows(5, [[(0, 8.), (3, 6.)]])?;
    /// // Slot 2 skips item 0 (already shown); slot 4 falls back to main.
    /// let lists = main.interleave_ranked(&other, 2, 4)?;
    /// assert_eq!(lists.collect::<Vec<_>>(), [vec![0, 3, 1, 2]]);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn interleave_ranked<'a>(
        &'a self,
        alternate: &'a Self,
        every: usize,
        k: usize,
    ) -> Result<impl ExactSizeIterator<Item = Vec<u32>> + 'a> {
        validate_k(k)?;
        ensure!((1..=k).contains(&every), "slot interval must be in 1..=k");
        ensure!(
            self.shape() == alternate.shape(),
            "shortlist shape mismatch"
        );
        let mut seen = HashSet::new();
        let mut rows = [Vec::new(), Vec::new()];
        Ok((0..self.shape().0).map(move |i| {
            seen.clear();
            let mut capacity = 0;
            for (matrix, scratch) in [self, alternate].into_iter().zip(&mut rows) {
                let source = &matrix.entries[matrix.offsets[i]..matrix.offsets[i + 1]];
                rank_row(source, scratch);
                capacity += source.len();
            }
            let mut lists = rows.each_ref().map(|row| row.iter().map(|e| e.0));
            let mut result = Vec::with_capacity(capacity.min(k));
            for position in 1..=k {
                let first = usize::from(position % every == 0);
                let mut next = |index: usize| lists[index].find(|&id| seen.insert(id));
                let Some(id) = next(first).or_else(|| next(1 - first)) else {
                    break;
                };
                result.push(id);
            }
            result
        }))
    }

    /// Combine independent retrieval scores without comparing their scales.
    /// Each `(scores, weight)` uses the same rows (queries) and columns
    /// (items). An item at one-based rank `r` contributes
    /// `weight / (rank_constant + r)`. Missing items contribute nothing.
    /// Stored negative scores participate, as in [`Self::ranked_columns`].
    ///
    /// A larger constant gives more influence to overlap between lists.
    /// Try 60 for a starting point, or 0 for steep reciprocal discounts.
    /// Weights must be finite and nonnegative, with at least one positive.
    /// Contributions round to float32 and sum in source order. Reject
    /// overflow or a positive vote that would round to zero.
    ///
    /// Keep up to `k` (1–65,536) items per query **after** combining all
    /// votes. Ties in each source and in the result prefer smaller IDs.
    /// The output stays in CSR column order. `max_bytes` bounds pairs and
    /// offsets. Scratch holds a ranked source row, one row of accumulated
    /// votes and the same lookup table as [`Self::mul_sparse`].
    ///
    /// ```
    /// use tabrivet::matrix::CsrMatrix;
    /// // Item 1 is second in both lists; each first choice appears just once.
    /// let text = CsrMatrix::from_sorted_rows(3, [[(0, 0.9), (1, 0.7)]])?;
    /// let visits = CsrMatrix::from_sorted_rows(3, [[(1, 7.), (2, 12.)]])?;
    /// let pool = CsrMatrix::fuse_ranks(&[(&text, 1.), (&visits, 1.)], 1, 60, 256)?;
    /// assert_eq!(pool.row(0)?, [(1, 2. / 62.)]);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn fuse_ranks(
        sources: &[(&Self, f32)],
        k: usize,
        rank_constant: u16,
        max_bytes: usize,
    ) -> Result<Self> {
        validate_weights(sources.iter().map(|s| s.1))?;
        let shape = sources[0].0.shape();
        for &(source, _) in sources {
            ensure!(source.shape() == shape, "rank fusion shape mismatch");
        }
        let mut ranked = Vec::new();
        let mut positions = Positions::new(shape.1);
        build_rows(shape, Some(k), max_bytes, |i, row| {
            for &(source, weight) in sources {
                if weight == 0. {
                    continue;
                }
                rank_row(source.row(i)?, &mut ranked);
                votes(&mut ranked, weight, rank_constant, i)?;
                positions.accumulate(row, 1., &ranked);
            }
            positions.reset(row);
            ensure!(
                row.iter().all(|&(_, v)| v.is_finite()),
                "rank fusion overflow in row {i}"
            );
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn reserved_positions_match_full_lists_after_independent_truncation(
            cells in prop::collection::vec(0u8..=4, 2 * 4 * 17),
            k in 1..=34usize,
            gap in 0..34usize,
        ) {
            let every = gap % k + 1;
            let sources: Vec<_> = cells.as_chunks::<68>().0.iter().map(|v|
                CsrMatrix::from_sorted_rows(17, v.as_chunks::<17>().0.iter().map(|r|
                    r.iter().copied().map(f32::from).enumerate()
                )).unwrap()
            ).collect();
            let main = sources[0].top_k(k, 1024).unwrap();
            let alt = sources[1].top_k(k, 1024).unwrap();
            let actual = main.interleave_ranked(&alt, every, k).unwrap();
            let full = sources[0].ranked_columns().zip(sources[1].ranked_columns());
            for (ids, (a, b)) in actual.zip(full) {
                let mut want = vec![];
                for slot in 1..=k {
                    let (first, second) = if slot % every == 0 { (&b, &a) } else { (&a, &b) };
                    if let Some(&id) = first.iter().chain(second).find(|&id| !want.contains(id)) {
                        want.push(id);
                    }
                }
                prop_assert_eq!(ids, want);
            }
        }

        #[test]
        fn signed_sources_match_pairwise_rank_counts(
            cells in prop::collection::vec(-2i8..=2, 3 * 5 * 9),
            weights in [0u8..=5, 1u8..=5, 0u8..=5],
            k in 1..=12usize,
            constant in 0..=u16::MAX,
        ) {
            let sources: Vec<_> = cells.as_chunks::<45>().0.iter().map(|v|
                CsrMatrix::from_sorted_rows(9, v.as_chunks::<9>().0.iter().map(|r|
                    r.iter().copied().map(f32::from).enumerate()
                )).unwrap()
            ).collect();
            let inputs: Vec<_> = sources.iter().zip(weights.map(f32::from)).collect();
            let fused = CsrMatrix::fuse_ranks(&inputs, k, constant, 1024).unwrap();
            for row in 0..5 {
                let mut expected = vec![];
                for item in 0..9 {
                    let mut total = 0f32;
                    for (s, &weight) in weights.iter().enumerate() {
                        let start = s * 45 + row * 9;
                        let v = &cells[start..start + 9];
                        if v[item] == 0 { continue; }
                        let ahead = (0..9).filter(|&j|
                            v[j] != 0 && (v[j] > v[item] || (j < item && v[j] == v[item]))
                        ).count();
                        total += f32::from(weight) / (f32::from(constant) + 1. + ahead as f32);
                    }
                    if total > 0. { expected.push((item as u32, total)); }
                }
                expected.sort_by(|a, b| b.1.total_cmp(&a.1));
                expected.truncate(k);
                expected.sort_by_key(|e| e.0);
                prop_assert_eq!(fused.row(row).unwrap(), expected);
            }
            let size = fused.summary().sparse_bytes;
            prop_assert!(CsrMatrix::fuse_ranks(&inputs, k, constant, size - 1).is_err());
            prop_assert_eq!(fused, CsrMatrix::fuse_ranks(&inputs, k, constant, size).unwrap());
        }
    }

    #[test]
    fn overlap_survives_truncation_and_ties_are_stable_in_wide_catalogs() -> Result<()> {
        for width in [4, i32::MAX as usize] {
            let last = width - 1;
            let a = CsrMatrix::from_sorted_rows(width, [vec![(1, 1.), (last, -1.)], vec![]])?;
            let b = CsrMatrix::from_sorted_rows(width, [vec![(0, 1.), (last, 1.)], vec![]])?;
            let inputs = [(&a, 1.), (&b, 1.)];
            let overlap = CsrMatrix::fuse_ranks(&inputs, 1, 2, 128)?;
            assert_eq!(overlap.row(0)?, [(last as u32, 0.5)]);
            assert!(overlap.row(1)?.is_empty());
            let ties = CsrMatrix::fuse_ranks(&inputs, 2, 0, 128)?;
            assert_eq!(ties.row(0)?, [(0, 1.), (1, 1.)]);
            let weighted = CsrMatrix::fuse_ranks(&[(&a, 3.), (&b, 1.)], 1, 0, 128)?;
            assert_eq!(weighted.row(0)?, [(1, 3.)]);
        }
        Ok(())
    }

    #[test]
    fn reject_bad_shapes_weights_and_unrepresentable_votes() -> Result<()> {
        let a = CsrMatrix::from_sorted_rows(2, [[(0, 1.)]])?;
        let b = CsrMatrix::from_triplets(2, 2, [])?;
        let c = CsrMatrix::from_triplets(1, 3, [])?;
        let fuse = |sources: &[(&CsrMatrix, f32)]| CsrMatrix::fuse_ranks(sources, 1, 0, 128);
        assert!(fuse(&[]).is_err());
        assert!(fuse(&[(&a, 0.)]).is_err());
        for other in [&b, &c] {
            assert!(fuse(&[(&a, 1.), (other, 0.)]).is_err());
        }
        for weight in [-1., f32::INFINITY, f32::NAN, f32::MAX] {
            assert!(fuse(&[(&a, f32::MAX), (&a, weight)]).is_err());
        }
        assert!(CsrMatrix::fuse_ranks(&[(&a, f32::from_bits(1))], 1, 60, 128).is_err());
        assert!(CsrMatrix::fuse_ranks(&[(&a, 1.)], 0, 0, 128).is_err());
        assert!(CsrMatrix::fuse_ranks(&[(&a, 1.)], 65_537, 0, 128).is_err());
        Ok(())
    }
}
