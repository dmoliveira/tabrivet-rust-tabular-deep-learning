//! Links between columns from binary co-occurrence, without a dense Gram matrix.
use super::{
    CsrMatrix, DenseMatrix,
    sparse_product::{build_rows, output_limit},
};
use anyhow::{Result, ensure};

#[cfg(test)]
mod votes_lean;

impl DenseMatrix {
    /// Keep the top `k` positive entries of each row of a square similarity
    /// matrix **after excluding its diagonal**. Ties prefer lower column IDs.
    /// As in [`Self::to_sparse_top_k`], `max_bytes` bounds the CSR output.
    pub fn to_sparse_neighbors(&self, k: usize, max_bytes: usize) -> Result<CsrMatrix> {
        ensure!(
            self.shape().0 == self.width,
            "expected a square similarity matrix"
        );
        build_rows(self.shape(), Some(k), max_bytes, |i, row| {
            row.extend(
                self.row(i)?
                    .iter()
                    .enumerate()
                    .filter_map(|(j, &value)| (i != j && value > 0.).then_some((j as u32, value))),
            );
            Ok(())
        })
    }
}

impl CsrMatrix {
    /// Find the `k` closest **other** columns for each column. A nonzero
    /// means present, regardless of sign or magnitude. Require at least
    /// `min_shared` common rows (at least one). Rank by the cosine of the
    /// two presence columns: shared rows / √(left support × right support).
    /// Ties favor lower IDs. Empty columns have no neighbors.
    ///
    /// Returns a square CSR graph in column order. A score is symmetric,
    /// but the top-k edges need not be. `max_bytes` bounds the output's
    /// pairs and offsets. Scratch consists of a CSR transpose, one `u32`
    /// count per column and one row of touched columns. `k` is 1–65,536.
    /// For all pairs including the diagonal see [`Self::presence_cosines`].
    ///
    /// ```
    /// use tabrivet::matrix::CsrMatrix;
    /// // Shoppers 0 and 1 both bought a mug and tea. Just one bought a pot.
    /// let history = CsrMatrix::from_sorted_rows(3, [
    ///     vec![(0, 3.), (1, 1.), (2, 1.)],
    ///     vec![(0, 1.), (1, 2.)],
    /// ])?;
    /// let graph = history.presence_neighbors(5, 2, 1024)?;
    /// assert_eq!(graph.row(0)?, [(1, 1.)]); // tea, no self-match
    /// assert!(graph.row(2)?.is_empty());
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn presence_neighbors(
        &self,
        k: usize,
        min_shared: usize,
        max_bytes: usize,
    ) -> Result<Self> {
        ensure!(min_shared > 0, "min_shared must be positive");
        let shape = (self.width, self.width);
        // Reject impractically wide results before allocating the transpose.
        output_limit(shape, Some(k), max_bytes)?;
        let columns = self.transpose()?;
        let mut counts = vec![0u32; self.width];
        build_rows(shape, Some(k), max_bytes, |i, row| {
            let users = columns.row(i)?;
            if users.len() < min_shared {
                return Ok(());
            }
            for &(user, _) in users {
                for &(other, _) in self.row(user as usize)? {
                    let count = &mut counts[other as usize];
                    if *count == 0 {
                        row.push((other, 0.));
                    }
                    // At most one contribution from each of ≤ 2³¹ − 1 rows.
                    *count += 1;
                }
            }
            for (other, score) in row {
                let j = *other as usize;
                let shared = std::mem::take(&mut counts[j]);
                if j != i && shared as usize >= min_shared {
                    let support = columns.row(j)?.len();
                    *score = shared as f32 / (users.len() as f32 * support as f32).sqrt();
                }
            }
            Ok(())
        })
    }

    /// Build a directed item graph where each shopper has one vote to split.
    ///
    /// For a source item A, take just the rows containing A and at least one
    /// other item. Each of these rows gives `1 / (row_length - 1)` to each
    /// **other** item. Average across those rows, including zero votes.
    /// Only presence matters. An item with no such rows has no outgoing links.
    ///
    /// Sum in row order in `f64`, then round each average to `f32`. Keep the
    /// `k` highest positive scores per source (1–65,536), preferring lower
    /// IDs on ties. A full nonempty row sums to one up to rounding. Truncation
    /// does **not** redistribute votes. The result is in CSR column order.
    ///
    /// `max_bytes` covers output pairs and offsets. Scratch: a sparse
    /// transpose, one `f64` per column and one row of touched columns.
    /// Use [`Self::mul_sparse_top_k_excluding`] to recommend unseen items.
    ///
    /// ```
    /// use tabrivet::matrix::CsrMatrix;
    /// let baskets = CsrMatrix::from_sorted_rows(3, [
    ///     vec![(0, 2.), (1, 1.)],          // one vote for 1
    ///     vec![(0, 1.), (1, 1.), (2, 1.)], // half each for 1 and 2
    ///     vec![(0, 1.)],                   // no other item to vote for
    /// ])?;
    /// let links = baskets.peer_votes(2, 1024)?;
    /// assert_eq!(links.row(0)?, [(1, 0.75), (2, 0.25)]);
    /// let seen = CsrMatrix::from_sorted_rows(3, [[(0, 1.), (1, 1.)]])?;
    /// let hits = seen.mul_sparse_top_k_excluding(&links, &seen, 1, 1024)?;
    /// assert_eq!(hits.row(0)?, [(2, 0.5)]);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn peer_votes(&self, k: usize, max_bytes: usize) -> Result<Self> {
        let shape = (self.width, self.width);
        output_limit(shape, Some(k), max_bytes)?;
        let columns = self.transpose()?;
        let mut totals = vec![0.; self.width];
        build_rows(shape, Some(k), max_bytes, |i, row| {
            let mut voters = 0usize;
            for &(user, _) in columns.row(i)? {
                let items = self.row(user as usize)?;
                if items.len() == 1 {
                    continue;
                }
                voters += 1;
                let share = 1. / (items.len() - 1) as f64;
                for &(other, _) in items {
                    if other as usize == i {
                        continue;
                    }
                    let total = &mut totals[other as usize];
                    if *total == 0. {
                        row.push((other, 0.));
                    }
                    *total += share;
                }
            }
            // With no eligible voters, the row is empty.
            for (other, score) in row {
                let sum = std::mem::take(&mut totals[*other as usize]);
                *score = (sum / voters as f64) as f32;
            }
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
        fn peer_votes_match_a_direct_average_over_baskets(
            cells in prop::collection::vec(-1i8..=2, 13 * 7),
            k in 1..=8usize,
        ) {
            let rows = cells.as_chunks::<7>().0;
            let x = CsrMatrix::from_sorted_rows(7, rows.iter().map(|r|
                r.iter().map(|&v| f32::from(v)).enumerate()
            )).unwrap();
            let graph = x.peer_votes(k, 1024).unwrap();
            for (i, ids) in graph.ranked_columns().enumerate() {
                let voters: Vec<_> = rows.iter().filter_map(|r| {
                    let n = r.iter().filter(|&&v| v != 0).count();
                    (r[i] != 0 && n > 1).then_some((r, n))
                }).collect();
                let mut expected = Vec::new();
                for j in 0..7 {
                    let total: f64 = voters.iter()
                        .filter(|(r, _)| r[j] != 0 && j != i)
                        .map(|(_, n)| 1. / (n - 1) as f64).sum();
                    if total > 0. {
                        expected.push((j as u32, (total / voters.len() as f64) as f32));
                    }
                }
                expected.sort_by(|a,b| b.1.total_cmp(&a.1));
                expected.truncate(k);
                prop_assert!(ids.iter().copied().eq(expected.iter().map(|p| p.0)));
                expected.sort_by_key(|p| p.0);
                prop_assert_eq!(graph.row(i).unwrap(), expected);
            }
            let size = graph.summary().sparse_bytes;
            prop_assert!(x.peer_votes(k, size - 1).is_err());
            prop_assert_eq!(graph, x.peer_votes(k, size).unwrap());
        }

        #[test]
        fn neighbors_match_full_cosines_after_filtering(
            cells in prop::collection::vec(-1i8..=2, 9 * 7),
            k in 1..=9usize,
            minimum in 1..=10usize,
        ) {
            let rows = cells.as_chunks::<7>().0.iter();
            let x = CsrMatrix::from_sorted_rows(7, rows.clone().map(|r|
                r.iter().map(|&v| f32::from(v)).enumerate()
            )).unwrap();
            let dense = x.presence_cosines(7 * 7 * 4).unwrap();
            let graph = x.presence_neighbors(k, minimum, 1024).unwrap();
            prop_assert_eq!(graph.shape(), (7, 7));
            let unfiltered = dense.to_sparse_neighbors(k, 1024).unwrap();
            prop_assert_eq!(unfiltered, x.presence_neighbors(k, 1, 1024).unwrap());
            for i in 0..7 {
                let mut expected: Vec<_> = dense.row(i).unwrap().iter().copied().enumerate()
                    .filter(|&(j, _)| i != j && rows.clone().filter(|r| r[i] != 0 && r[j] != 0).count() >= minimum)
                    .map(|(j, value)| (j as u32, value)).collect();
                expected.sort_by(|a, b| b.1.total_cmp(&a.1));
                expected.truncate(k);
                expected.sort_by_key(|e| e.0);
                prop_assert_eq!(graph.row(i).unwrap(), expected);
            }
            let size = graph.summary().sparse_bytes;
            prop_assert!(x.presence_neighbors(k, minimum, size - 1).is_err());
            prop_assert_eq!(graph, x.presence_neighbors(k, minimum, size).unwrap());
        }
    }

    #[test]
    fn votes_skip_singletons_and_do_not_renormalize_after_top_k() -> Result<()> {
        let x = CsrMatrix::from_sorted_rows(
            6,
            [
                vec![(0, -1.), (1, 4.), (3, 1.)],
                vec![(0, 1.), (2, 1.)],
                vec![(0, 1.)],
                vec![(4, 1.)],
                vec![],
            ],
        )?;
        let graph = x.peer_votes(2, 1024)?;
        assert_eq!(graph.row(0)?, [(1, 0.25), (2, 0.5)]);
        assert_eq!(graph.row(2)?, [(0, 1.)]);
        assert!(graph.row(4)?.is_empty() && graph.row(5)?.is_empty());
        assert!(x.peer_votes(0, 1024).is_err());
        assert!(x.peer_votes(65_537, 1024).is_err());
        let wide = CsrMatrix::from_triplets(1, i32::MAX as usize, [])?;
        assert!(wide.peer_votes(10, 1024).is_err());
        Ok(())
    }

    #[test]
    fn self_exclusion_precedes_ties_and_empty_columns_stay_empty() -> Result<()> {
        let x = CsrMatrix::from_sorted_rows(4, [[(0, 1.), (1, -2.), (3, 3.)]])?;
        let graph = x.presence_neighbors(1, 1, 1024)?;
        assert_eq!(graph.row(0)?, [(1, 1.)]);
        assert_eq!(graph.row(1)?, [(0, 1.)]);
        assert!(graph.row(2)?.is_empty());
        assert_eq!(graph.row(3)?, [(0, 1.)]);
        assert!(x.presence_neighbors(1, 0, 1024).is_err());
        assert!(x.presence_neighbors(0, 1, 1024).is_err());
        assert!(x.presence_neighbors(65_537, 1, 1024).is_err());
        let wide = CsrMatrix::from_triplets(1, i32::MAX as usize, [])?;
        assert!(wide.presence_neighbors(1, 1, 1024).is_err());
        assert!(x.to_dense(16)?.to_sparse_neighbors(2, 64).is_err());
        let signed = DenseMatrix::from_flat(2, vec![2., -1., 0.25, 2.])?;
        let bytes = 3 * size_of::<usize>() + 8;
        let kept = signed.to_sparse_neighbors(1, bytes)?;
        assert!(kept.row(0)?.is_empty());
        assert_eq!(kept.row(1)?, [(0, 0.25)]);
        assert!(signed.to_sparse_neighbors(1, bytes - 1).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "requires the pinned Lean toolchain"]
    fn lean_presence_support_and_minimum_match_rust() -> Result<()> {
        let out = std::process::Command::new("lean")
            .current_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("proofs"))
            .args(["--run", "Presence.lean"])
            .output()?;
        ensure!(
            out.status.success(),
            "Lean failed\n{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let text = std::str::from_utf8(&out.stdout)?;
        ensure!(text.lines().count() == 256, "expected 256 column pairs");
        for line in text.lines() {
            let fields = line
                .split_whitespace()
                .map(str::parse::<usize>)
                .collect::<Result<Vec<_>, _>>()?;
            let [a, b, left, right, shared] = fields[..] else {
                anyhow::bail!("invalid presence fixture: {line}");
            };
            let x = CsrMatrix::from_sorted_rows(
                2,
                (0..4).map(|i| [(0, ((a >> i) & 1) as f32), (1, ((b >> i) & 1) as f32)]),
            )?;
            let rule = crate::features::Associations::fit(&x, 12)?.rule(0, 1)?;
            assert_eq!(
                [rule.from_count, rule.to_count, rule.shared],
                [left as u32, right as u32, shared as u32]
            );
            for minimum in 1..=5 {
                let graph = x.presence_neighbors(1, minimum, 64)?;
                let expected = if shared >= minimum {
                    shared as f32 / ((left * right) as f32).sqrt()
                } else {
                    0.
                };
                assert_eq!(graph.get(0, 1)?, expected);
                assert_eq!(graph.get(1, 0)?, expected);
            }
        }
        Ok(())
    }
}
