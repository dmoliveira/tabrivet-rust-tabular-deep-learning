//! Accumulate only eligible columns. The list can change on every request.
use super::{Cell, SparseSearch, rank_key, validate_k, validate_row};
use anyhow::{Result, ensure};

// A bit tells us whether to score an item. The number of set bits before
// it gives the offset from this block's first candidate in the sorted list.
#[derive(Clone, Copy, Default)]
pub(super) struct Block {
    bits: u32,
    first: u32,
}

impl Block {
    fn add(&mut self, id: u32, position: usize) {
        if self.bits == 0 {
            self.first = position as u32;
        }
        self.bits |= 1 << (id % 32);
    }

    fn position(self, id: u32) -> Option<usize> {
        let bit = 1 << (id % 32);
        (self.bits & bit != 0).then(|| {
            let before = (self.bits & (bit - 1)).count_ones();
            (self.first + before) as usize
        })
    }
}

// A handful of candidates may be scattered across billions of columns.
// Probe the shorter list against the longer one without a width-sized map.
fn intersect(row: &[Cell], weight: f32, eligible: &[u32], hits: &mut [Cell]) {
    if row.len() < eligible.len() {
        for &(id, value) in row {
            if let Ok(i) = eligible.binary_search(&id) {
                hits[i].1 += weight * value;
            }
        }
    } else {
        for (id, sum) in hits {
            if let Ok(i) = row.binary_search_by_key(id, |p| p.0) {
                *sum += weight * row[i].1;
            }
        }
    }
}

impl SparseSearch<'_> {
    /// Retrieve up to `k` positive scores **among** these zero-based item
    /// IDs, with the same order and ties as [`Self::search`]. IDs must be
    /// strictly increasing and in range. An empty list means no matches.
    /// This is a restricted product: only candidate scores are computed
    /// and checked for overflow. All query weights and IDs are validated.
    ///
    /// Uses one temporary pair per candidate. On compact ID ranges a
    /// reusable table of eight bytes per 32 items speeds up membership
    /// checks. Sparse ranges use binary searches instead. Neither path
    /// needs the full lookup table used by [`Self::search_excluding`].
    ///
    /// ```
    /// use tabrivet::matrix::CsrMatrix;
    /// let p = CsrMatrix::from_sorted_rows(5, [vec![(0, 8.), (2, 1.), (3, 3.)]])?;
    /// let mut s = p.search_session();
    /// assert_eq!(s.search_within(&[(0, 2.)], &[1, 2, 3], 2)?, [(3, 6.), (2, 2.)]);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn search_within(
        &mut self,
        query: &[(u32, f32)],
        eligible: &[u32],
        k: usize,
    ) -> Result<&[(u32, f32)]> {
        self.within(query, eligible, None, k)
    }

    // A catalog-as-query export also hides its current row, without
    // copying the eligible IDs or asking the selector for an extra hit.
    pub(crate) fn within(
        &mut self,
        query: &[(u32, f32)],
        eligible: &[u32],
        hide: Option<u32>,
        k: usize,
    ) -> Result<&[(u32, f32)]> {
        validate_k(k)?;
        validate_row(query, self.index.shape().0)?;
        self.validate_ids(eligible, "eligible")?;
        self.hits.clear();
        if query.is_empty() || eligible.is_empty() {
            return Ok(&[]);
        }
        let hits = &mut self.hits;
        hits.try_reserve(eligible.len())?;
        hits.extend(eligible.iter().map(|&id| (id, 0.)));

        let base = eligible[0] / 32;
        let end = eligible[eligible.len() - 1] / 32;
        let count = (end - base + 1) as usize;
        // Cap lookup at 256 KiB and 16 blocks per candidate, even for
        // very wide hashed feature spaces with only a few eligible IDs.
        if eligible.len() >= 16 && count <= (1 << 15) && count <= eligible.len().saturating_mul(16)
        {
            self.blocks.clear();
            // Avoid geometric growth past the table cap on changing ranges.
            self.blocks.try_reserve_exact(count)?;
            self.blocks.resize(count, Block::default());
            for (i, &id) in eligible.iter().enumerate() {
                self.blocks[(id / 32 - base) as usize].add(id, i);
            }
            for &(feature, weight) in query {
                let mut row = self.index.row(feature as usize)?;
                if row.len() > count * 32 {
                    row = &row[row.partition_point(|p| p.0 / 32 < base)..];
                    row = &row[..row.partition_point(|p| p.0 / 32 <= end)];
                }
                for &(id, value) in row {
                    let offset = (id / 32).wrapping_sub(base);
                    if let Some(block) = self.blocks.get(offset as usize)
                        && let Some(i) = block.position(id)
                    {
                        hits[i].1 += weight * value;
                    }
                }
            }
        } else {
            for &(feature, weight) in query {
                intersect(self.index.row(feature as usize)?, weight, eligible, hits);
            }
        }
        ensure!(
            hits.iter().all(|p| p.1.is_finite()),
            "matrix product overflow in eligible columns"
        );
        if let Some(id) = hide
            && let Ok(i) = eligible.binary_search(&id)
        {
            hits[i].1 = 0.;
        }
        hits.retain(|p| p.1 > 0.);
        if hits.len() > k {
            hits.select_nth_unstable_by_key(k, rank_key);
            hits.truncate(k);
        }
        hits.sort_unstable_by_key(rank_key);
        Ok(hits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix::CsrMatrix;

    #[test]
    #[ignore = "requires the pinned Lean toolchain"]
    fn lean_eligible_top_k_and_post_filter_match_rust() -> Result<()> {
        let out = std::process::Command::new("lean")
            .current_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("proofs"))
            .args(["--run", "Within.lean"])
            .output()?;
        ensure!(out.status.success(), "{out:?}");
        let text = std::str::from_utf8(&out.stdout)?;
        assert_eq!(text.lines().count(), 8);
        for line in text.lines() {
            let v = line
                .split_ascii_whitespace()
                .map(str::parse::<u32>)
                .collect::<Result<Vec<_>, _>>()?;
            let k = v[0] as usize;
            let (scores, v) = v[2..].split_at(v[1] as usize);
            let (ids, v) = v[1..].split_at(v[0] as usize);
            let (shortcut, v) = v[1..].split_at(v[0] as usize);
            let (exact, rest) = v[1..].split_at(v[0] as usize);
            assert!(rest.is_empty());
            let row = scores
                .iter()
                .enumerate()
                .filter_map(|(i, &s)| (s > 0).then_some((i, s as f32)));
            let index = CsrMatrix::from_sorted_rows(scores.len(), [row])?;
            let mut session = index.search_session();
            let query = [(0, 1.)];
            let post = session
                .search(&query, k)?
                .iter()
                .map(|p| p.0)
                .filter(|id| ids.contains(id));
            assert!(post.eq(shortcut.iter().copied()));
            let hits = session.search_within(&query, ids, k)?;
            assert!(hits.iter().map(|p| p.0).eq(exact.iter().copied()));
        }
        Ok(())
    }

    #[test]
    fn changing_candidate_sets_match_full_scores_including_block_edges() -> Result<()> {
        let width = 1171;
        let postings = CsrMatrix::from_sorted_rows(
            width,
            [
                (0..width)
                    .map(|i| (i, 1. + (i % 7) as f32))
                    .collect::<Vec<_>>(),
                (0..width)
                    .step_by(2)
                    .map(|i| (i, -1. - (i % 7) as f32))
                    .collect(),
                vec![(31, 0.25), (32, 0.5), (63, -2.), (95, 0.75), (96, 1.)],
            ],
        )?;
        let mut session = postings.search_session();
        let query = [(0, 1.), (1, 1.), (2, 0.1)];
        let full = session.search(&query, width)?.to_vec();
        // Alternate index ranges, tails, dense sets and very short lists.
        for (start, step, count) in [
            (0, 1, width),
            (31, 1, 67),
            (63, 2, 32),
            (95, 1, 16),
            (4, 3, 15),
            (1, 32, 33),
            (31, 32, 32),
            (32, 1, 33),
            (100, 1, 0),
            (63, 1, 1),
        ] {
            let ids = (start..).step_by(step).take(count).collect::<Vec<u32>>();
            let expected = full
                .iter()
                .copied()
                .filter(|p| ids.contains(&p.0))
                .collect::<Vec<_>>();
            for k in [1, 7, 32, 65536] {
                assert_eq!(
                    session.search_within(&query, &ids, k)?,
                    &expected[..k.min(expected.len())]
                );
            }
        }
        assert_eq!(session.search(&query, width)?, full);
        Ok(())
    }

    #[test]
    fn sparse_ranges_and_bad_requests_do_not_touch_unavailable_scores() -> Result<()> {
        let last = i32::MAX as usize - 1;
        let index = CsrMatrix::from_sorted_rows(
            last + 1,
            [
                (0..65)
                    .map(|id| (id, 1.))
                    .chain([(last, 1.)])
                    .collect::<Vec<_>>(),
                vec![(0, f32::MAX), (last, 0.5)],
            ],
        )?;
        let mut session = index.search_session();
        let query = [(0, 1.), (1, 2.)];
        let mut ids = (1..32).collect::<Vec<u32>>();
        ids.push(last as u32);
        assert_eq!(
            session.search_within(&query, &ids, 2)?,
            [(last as u32, 2.), (1, 1.)]
        );
        assert!(session.buffer_bytes() < 1024);
        for bad in [&[1, 1][..], &[2, 1], &[last as u32 + 1]] {
            assert!(session.search_within(&[], bad, 1).is_err());
        }
        assert!(session.search_within(&[(1, f32::NAN)], &[], 1).is_err());
        assert!(session.search_within(&[], &[], 65537).is_err());
        assert!(session.search_within(&query, &[0, 1], 1).is_err());
        assert_eq!(session.search_within(&query, &[1], 1)?, [(1, 1.)]);
        Ok(())
    }
}
