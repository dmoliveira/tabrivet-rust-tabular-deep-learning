//! Binary shopper cosine votes over one frozen purchase history.
use super::Snapshot;
use crate::matrix::CsrMatrix;
use anyhow::{Result, ensure};
use std::{cmp::Ordering, mem};

pub(super) fn validate(ks: &[usize]) -> Result<()> {
    ensure!(
        ks.len() <= 8
            && ks.iter().all(|k| (1..=4096).contains(k))
            && ks.windows(2).all(|w| w[0] < w[1]),
        "expected up to eight strictly increasing shopper counts in 1..=4096"
    );
    Ok(())
}

/// A positive match in a frozen purchase history.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
pub struct ShopperMatch {
    /// Row in [`Snapshot::history`] and [`Snapshot::shoppers`].
    pub row: usize,
    /// Number of distinct products bought by both shoppers.
    pub shared: usize,
    /// Binary cosine similarity, used as the vote weight.
    pub weight: f64,
}

/// One shopper's neighborhood and its weighted vote for each product.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct ShopperVotes {
    /// Strongest matches first; ties favor the smaller shopper ID.
    pub neighbors: Vec<ShopperMatch>,
    /// One fraction in [0, 1] per catalog item, zero when no peers match.
    /// A shopper may vote for many products. These values need not sum to one.
    pub votes: Vec<f32>,
}

impl Snapshot<'_> {
    pub(super) fn postings(&self) -> Result<&Buyers> {
        self.postings
            .get_or_init(|| Buyers::new(&self.history))
            .as_ref()
            .map_err(|e| anyhow::anyhow!("indexing earlier shoppers: {e:#}"))
    }

    /// Explain `vote{k}` for one history row, with `k` in 1..=4096.
    /// Match by **distinct products** bought before the cutoff, excluding
    /// the shopper themself and zero overlaps. Divide the cosine weight of
    /// peers who bought each product by the total retained weight.
    ///
    /// The first call indexes buyers by product. Use [`Self::rerank`] or
    /// [`Self::candidates_csv_with_votes`] to reuse scratch across shoppers.
    ///
    /// ```
    /// use tabrivet::{baskets::PurchaseLog, matrix::DenseMatrix};
    /// let items = DenseMatrix::from_flat(1, vec![1.; 3])?;
    /// let log = PurchaseLog::new(items, [(1, 7, 0), (2, 8, 0), (3, 8, 1), (4, 7, 2)])?;
    /// let past = log.before(4)?;
    /// let result = past.shopper_votes(0, 10)?;
    /// assert_eq!(past.shoppers()[result.neighbors[0].row], 8);
    /// assert_eq!(result.votes, [1., 1., 0.]);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn shopper_votes(&self, row: usize, k: usize) -> Result<ShopperVotes> {
        validate(&[k])?;
        let length = self.history.row(row)?.len();
        let mut scratch = Votes::default();
        scratch.fill(&self.history, self.postings()?, row, &[k])?;
        Ok(ShopperVotes {
            neighbors: scratch
                .peers
                .iter()
                .map(|p| ShopperMatch {
                    row: p.row as usize,
                    shared: usize::from(p.shared),
                    weight: p.weight(length),
                })
                .collect(),
            votes: scratch.values,
        })
    }
}

/// Item postings in ascending history row (numeric shopper ID) order.
pub(super) struct Buyers {
    offsets: Vec<usize>,
    rows: Vec<u32>,
    lengths: Vec<u16>,
}

impl Buyers {
    pub(super) fn new(history: &CsrMatrix) -> Result<Self> {
        let (shoppers, items) = history.shape();
        ensure!(items <= 4096, "expected at most 4096 products");
        // CSR axes fit i32. Each product occurs at most once per shopper.
        let lengths = history.row_lengths().map(|n| n as u16).collect();
        let mut offsets = vec![0; items + 1];
        for row in 0..shoppers {
            for &(item, _) in history.row(row)? {
                offsets[item as usize + 1] += 1;
            }
        }
        for i in 0..items {
            offsets[i + 1] += offsets[i];
        }
        let mut rows = vec![0; offsets[items]];
        let mut next = offsets[..items].to_vec();
        for row in 0..shoppers {
            for &(item, _) in history.row(row)? {
                let cursor = &mut next[item as usize];
                rows[*cursor] = row as u32;
                *cursor += 1;
            }
        }
        Ok(Self {
            offsets,
            rows,
            lengths,
        })
    }

    fn posting(&self, item: usize) -> &[u32] {
        &self.rows[self.offsets[item]..self.offsets[item + 1]]
    }
}

#[derive(Clone, Copy)]
struct Peer {
    row: u32,
    shared: u16,
    length: u16,
}

impl Peer {
    fn weight(&self, query_len: usize) -> f64 {
        f64::from(self.shared) / ((query_len * usize::from(self.length)) as f64).sqrt()
    }

    fn cross(&self, other: &Self) -> (u64, u64) {
        // Squared cosine without the common query norm. Products <= 4096³.
        let left = u64::from(self.shared).pow(2) * u64::from(other.length);
        let right = u64::from(other.shared).pow(2) * u64::from(self.length);
        (left, right)
    }
}

impl Ord for Peer {
    fn cmp(&self, other: &Self) -> Ordering {
        let (left, right) = self.cross(other);
        right.cmp(&left).then(self.row.cmp(&other.row))
    }
}

impl PartialOrd for Peer {
    // Sorting and partitioning only need a strict predicate, best first.
    fn lt(&self, other: &Self) -> bool {
        let (left, right) = self.cross(other);
        (left > right) | ((left == right) & (self.row < other.row))
    }

    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Peer {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for Peer {}

/// Per-query workspace. The candidate buffer doubles as the sorted result.
#[derive(Default)]
pub(super) struct Votes {
    counts: Vec<u16>,
    touched: Vec<u32>,
    peers: Vec<Peer>,
    sums: Vec<f64>,
    values: Vec<f32>,
    width: usize,
}

impl Votes {
    /// Use the index for this history and 1–8 validated, increasing k's in 1..=4096.
    pub(super) fn fill(
        &mut self,
        history: &CsrMatrix,
        buyers: &Buyers,
        row: usize,
        ks: &[usize],
    ) -> Result<()> {
        let query = history.row(row)?;
        let (shoppers, items) = history.shape();
        debug_assert_eq!(shoppers, buyers.lengths.len());
        debug_assert_eq!(items + 1, buyers.offsets.len());
        self.select(buyers, row, query, ks[ks.len() - 1]);

        self.width = ks.len();
        self.values.resize(items * self.width, 0.);
        if self.peers.is_empty() {
            self.values.fill(0.);
            return Ok(());
        }
        self.sums.clear();
        self.sums.resize(items, 0.);
        let mut total = 0.;
        let mut used = 0;
        for (slot, &k) in ks.iter().enumerate() {
            let end = k.min(self.peers.len());
            for peer in &self.peers[used..end] {
                let weight = peer.weight(query.len());
                total += weight;
                for &(item, _) in history.row(peer.row as usize)? {
                    self.sums[item as usize] += weight;
                }
            }
            used = end;
            for (votes, &sum) in self.values.chunks_exact_mut(self.width).zip(&self.sums) {
                votes[slot] = (sum / total) as f32;
            }
        }
        Ok(())
    }

    // Every posting is nonempty, sorted and includes the query. Emit each
    // positive non-self overlap once. Zeroes never pass the admission bound.
    fn select(&mut self, buyers: &Buyers, row: usize, query: &[(u32, f32)], limit: usize) {
        let shoppers = buyers.lengths.len();
        let postings = || query.iter().map(|&(i, _)| buyers.posting(i as usize));
        let visits = postings().map(<[u32]>::len).sum::<usize>();
        let pair = match query {
            [(i, _), (j, _)] => {
                let a = buyers.posting(*i as usize);
                let b = buyers.posting(*j as usize);
                Some(if a.len() <= b.len() { (a, b) } else { (b, a) })
            }
            _ => None,
        };
        if visits == query.len() {
            self.peers.clear();
        } else if query.len() == 1 || pair.is_some_and(|(a, b)| a == b) {
            // Coincident lists need neither counting nor a second traversal.
            let candidates = buyers.posting(query[0].0 as usize).iter().map(|&id| Peer {
                row: id,
                shared: u16::from(id as usize != row) * query.len() as u16,
                length: buyers.lengths[id as usize],
            });
            Self::compact::<true>(&mut self.peers, candidates, limit);
        } else if let Some((a, b)) = pair
            && {
                // Mark the shorter list and replay both if that work fits
                // within the alternative's span of shopper IDs.
                let last = a[a.len() - 1].max(b[b.len() - 1]);
                let span = (last - a[0].min(b[0])) as usize + 1;
                visits <= span - a.len()
            }
        {
            self.counts.resize(shoppers, 0);
            for &id in a {
                self.counts[id as usize] = 1;
            }
            self.counts[row] = 0;
            // b consumes common marks; a emits only its remaining matches.
            // The concatenation is not ordered, so compare row IDs on ties.
            let candidates = b
                .iter()
                .map(|&id| (id, u16::from(id as usize != row)))
                .chain(a.iter().map(|&id| (id, 0)))
                .map(|(id, n)| Peer {
                    row: id,
                    shared: n + mem::take(&mut self.counts[id as usize]),
                    length: buyers.lengths[id as usize],
                });
            Self::compact::<false>(&mut self.peers, candidates, limit);
        } else if pair.is_none()
            && (visits <= shoppers / 6 || (visits <= shoppers / 2 && limit <= visits / 128))
        {
            // Sparse lists: record first touches rather than scanning the
            // entire span. Favor this for longer when retaining very few peers.
            self.counts.resize(shoppers, 0);
            for ids in postings() {
                for &id in ids {
                    let count = &mut self.counts[id as usize];
                    if *count == 0 && id as usize != row {
                        self.touched.push(id);
                    }
                    *count += 1;
                }
            }
            self.counts[row] = 0;
            let candidates = self.touched.drain(..).map(|id| Peer {
                row: id,
                shared: mem::take(&mut self.counts[id as usize]),
                length: buyers.lengths[id as usize],
            });
            Self::compact::<false>(&mut self.peers, candidates, limit);
        } else {
            self.counts.resize(shoppers, 0);
            let (mut first, mut last) = (row, row);
            for ids in postings() {
                first = first.min(ids[0] as usize);
                last = last.max(ids[ids.len() - 1] as usize);
                for &id in ids {
                    self.counts[id as usize] += 1;
                }
            }
            self.counts[row] = 0;
            let candidates = self.counts[first..=last]
                .iter_mut()
                .zip(&buyers.lengths[first..=last])
                .enumerate()
                .map(|(id, (count, &length))| Peer {
                    row: (first + id) as u32,
                    shared: mem::take(count),
                    length,
                });
            Self::compact::<true>(&mut self.peers, candidates, limit);
        }
        if self.peers.len() > limit {
            self.peers.select_nth_unstable(limit);
            self.peers.truncate(limit);
        }
        self.peers.sort_unstable();
    }

    // Each full batch leaves the best k, including its worst member as
    // the next admission bound. A rejection already has k better peers.
    fn compact<const ORDERED: bool>(
        peers: &mut Vec<Peer>,
        candidates: impl Iterator<Item = Peer>,
        limit: usize,
    ) {
        let mut worst = Peer {
            row: 0,
            shared: 0,
            length: 1,
        };
        let bound = candidates.size_hint().1.unwrap_or(2 * limit);
        peers.resize((2 * limit).min(bound), worst);
        let mut n = 0;
        for peer in candidates {
            peers[n] = peer;
            // In ascending row order a later tie cannot beat the bound.
            n += usize::from(if ORDERED {
                let (left, right) = peer.cross(&worst);
                left > right
            } else {
                peer < worst
            });
            if n == 2 * limit {
                worst = *peers.select_nth_unstable(limit - 1).1;
                n = limit;
            }
        }
        peers.truncate(n);
    }

    /// Votes in the last successful fill's cutoff order, for a catalog item.
    pub(super) fn item(&self, item: usize) -> &[f32] {
        let start = item * self.width;
        &self.values[start..start + self.width]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{baskets::PurchaseLog, matrix::DenseMatrix};

    #[test]
    #[ignore = "requires the pinned Lean toolchain"]
    fn lean_shopper_cosine_order() -> Result<()> {
        let out = std::process::Command::new("lean")
            .current_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("proofs"))
            .args(["--run", "Shoppers.lean"])
            .output()?;
        let text = std::str::from_utf8(&out.stdout)?;
        ensure!(
            out.status.success(),
            "{text}\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let mut lines = text.lines();
        assert_eq!(lines.clone().count(), 8);
        for line in lines.by_ref().take(6) {
            let fields = line
                .split_whitespace()
                .map(str::parse::<u16>)
                .collect::<Result<Vec<_>, _>>()?;
            let [i, x, m, j, y, n, code] = fields[..] else {
                anyhow::bail!("invalid shopper fixture: {line}");
            };
            let a = Peer {
                row: i.into(),
                shared: x,
                length: m,
            };
            let b = Peer {
                row: j.into(),
                shared: y,
                length: n,
            };
            let expected = [Ordering::Less, Ordering::Equal, Ordering::Greater][usize::from(code)];
            assert_eq!(a.cmp(&b), expected, "{line}");
            assert_eq!(b.cmp(&a), expected.reverse(), "{line}");
            assert_eq!(a < b, expected.is_lt(), "{line}");
        }
        let data = [
            (0, 1),
            (1, 1),
            (1, 2),
            (1, 4),
            (1, 3),
            (2, 8),
            (2, 4),
            (2, 3),
            (2, 4),
            (2, 2),
        ];
        let mut peers = vec![];
        for (ordered, ids) in [
            (true, &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9][..]),
            (false, &[0, 8, 7, 3, 4, 1, 6, 5, 2]),
        ] {
            let candidates = ids.iter().map(|&i| {
                let (shared, length) = data[i];
                Peer {
                    row: i as u32,
                    shared,
                    length,
                }
            });
            if ordered {
                Votes::compact::<true>(&mut peers, candidates, 2);
            } else {
                Votes::compact::<false>(&mut peers, candidates, 2);
            }
            peers.sort_unstable();
            assert_eq!(
                lines.next().unwrap(),
                format!("{} {}", peers[0].row, peers[1].row)
            );
        }
        Ok(())
    }

    #[test]
    fn mixed_histories_match_an_exhaustive_sort_and_vote() -> Result<()> {
        // Empty, identical, overlapping and dispersed lists. Exclusive bits
        // near the ends force noncontiguous matches and out-of-order ties.
        let baskets = (0..513_u32)
            .map(|i| match i {
                0 | 512 => 0b111 << 8,
                1 | 510 => 0b011 << 8,
                2 | 511 => 0b011 << 12,
                3 => 0,
                4 => 1 << 8,
                5 => 1 << 9,
                _ => i.wrapping_mul(157) % 256,
            })
            .collect::<Vec<u32>>();
        let history = CsrMatrix::from_sorted_rows(
            14,
            baskets.iter().map(|&bits| {
                (0..14)
                    .filter(move |i| (bits >> i) & 1 == 1)
                    .map(|i| (i, 1.))
            }),
        )?;
        let index = Buyers::new(&history)?;
        let mut scratch = Votes::default();
        for (row, &bits) in baskets.iter().enumerate() {
            let mut all = baskets
                .iter()
                .enumerate()
                .filter_map(|(i, &b)| {
                    let n = (bits & b).count_ones();
                    (i != row && n > 0).then_some((i, n, b.count_ones()))
                })
                .collect::<Vec<_>>();
            // Stable sort retains ascending IDs on equal rational scores.
            all.sort_by(|a, b| (b.1 * b.1 * a.2).cmp(&(a.1 * a.1 * b.2)));
            for ks in [&[1][..], &[2, 5], &[1, 7, 50, 200, 4096]] {
                scratch.fill(&history, &index, row, ks)?;
                let top = &all[..all.len().min(*ks.last().unwrap())];
                assert!(
                    scratch
                        .peers
                        .iter()
                        .map(|p| p.row as usize)
                        .eq(top.iter().map(|p| p.0)),
                    "row {row} {ks:?}"
                );
                let mut sum = [0.; 14];
                let mut total = 0.;
                for (slot, &k) in ks.iter().enumerate() {
                    let start = if slot == 0 { 0 } else { ks[slot - 1] };
                    for &(i, n, m) in top.iter().take(k).skip(start) {
                        let w = f64::from(n) / f64::from(bits.count_ones() * m).sqrt();
                        total += w;
                        for (j, s) in sum.iter_mut().enumerate() {
                            if (baskets[i] >> j) & 1 == 1 {
                                *s += w;
                            }
                        }
                    }
                    for (j, s) in sum.iter().enumerate() {
                        let expected = if total > 0. { (s / total) as f32 } else { 0. };
                        assert_eq!(
                            scratch.item(j)[slot].to_bits(),
                            expected.to_bits(),
                            "row {row} item {j} k {k}"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn exact_tie_prefers_lower_id_despite_visit_order_and_repeat_days() -> Result<()> {
        // {0,1,2} encounters shopper 42 first. Its two overlaps out of
        // four tie shopper 17's one out of one, even with repeated visits.
        let log = PurchaseLog::new(
            DenseMatrix::from_flat(1, vec![1.; 5])?,
            [
                (1, 17, 2),
                (1, 17, 2),
                (2, 17, 2),
                (1, 42, 0),
                (1, 42, 1),
                (1, 42, 3),
                (1, 42, 4),
                (2, 42, 4),
                (3, 42, 4),
                (1, u64::MAX, 0),
                (2, u64::MAX, 0),
                (1, u64::MAX, 1),
                (1, u64::MAX, 2),
            ],
        )?;
        let past = log.before(4)?;
        assert!(past.shopper_votes(2, 0).is_err());
        assert!(past.shopper_votes(3, 1).is_err());
        assert!(past.postings.get().is_none());
        let first = past.shopper_votes(2, 1)?;
        assert_eq!(first.votes, [0., 0., 1., 0., 0.]);
        assert_eq!(past.shoppers()[first.neighbors[0].row], 17);
        let both = past.shopper_votes(2, 4096)?;
        assert_eq!(both.neighbors.len(), 2);
        assert_eq!(both.neighbors[1].shared, 2);
        assert_eq!(both.neighbors[0].weight, both.neighbors[1].weight);
        assert_eq!(both.votes, [0.5; 5]);
        assert!(past.related.get().is_none());
        Ok(())
    }

    #[test]
    fn reuse_resets_disjoint_and_weighted_queries() -> Result<()> {
        let h = CsrMatrix::from_sorted_rows(
            5,
            [
                vec![(1, 9.)],
                vec![(1, 2.), (2, 15.), (3, 1.), (4, 1.)],
                vec![(0, 1.)],
                vec![(1, 1.)],
            ],
        )?;
        let b = Buyers::new(&h)?;
        let mut v = Votes::default();
        for row in [0, 2, 3, 2, 0] {
            v.fill(&h, &b, row, &[1, 2, 3])?;
            if row == 2 {
                assert_eq!(v.values, [0.; 15]);
            } else {
                assert_eq!(v.item(1), [1.; 3]);
                assert_eq!(v.item(4), [0., 1. / 3., 1. / 3.]);
            }
        }
        let single = CsrMatrix::from_triplets(1, 2, [(0, 1, 3.)])?;
        v.fill(&single, &Buyers::new(&single)?, 0, &[4096])?;
        assert_eq!(v.item(1), [0.]);
        Ok(())
    }

    #[test]
    fn full_catalog_support_and_large_tied_neighborhood() -> Result<()> {
        // 4095² / 4096 beats 4094² / 4094 by just 1 / 4096.
        let h = CsrMatrix::from_sorted_rows(
            4096,
            [4094, 4096, 4095].map(|len| (0..len).map(|i| (i, 1.))),
        )?;
        let mut v = Votes::default();
        v.fill(&h, &Buyers::new(&h)?, 2, &[1])?;
        assert_eq!(v.item(4095), [1.]);
        let tied = CsrMatrix::from_sorted_rows(
            4,
            (0..4098).map(|id| {
                let item = match id {
                    0 => 1,
                    4097 => 3,
                    _ => 2,
                };
                [(0, 1.), (item, 1.)]
            }),
        )?;
        let ks = [1, 2, 3, 7, 10, 50, 200, 4096];
        v.fill(&tied, &Buyers::new(&tied)?, 0, &ks)?;
        assert_eq!(v.item(0), [1.; 8]);
        assert_eq!(v.item(1), [0.; 8]);
        assert_eq!(v.item(2), [1.; 8]);
        assert_eq!(v.item(3), [0.; 8]);
        Ok(())
    }
}
