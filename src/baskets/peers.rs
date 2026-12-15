//! Binary shopper cosine votes over one frozen purchase history.
use super::Snapshot;
use crate::matrix::CsrMatrix;
use anyhow::{Result, ensure};
use std::{cmp::Ordering, collections::BinaryHeap, mem};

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

struct Peer {
    row: u32,
    shared: u16,
    length: u16,
}

impl Peer {
    fn weight(&self, query_len: usize) -> f64 {
        f64::from(self.shared) / ((query_len * usize::from(self.length)) as f64).sqrt()
    }
}

// Best first, so the max-heap exposes the worst retained match.
impl Ord for Peer {
    fn cmp(&self, other: &Self) -> Ordering {
        // Squared cosine without the common query norm. Products <= 4096³.
        let left = u64::from(self.shared).pow(2) * u64::from(other.length);
        let right = u64::from(other.shared).pow(2) * u64::from(self.length);
        right.cmp(&left).then(self.row.cmp(&other.row))
    }
}

impl PartialOrd for Peer {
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

/// Per-query workspace. Only shoppers reached through postings need resetting.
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
        let limit = ks[ks.len() - 1];
        self.counts.resize(shoppers, 0);
        for &(item, _) in query {
            for &id in buyers.posting(item as usize) {
                let count = &mut self.counts[id as usize];
                if *count == 0 {
                    self.touched.push(id);
                }
                *count += 1;
            }
        }

        // Reuse the same allocation for the heap and the sorted prefix.
        self.peers.clear();
        let mut heap = BinaryHeap::from(mem::take(&mut self.peers));
        for id in self.touched.drain(..) {
            let shared = mem::take(&mut self.counts[id as usize]);
            if id as usize == row {
                continue;
            }
            let peer = Peer {
                row: id,
                shared,
                length: buyers.lengths[id as usize],
            };
            if heap.len() < limit {
                heap.push(peer);
            } else if peer < *heap.peek().unwrap() {
                *heap.peek_mut().unwrap() = peer;
            }
        }
        self.peers = heap.into_sorted_vec();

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
        assert_eq!(text.lines().count(), 6);
        for line in text.lines() {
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
