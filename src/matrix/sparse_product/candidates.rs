//! A read-only map from original columns to compact score offsets. Build
//! once per request or share across both sources and every lane of a batch.
use super::{Cell, CsrMatrix, source::rank_key};
use anyhow::{Result, ensure};

pub(super) fn validate_ids(ids: &[u32], width: usize, kind: &str) -> Result<()> {
    ensure!(
        ids.last().is_none_or(|&id| (id as usize) < width) && ids.windows(2).all(|w| w[0] < w[1]),
        "expected unique, sorted {kind} IDs in bounds"
    );
    Ok(())
}

// Popcount of the preceding bits gives the offset from the first candidate
// in this block. Block size and bit width must match.
#[derive(Clone, Copy, Default)]
struct Block {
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

#[derive(Default)]
pub(super) struct CandidateTable(Vec<Block>);

#[derive(Clone, Copy)]
pub(super) struct Candidates<'a> {
    ids: &'a [u32],
    base: u32,
    blocks: &'a [Block],
}

impl CandidateTable {
    pub(super) fn buffer_bytes(&self) -> usize {
        self.0.capacity() * size_of::<Block>()
    }

    pub(super) fn prepare<'a>(
        &'a mut self,
        ids: &'a [u32],
        width: usize,
    ) -> Result<Candidates<'a>> {
        validate_ids(ids, width, "eligible")?;
        self.0.clear();
        let base = ids.first().copied().unwrap_or_default() / 32;
        if ids.len() >= 16 {
            let count = (ids[ids.len() - 1] / 32 - base + 1) as usize;
            // At most 256 KiB and 16 blocks per candidate. Don't grow the
            // table geometrically past that cap when the range changes.
            if count <= (1 << 15) && count <= ids.len().saturating_mul(16) {
                self.0.try_reserve_exact(count)?;
                self.0.resize(count, Block::default());
                for (i, &id) in ids.iter().enumerate() {
                    self.0[(id / 32 - base) as usize].add(id, i);
                }
            }
        }
        Ok(Candidates {
            ids,
            base,
            blocks: &self.0,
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

impl Candidates<'_> {
    fn position(self, id: u32) -> Option<usize> {
        if self.blocks.is_empty() {
            return self.ids.binary_search(&id).ok();
        }
        let offset = (id / 32).wrapping_sub(self.base);
        self.blocks.get(offset as usize)?.position(id)
    }

    fn reset(self, row: &mut Vec<Cell>) -> Result<()> {
        row.clear();
        row.try_reserve(self.ids.len())?;
        row.extend(self.ids.iter().map(|&id| (id, 0.)));
        Ok(())
    }

    /// Only eligible columns participate in the product. Check even the
    /// hidden ones for overflow, then hide them before choosing the winners.
    pub(super) fn shortlist(
        self,
        query: &[Cell],
        index: &CsrMatrix,
        hidden: impl IntoIterator<Item = u32>,
        hits: &mut Vec<Cell>,
        k: usize,
    ) -> Result<()> {
        if query.is_empty() || self.ids.is_empty() {
            hits.clear();
            return Ok(());
        }
        self.reset(hits)?;
        if self.blocks.is_empty() {
            for &(feature, weight) in query {
                intersect(index.row(feature as usize)?, weight, self.ids, hits);
            }
        } else {
            let end = self.base + self.blocks.len() as u32;
            for &(feature, weight) in query {
                let mut row = index.row(feature as usize)?;
                if row.len() > self.blocks.len() * 32 {
                    row = &row[row.partition_point(|p| p.0 / 32 < self.base)..];
                    row = &row[..row.partition_point(|p| p.0 / 32 < end)];
                }
                for &(id, value) in row {
                    if let Some(i) = self.position(id) {
                        hits[i].1 += weight * value;
                    }
                }
            }
        }
        ensure!(
            hits.iter().all(|p| p.1.is_finite()),
            "matrix product overflow in eligible columns"
        );
        for id in hidden {
            if let Some(i) = self.position(id) {
                hits[i].1 = 0.;
            }
        }
        hits.retain(|p| p.1 > 0.);
        if hits.len() > k {
            hits.select_nth_unstable_by_key(k, rank_key);
            hits.truncate(k);
        }
        Ok(())
    }

    /// Reuse the same compact offsets and scratch for the two sets of
    /// votes. Both lists are subsets of this map by construction.
    pub(super) fn fuse(self, rows: &[Vec<Cell>; 2], votes: &mut Vec<Cell>) -> Result<()> {
        if rows.iter().all(Vec::is_empty) {
            votes.clear();
            return Ok(());
        }
        self.reset(votes)?;
        for &(id, vote) in rows.iter().flatten() {
            votes[self.position(id).expect("vote outside candidate set")].1 += vote;
        }
        Ok(())
    }
}
