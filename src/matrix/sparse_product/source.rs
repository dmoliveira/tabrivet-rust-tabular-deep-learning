//! Retrieve one list for direct search or fusion. Reuse scratch for partial sums,
//! and the product lookup table for scores if the postings become broad.
use super::{Cell, CsrMatrix, EMPTY, Positions, keep_positive};
use anyhow::{Result, ensure};

pub(super) struct Source<'a, E> {
    pub positions: &'a mut Positions,
    pub work: &'a mut Vec<Cell>,
    pub excluded: E,
    pub i: usize,
    pub k: usize,
}

// Only for finite positive scores. Smaller keys rank first, including
// the ascending item ID tiebreak.
pub(super) fn rank_key(&(id, score): &Cell) -> u64 {
    (u64::from(!score.to_bits()) << 32) | u64::from(id)
}

const BLOCK: usize = 16;

// The k winning blocks each contain a distinct item ahead of every item
// in a discarded block. Equal maxima prefer the earlier block, whose IDs
// are all smaller. See proofs/Hybrid.lean for the cutoff argument.
fn dense_candidates(slots: &[u32], work: &mut Vec<Cell>, blocks: &mut Vec<Cell>, k: usize) -> bool {
    work.clear();
    let (full, tail) = slots.as_chunks::<BLOCK>();
    let mut padded = [0; BLOCK];
    padded[..tail.len()].copy_from_slice(tail);
    let mut finite = true;
    for (b, block) in full.iter().chain([&padded]).enumerate() {
        // A signed maximum against zero ignores negative scores. Fixed-size
        // reductions allow vectorization. Check even the losing blocks.
        finite &= block
            .iter()
            .fold(true, |ok, &x| ok & f32::from_bits(x).is_finite());
        let best = block.iter().fold(0i32, |v, &x| v.max(x as i32));
        if best > 0 {
            work.push(((b * BLOCK) as u32, f32::from_bits(best as u32)));
        }
    }
    if !finite {
        return false;
    }
    let mut cutoff = f32::from_bits(1); // smallest positive, including subnormals
    if work.len() > k {
        let (_, worst, _) = work.select_nth_unstable_by_key(k - 1, rank_key);
        cutoff = worst.1;
        work.truncate(k);
    }
    blocks.extend_from_slice(work);
    work.clear();
    for &(start, _) in blocks.iter() {
        for (j, &bits) in slots[start as usize..].iter().take(BLOCK).enumerate() {
            let score = f32::from_bits(bits);
            if score >= cutoff {
                work.push((start + j as u32, score));
            }
        }
    }
    blocks.clear();
    true
}

// Repeated postings often match a contiguous run of compact offsets.
// Check each ID and resume ordinary lookup at the first difference.
fn add_prefix(slots: &[u32], work: &mut [Cell], posting: &[Cell], weight: f32) -> usize {
    let Some(&(first, _)) = posting.first() else {
        return 0;
    };
    let Some(run) = work.get_mut(slots[first as usize] as usize..) else {
        return 0;
    };
    let mut matched = 0;
    for ((id, sum), &(next, value)) in run.iter_mut().zip(posting) {
        if *id != next {
            break;
        }
        *sum += weight * value;
        matched += 1;
    }
    matched
}

impl<E: Iterator<Item = u32> + Clone> Source<'_, E> {
    pub(super) fn shortlist(
        &mut self,
        input: &[Cell],
        rhs: &CsrMatrix,
        row: &mut Vec<Cell>,
    ) -> Result<()> {
        let (k, i) = (self.k, self.i);
        let slots = match &mut *self.positions {
            Positions::Direct(v) if v.len() >= 512 && k <= v.len() / 4 => v,
            other => {
                other.product(input, rhs, self.excluded.clone(), row, i)?;
                keep_positive(row, k);
                return Ok(());
            }
        };
        let work = &mut *self.work;
        work.clear();
        row.clear();
        let mut dense = false;
        // The dense pass expands at most 16k hits. Allow that much
        // compact space, or a third of the catalog if larger.
        let budget = (slots.len() / 3).max(BLOCK * k);
        for (p, &(inner, weight)) in input.iter().enumerate() {
            let mut posting = rhs.row(inner as usize)?;
            if !dense {
                posting = &posting[add_prefix(slots, work, posting, weight)..];
            }
            if posting.is_empty() {
                continue;
            }
            // Switch only above half the budget in distinct IDs (each
            // posting is unique). Finish compact if the last suffix fits.
            if !dense
                && (work.len() <= budget / 2 || p + 1 == input.len())
                && work.len() + posting.len() <= budget
            {
                for &(id, value) in posting {
                    let slot = &mut slots[id as usize];
                    if *slot == EMPTY {
                        *slot = work.len() as u32;
                        work.push((id, weight * value));
                    } else {
                        work[*slot as usize].1 += weight * value;
                    }
                }
                continue;
            }
            if !dense {
                // Change representation once, without regrouping additions.
                slots.fill(0);
                for &(id, value) in work.iter() {
                    slots[id as usize] = value.to_bits();
                }
                dense = true;
            }
            for &(id, value) in posting {
                let slot = &mut slots[id as usize];
                *slot = (f32::from_bits(*slot) + weight * value).to_bits();
            }
        }
        // Exclusions apply before selection but cannot hide overflow.
        let mut bad = false;
        if dense {
            for id in self.excluded.clone() {
                let slot = &mut slots[id as usize];
                bad |= !f32::from_bits(*slot).is_finite();
                *slot = 0;
            }
            bad |= !dense_candidates(slots, work, row, k);
            slots.fill(EMPTY);
        } else {
            for id in self.excluded.clone() {
                let offset = slots[id as usize];
                if offset != EMPTY {
                    let score = &mut work[offset as usize].1;
                    bad |= !score.is_finite();
                    *score = 0.;
                }
            }
            work.retain(|&(id, score)| {
                slots[id as usize] = EMPTY;
                bad |= !score.is_finite();
                score > 0.
            });
        }
        ensure!(!bad, "matrix product overflow in row {i}");
        if work.len() > k {
            work.select_nth_unstable_by_key(k, rank_key);
            work.truncate(k);
        }
        row.extend_from_slice(work);
        Ok(())
    }
}

#[cfg(test)]
mod tests;
