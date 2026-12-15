//! An optional accelerator for immutable, sorted terms. Never persist this
//! table: the ordered strings alone define the model's feature identities.

// A zero slot is empty. Otherwise the low 20 bits are the column plus one
// and the high 12 bits filter collisions before touching the string.
const COLUMN: u32 = (1 << 20) - 1;
// Large dictionaries can have isolated long clusters even at half load.
// Cap work on both insertion and lookup, including adversarial collisions.
const PROBES: usize = 64;
const MAX_BYTES: usize = 256;

#[derive(Clone, Debug)]
pub(super) struct Index(Box<[u32]>);

// FNV-1a with a final mix. Only a hint: neither correctness nor the probe
// bound relies on well-distributed hashes or trusted input.
fn hash(term: &str) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in term.bytes() {
        h = (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
    }
    (h ^ (h >> 32)).wrapping_mul(0x9e37_79b9_7f4a_7c15)
}

fn probes(h: u64, len: usize) -> impl Iterator<Item = usize> {
    // Scale the high 32 bits into 0..len without rounding len up to a
    // power of two. len <= 2 * COLUMN, so the product fits in u64.
    let first = (((h >> 32) * len as u64) >> 32) as usize;
    (first..len).chain(0..first).take(PROBES)
}

impl Index {
    pub(super) fn build(terms: &[String]) -> Option<Self> {
        if !(16..=COLUMN as usize).contains(&terms.len()) {
            return None;
        }
        let len = 2 * terms.len();
        let mut slots = Vec::new();
        slots.try_reserve_exact(len).ok()?;
        slots.resize(len, 0);
        for (i, term) in terms.iter().enumerate() {
            if term.len() > MAX_BYTES {
                return None;
            }
            let h = hash(term);
            // Discard the whole table if a term would need a longer probe.
            let slot = probes(h, len).find(|&p| slots[p] == 0)?;
            slots[slot] = (h as u32 & !COLUMN) | (i as u32 + 1);
        }
        Some(Self(slots.into_boxed_slice()))
    }

    pub(super) fn bytes(&self) -> usize {
        size_of_val(&*self.0)
    }

    pub(super) fn find(&self, terms: &[String], term: &str) -> Option<usize> {
        if term.len() > MAX_BYTES {
            return None;
        }
        let h = hash(term);
        for p in probes(h, self.0.len()) {
            let slot = self.0[p];
            if slot == 0 {
                return None;
            }
            if (slot ^ h as u32) & !COLUMN == 0 {
                let column = ((slot & COLUMN) - 1) as usize;
                if terms[column] == term {
                    return Some(column);
                }
            }
        }
        // Construction used this same probe sequence and there are no deletes.
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::features::BinaryVocabulary;
    use anyhow::Result;
    use std::collections::BTreeMap;

    // Force the first probe to be the last slot, so collisions wrap past zero.
    fn colliding(width: usize) -> impl Iterator<Item = String> {
        (0..100_000)
            .map(|i| format!("x{i}"))
            .filter(move |s| probes(hash(s), 2 * width).next() == Some(2 * width - 1))
    }

    #[test]
    fn same_slot_and_tag_still_require_exact_equality() -> Result<()> {
        let mut tags = BTreeMap::<u32, Vec<String>>::new();
        let mut collision = colliding(16)
            .find_map(|word| {
                let group = tags.entry(hash(&word) as u32 & !COLUMN).or_default();
                group.push(word);
                (group.len() == 3).then(|| std::mem::take(group))
            })
            .unwrap();
        let absent = collision.pop().unwrap();
        collision.extend((0..14).map(|i| format!("z{i}")));
        collision.sort_unstable();
        let v = BinaryVocabulary::from_terms(collision.clone(), Default::default())?;
        assert_eq!(v.lookup_bytes(), 128);
        assert_eq!(v.column(&absent), None);
        for (i, s) in collision.iter().enumerate() {
            assert_eq!(v.column(s), Some(i));
        }
        Ok(())
    }

    #[test]
    fn last_probe_succeeds_then_fallback_preserves_the_whole_dictionary() -> Result<()> {
        for n in [PROBES, PROBES + 1] {
            let mut keys = colliding(n);
            let mut terms = keys.by_ref().take(n).collect::<Vec<_>>();
            terms.sort_unstable();
            let v = BinaryVocabulary::from_terms(terms, Default::default())?;
            assert_eq!(v.lookup_bytes(), if n == PROBES { 8 * n } else { 0 });
            assert_eq!(v.column(&keys.next().unwrap()), None);
            for (i, s) in v.terms().enumerate() {
                assert_eq!(v.column(s), Some(i));
            }
        }
        Ok(())
    }
}
