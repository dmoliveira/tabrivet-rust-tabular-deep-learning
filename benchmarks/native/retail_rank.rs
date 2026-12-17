//! Fingerprints shared by the dense filtering and CSR cosine studies.
use sha2::{Digest, Sha256};

/// Original product ID and the complete f64 score bits.
pub type Pair = (u32, u64);

pub fn record_ids(hash: &mut Sha256, shopper: u64, ids: &[usize]) {
    hash.update(shopper.to_le_bytes());
    hash.update((ids.len() as u32).to_le_bytes());
    for &id in ids {
        hash.update((id as u32).to_le_bytes());
    }
}

pub fn record(hash: &mut Sha256, list: impl ExactSizeIterator<Item = Pair>) {
    hash.update([list.len() as u8]);
    for (id, bits) in list {
        hash.update(id.to_le_bytes());
        hash.update(bits.to_le_bytes());
    }
}
