//! One deterministic stream per epoch, addressed by the first row in
//! the block. The trainer, inspection API and field guide use this order.
use anyhow::{Result, ensure};
use rand::{SeedableRng, seq::SliceRandom};
use rand_chacha::ChaCha8Rng;
use serde::Serialize;

pub(super) fn permute<T>(items: &mut [T], seed: u64, completed_epochs: u32, block_start: u64) {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    rng.set_stream(u64::from(completed_epochs));
    rng.set_word_pos(u128::from(block_start) << 10);
    items.shuffle(&mut rng);
}

/// One planned optimizer update on ungrouped rows. See `Inspection::preview_batch`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct BatchPreview {
    /// One-based epoch number.
    pub epoch: u32,
    /// One-based batch number within this epoch.
    pub batch: u64,
    /// Zero-based position of the first training record in the source block.
    pub block_start: u64,
    /// Actual block length, including a possible short last block.
    pub block_rows: usize,
    /// Zero-based record positions in the order presented to the network.
    pub row_ids: Vec<u64>,
}

impl BatchPreview {
    // The caller validates epoch and buffer sizes. Check the batch number
    // before multiplying: the file can be much longer than a usize.
    pub(super) fn new(
        rows: u64,
        size: usize,
        capacity: usize,
        seed: u64,
        epoch: u32,
        batch: u64,
    ) -> Result<Self> {
        let count = rows.div_ceil(size as u64);
        ensure!((1..=count).contains(&batch), "batch must be in 1..={count}");
        let position = (batch - 1) * size as u64;
        let offset = position % capacity as u64;
        let block_start = position - offset;
        let block_rows = (rows - block_start).min(capacity as u64) as usize;
        let mut order: Vec<u32> = (0..block_rows as u32).collect();
        permute(&mut order, seed, epoch - 1, block_start);
        let row_ids = order[offset as usize..]
            .iter()
            .take(size)
            .map(|&i| block_start + u64::from(i))
            .collect();
        Ok(Self {
            epoch,
            batch,
            block_start,
            block_rows,
            row_ids,
        })
    }
}
