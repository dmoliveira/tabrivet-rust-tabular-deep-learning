//! Training-only input verification, shuffled batches and exact restart.
use super::{Batch, Cursor, Inputs, Profile, Rows};
use crate::config::{Config, Training};
use anyhow::{Result, ensure};
use rand::{SeedableRng, seq::SliceRandom};
use rand_chacha::ChaCha8Rng;
use sha2::{Digest, Sha256};
use std::{fs::File, io::Read, path::Path};

fn fingerprint(path: &Path, progress: &mut impl FnMut(u64) -> Result<()>) -> Result<String> {
    let mut read_bytes = 0u64;
    progress(0)?;
    let mut hash = Sha256::new();
    let mut file = File::open(path)?;
    let mut buf = vec![0; 256 * 1024];
    loop {
        let read = file.read(&mut buf)?;
        if read == 0 {
            break;
        }
        hash.update(&buf[..read]);
        read_bytes += read as u64;
        if read_bytes.is_multiple_of(64 * 1024 * 1024) {
            progress(read_bytes)?;
        }
    }
    Ok(hex::encode(hash.finalize()))
}

impl Inputs {
    pub(crate) fn verify(
        &self,
        config: &Config,
        mut progress: impl FnMut(u64) -> Result<()>,
    ) -> Result<()> {
        ensure!(
            fingerprint(&config.data.train, &mut progress)? == self.train.sha256,
            "training data changed since checkpoint"
        );
        ensure!(
            fingerprint(&config.data.validation, &mut progress)? == self.validation.sha256,
            "validation data changed since checkpoint"
        );
        Ok(())
    }
}

impl Cursor {
    // Keep the executable specification in proofs/Batch.lean in sync.
    // Config limits bound both the width and length well below usize::MAX.
    pub(super) fn advance(self, width: usize, length: usize, next_offset: u64) -> (usize, Self) {
        let end = self.consumed.saturating_add(width).min(length);
        let cursor = if end == length {
            Self {
                offset: next_offset,
                block_start: self.block_start + length as u64,
                consumed: 0,
            }
        } else {
            Self {
                consumed: end,
                ..self
            }
        };
        (end, cursor)
    }
}

pub(crate) struct Epoch<'a> {
    rows: Rows<'a>,
    profile: &'a Profile,
    settings: Training,
    number: u32,
    cursor: Cursor,
    block: Batch,
    order: Vec<usize>,
    batch: Batch,
}

impl<'a> Epoch<'a> {
    pub fn new(
        path: &Path,
        profile: &'a Profile,
        settings: Training,
        number: u32,
        cursor: Cursor,
    ) -> Result<Self> {
        let mut rows = Rows::open(path, &profile.schema, true)?;
        if cursor.offset != 0 {
            rows.seek(cursor.offset, cursor.block_start)?;
        }
        Ok(Self {
            rows,
            profile,
            settings,
            number,
            cursor,
            block: Batch::default(),
            order: vec![],
            batch: Batch::default(),
        })
    }

    pub fn next(&mut self) -> Result<Option<(&Batch, Cursor)>> {
        let size = self.settings.batch_size;
        if self.order.is_empty() {
            self.cursor.offset = self.rows.position();
            self.block.clear();
            for _ in 0..(size * self.settings.shuffle_batches) {
                let Some((values, y)) = self.rows.next()? else {
                    break;
                };
                self.block.append(self.profile, values, y)?;
            }
            if self.block.y.is_empty() {
                return Ok(None);
            }
            self.order.extend(0..self.block.y.len());
            ensure!(
                self.cursor.consumed < self.order.len(),
                "invalid checkpoint block position"
            );
            let mut rng = ChaCha8Rng::seed_from_u64(self.settings.seed);
            rng.set_stream(u64::from(self.number));
            rng.set_word_pos(u128::from(self.cursor.block_start) << 10);
            self.order.shuffle(&mut rng);
        }
        let (end, next) = self
            .cursor
            .advance(size, self.order.len(), self.rows.position());
        self.batch.clear();
        let width = self.profile.columns.len() * 2;
        for &row in &self.order[self.cursor.consumed..end] {
            self.batch
                .x
                .extend_from_slice(&self.block.x[row * width..(row + 1) * width]);
            self.batch.y.push(self.block.y[row]);
        }
        self.cursor = next;
        if end == self.order.len() {
            debug_assert_eq!(self.cursor.block_start, self.rows.count);
            self.order.clear();
        }
        Ok(Some((&self.batch, self.cursor)))
    }
}
