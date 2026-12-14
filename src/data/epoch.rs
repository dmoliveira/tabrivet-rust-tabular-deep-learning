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
    settings: &'a Training,
    number: u32,
    cursor: Cursor,
    block: &'a mut Batch,
    order: Vec<usize>,
    groups: Vec<std::ops::Range<usize>>,
    group_index: usize,
    batch: Batch,
}

impl<'a> Epoch<'a> {
    pub fn new(
        path: &Path,
        profile: &'a Profile,
        settings: &'a Training,
        number: u32,
        cursor: Cursor,
        block: &'a mut Batch,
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
            block,
            order: vec![],
            groups: vec![],
            group_index: 0,
            batch: Batch::default(),
        })
    }

    fn read_block(&mut self) -> Result<()> {
        let settings = self.settings;
        self.cursor.offset = self.rows.position();
        self.block.clear();
        self.groups.clear();
        let grouped = self.profile.schema.group.is_some();
        while grouped || self.block.y.len() < settings.batch_size * settings.shuffle_batches {
            let Some(row) = self.rows.next()? else { break };
            if row.new_group {
                if self.groups.len() == settings.shuffle_batches {
                    self.rows.defer_group();
                    break;
                }
                let start = self.block.y.len();
                self.groups.push(start..start);
            }
            if let Some(group) = self.groups.last_mut() {
                group.end += 1;
                ensure!(
                    group.len() <= settings.batch_size,
                    "training group exceeds batch_size"
                );
            }
            self.block.append_record(self.profile, &row)?;
        }
        if self.block.y.is_empty() {
            return Ok(());
        }
        ensure!(
            self.cursor.consumed < self.block.y.len(),
            "invalid checkpoint block position"
        );
        let mut rng = ChaCha8Rng::seed_from_u64(settings.seed);
        rng.set_stream(u64::from(self.number));
        rng.set_word_pos(u128::from(self.cursor.block_start) << 10);
        if grouped {
            self.groups.shuffle(&mut rng);
            self.group_index = 0;
            for group in &self.groups {
                if self.order.len() < self.cursor.consumed {
                    ensure!(
                        self.order.len() + group.len() <= self.cursor.consumed,
                        "checkpoint splits a query group"
                    );
                    self.group_index += 1;
                }
                self.order.extend(group.clone());
            }
        } else {
            self.order.extend(0..self.block.y.len());
            self.order.shuffle(&mut rng);
        }
        Ok(())
    }

    pub fn next(&mut self) -> Result<Option<(&Batch, Cursor)>> {
        if self.order.is_empty() {
            self.read_block()?;
            if self.order.is_empty() {
                return Ok(None);
            }
        }
        let size = if self.groups.is_empty() {
            self.settings.batch_size
        } else {
            let n = self.groups[self.group_index].len();
            self.group_index += 1;
            n
        };
        let (end, next) = self
            .cursor
            .advance(size, self.order.len(), self.rows.position());
        self.batch.clear();
        let width = self.profile.inputs();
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
