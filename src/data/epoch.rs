//! Training-only input verification, shuffled batches and exact restart.
use super::{Batch, Cursor, Inputs, Profile, Rows, order::permute};
use crate::config::{Config, Training};
use anyhow::{Result, ensure};
use sha2::{Digest, Sha256};
use std::{fs::File, io::Read, ops::Range, path::Path};

#[cfg(test)]
mod tests;

fn fingerprint(path: &Path, progress: &mut impl FnMut(u64) -> Result<()>) -> Result<String> {
    let mut read_bytes = 0u64;
    progress(0)?;
    #[cfg(feature = "parquet")]
    if super::parquet_manifest(path) {
        return super::parquet::fingerprint(path, progress);
    }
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

// Delay normalization, ramps, missing flags and one-hot expansion until a row
// reaches the minibatch. In particular, a missing number is still NaN
// here, and a category absent from a frozen vocabulary keeps its slot.
pub(super) struct Packed {
    values: Vec<f32>,
    slots: Vec<u16>,
    y: Vec<f32>,
    weights: Vec<f32>,
}

impl Packed {
    pub(super) fn clear(&mut self) {
        self.values.clear();
        self.slots.clear();
        self.y.clear();
        self.weights.clear();
    }

    pub(super) fn push<'a>(
        &mut self,
        profile: &Profile,
        values: &[f32],
        categories: impl Iterator<Item = Option<&'a str>>,
        label: f32,
        weight: Option<f32>,
    ) {
        self.values.extend_from_slice(values);
        self.slots.extend(
            profile
                .category_slots(profile.numeric_width(), categories)
                .map(|column| column.map_or(u16::MAX, |j| j as u16)),
        );
        self.y.push(label);
        if let Some(w) = weight {
            self.weights.push(w);
        }
    }

    pub(super) fn gather(
        &self,
        profile: &Profile,
        rows: impl Iterator<Item = u32>,
        batch: &mut Batch,
    ) -> Result<()> {
        let n = profile.columns.len();
        let c = profile.vocabularies.len();
        let width = profile.inputs();
        batch.clear();
        for row in rows {
            let i = row as usize;
            let start = batch.x.len();
            batch.append(profile, &self.values[i * n..(i + 1) * n], self.y[i])?;
            if !self.weights.is_empty() {
                batch.weights.push(self.weights[i]);
            }
            if c != 0 {
                batch.x.resize(start + width, 0.);
                for &slot in &self.slots[i * c..(i + 1) * c] {
                    if slot != u16::MAX {
                        batch.x[start + usize::from(slot)] = 1.;
                    }
                }
            }
        }
        Ok(())
    }
}

/// Reuse both input buffers and the permutation across epochs.
pub(crate) struct Shuffle {
    pub(super) block: Packed,
    pub(super) order: Vec<u32>,
    groups: Vec<Range<u32>>,
    pub(super) batch: Batch,
}

impl Shuffle {
    pub fn new(profile: &Profile, settings: &Training, total: u64) -> Self {
        let rows = (settings.batch_size * settings.shuffle_batches)
            .min(usize::try_from(total).unwrap_or(usize::MAX));
        let batch = settings.batch_size.min(rows);
        let grouped = profile.schema.group.is_some();
        let weights = |n| {
            Vec::with_capacity(if settings.weight_column.is_some() {
                n
            } else {
                0
            })
        };
        Self {
            block: Packed {
                values: Vec::with_capacity(rows * profile.columns.len()),
                slots: Vec::with_capacity(rows * profile.vocabularies.len()),
                y: Vec::with_capacity(rows),
                weights: weights(rows),
            },
            order: Vec::with_capacity(if grouped { 0 } else { rows }),
            groups: Vec::with_capacity(if grouped { settings.shuffle_batches } else { 0 }),
            batch: Batch {
                x: Vec::with_capacity(batch * profile.inputs()),
                y: Vec::with_capacity(batch),
                weights: weights(batch),
                ..Batch::default()
            },
        }
    }
}

pub(crate) struct Epoch<'a> {
    rows: Rows<'a>,
    profile: &'a Profile,
    settings: &'a Training,
    number: u32,
    cursor: Cursor,
    shuffle: &'a mut Shuffle,
    group_index: usize,
}

impl<'a> Epoch<'a> {
    pub fn new(
        path: &Path,
        profile: &'a Profile,
        settings: &'a Training,
        number: u32,
        cursor: Cursor,
        shuffle: &'a mut Shuffle,
    ) -> Result<Self> {
        // u16::MAX marks an unseen level. The 64 MiB shuffle limit also
        // keeps every block-relative row ID strictly below u32::MAX.
        ensure!(
            profile.inputs() <= usize::from(u16::MAX),
            "too many packed columns"
        );
        let mut rows = Rows::training(
            path,
            &profile.schema,
            settings.weight_column.as_deref(),
            false,
        )?;
        if cursor.offset != 0 {
            rows.seek(cursor.offset, cursor.block_start)?;
        }
        shuffle.block.clear();
        Ok(Self {
            rows,
            profile,
            settings,
            number,
            cursor,
            shuffle,
            group_index: 0,
        })
    }

    fn read_block(&mut self) -> Result<()> {
        let settings = self.settings;
        self.cursor.offset = self.rows.position();
        let Shuffle {
            block,
            groups,
            order,
            ..
        } = &mut *self.shuffle;
        groups.clear();
        order.clear();
        let grouped = self.profile.schema.group.is_some();
        while grouped || block.y.len() < settings.batch_size * settings.shuffle_batches {
            let Some(row) = self.rows.next()? else { break };
            if row.new_group {
                if groups.len() == settings.shuffle_batches {
                    self.rows.defer_group();
                    break;
                }
                let start = block.y.len() as u32;
                groups.push(start..start);
            }
            if let Some(group) = groups.last_mut() {
                group.end += 1;
                ensure!(
                    group.len() <= settings.batch_size,
                    "training group exceeds batch_size"
                );
            }
            block.push(
                self.profile,
                row.values,
                row.categories().map(Some),
                row.fit_label,
                row.weight,
            );
        }
        if block.y.is_empty() {
            return Ok(());
        }
        ensure!(
            self.cursor.consumed < block.y.len(),
            "invalid checkpoint block position"
        );
        if grouped {
            permute(groups, settings.seed, self.number, self.cursor.block_start);
            self.group_index = 0;
            let mut skipped = 0;
            while skipped < self.cursor.consumed {
                skipped += groups[self.group_index].len();
                self.group_index += 1;
            }
            ensure!(
                skipped == self.cursor.consumed,
                "checkpoint splits a query group"
            );
        } else {
            order.extend(0..block.y.len() as u32);
            permute(order, settings.seed, self.number, self.cursor.block_start);
        }
        Ok(())
    }

    pub fn next(&mut self) -> Result<Option<(&Batch, Cursor)>> {
        if self.shuffle.block.y.is_empty() {
            self.read_block()?;
            if self.shuffle.block.y.is_empty() {
                return Ok(None);
            }
        }
        let Shuffle {
            block,
            groups,
            order,
            batch,
        } = &mut *self.shuffle;
        let len = block.y.len();
        let group = groups.get(self.group_index);
        let size = group.map_or(self.settings.batch_size, Range::len);
        let (end, next) = self.cursor.advance(size, len, self.rows.position());
        if let Some(group) = group {
            block.gather(self.profile, group.clone(), batch)?;
            self.group_index += 1;
        } else {
            block.gather(
                self.profile,
                order[self.cursor.consumed..end].iter().copied(),
                batch,
            )?;
        }
        self.cursor = next;
        if end == len {
            debug_assert_eq!(self.cursor.block_start, self.rows.count);
            block.clear();
        }
        Ok(Some((batch, self.cursor)))
    }
}
