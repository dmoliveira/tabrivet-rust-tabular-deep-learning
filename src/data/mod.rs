//! Training-only statistics, streaming batches and deterministic block shuffling.
mod csv;
#[cfg(test)]
mod tests;

use crate::config::{Config, Model, Schema, Task, Training};
use anyhow::{Context, Result, ensure};
use csv::Rows;
use rand::{SeedableRng, seq::SliceRandom};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::Read;
use std::path::Path;

#[derive(Default, Clone, Copy)]
struct Moments {
    n: u64,
    mean: f64,
    m2: f64,
}

impl Moments {
    fn add(&mut self, value: f32) {
        if value.is_nan() {
            return;
        }
        self.n += 1;
        let delta = f64::from(value) - self.mean;
        self.mean += delta / self.n as f64;
        self.m2 += delta * (f64::from(value) - self.mean);
    }

    fn finish(self, name: &str) -> Result<Scale> {
        ensure!(self.n != 0, "training column {name} has no observed values");
        let std = (self.m2.max(0.) / self.n as f64).sqrt();
        Ok(Scale {
            mean: self.mean,
            std: if std == 0. { 1. } else { std },
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Scale {
    pub mean: f64,
    pub std: f64,
}

impl Scale {
    pub(crate) fn normalize(self, x: f32) -> f32 {
        ((f64::from(x) - self.mean) / self.std) as f32
    }

    pub(crate) fn restore(self, x: f32) -> f64 {
        f64::from(x) * self.std + self.mean
    }
}

/// Complete prediction schema. No local paths or training examples are stored.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Profile {
    pub schema: Schema,
    pub model: Model,
    pub columns: Vec<Scale>,
    pub target: Scale,
}

impl Profile {
    pub(crate) fn validate(&self) -> Result<()> {
        self.model.validate(&self.schema)?;
        ensure!(
            self.columns.len() == self.schema.features.len(),
            "mismatched normalization schema"
        );
        for s in self.columns.iter().chain([&self.target]) {
            ensure!(
                s.mean.is_finite() && s.std.is_finite() && s.std > 0.,
                "invalid normalization statistics"
            );
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Dataset {
    pub rows: u64,
    pub sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Inputs {
    pub train: Dataset,
    pub validation: Dataset,
}

#[derive(Debug, Clone, Serialize)]
pub struct Inspection {
    pub profile: Profile,
    pub inputs: Inputs,
}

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

/// Check every row, keeping memory independent of the number of records.
pub fn inspect(config: &Config) -> Result<Inspection> {
    inspect_with(config, |_, _| Ok(()))
}

pub(crate) fn inspect_with(
    config: &Config,
    mut progress: impl FnMut(&str, u64) -> Result<()>,
) -> Result<Inspection> {
    config.validate()?;
    progress("training", 0)?;
    let schema = &config.schema;
    let mut stats = vec![Moments::default(); schema.features.len()];
    let mut target = Moments::default();
    let mut seen = vec![false; schema.classes.unwrap_or(2)];
    let mut rows = Rows::scan(&config.data.train, schema).context("training header")?;
    while let Some((values, label)) = rows.next().context("training CSV")? {
        for (moment, &x) in stats.iter_mut().zip(values) {
            moment.add(x);
        }
        if schema.task != Task::Regression {
            seen[label as usize] = true;
        }
        target.add(label);
        if rows.count.is_multiple_of(65536) {
            progress("training", rows.count)?;
        }
    }
    ensure!(rows.count > 0, "empty training data");
    ensure!(
        schema.task == Task::Regression || seen.iter().all(|x| *x),
        "every declared class must occur in training"
    );
    let train = rows.dataset()?;
    let columns = stats
        .into_iter()
        .zip(&schema.features)
        .map(|(s, n)| s.finish(n))
        .collect::<Result<Vec<_>>>()?;
    let target = if schema.task == Task::Regression {
        target.finish(&schema.target)?
    } else {
        Scale { mean: 0., std: 1. }
    };
    let profile = Profile {
        schema: schema.clone(),
        model: config.model,
        columns,
        target,
    };
    profile.validate()?;
    progress("validation", 0)?;
    let mut validation_rows =
        Rows::scan(&config.data.validation, schema).context("validation header")?;
    while validation_rows.next().context("validation CSV")?.is_some() {
        if validation_rows.count.is_multiple_of(65536) {
            progress("validation", validation_rows.count)?;
        }
    }
    ensure!(validation_rows.count > 0, "empty validation data");
    let validation = validation_rows.dataset()?;
    ensure!(
        train.sha256 != validation.sha256,
        "training and validation have identical contents"
    );
    Ok(Inspection {
        profile,
        inputs: Inputs { train, validation },
    })
}

/// A committed cursor addresses a block and a prefix of its shuffled order.
/// Reading ahead never changes the saved cursor.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Cursor {
    pub offset: u64,
    pub block_start: u64,
    pub consumed: usize,
}

impl Cursor {
    // Keep the executable specification in proofs/Batch.lean in sync.
    // Config limits bound both the width and length well below usize::MAX.
    fn advance(self, width: usize, length: usize, next_offset: u64) -> (usize, Self) {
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

    pub fn rows(self) -> u64 {
        self.block_start + self.consumed as u64
    }
}

#[derive(Default)]
pub(crate) struct Batch {
    pub x: Vec<f32>,
    pub y: Vec<f32>,
}

impl Batch {
    fn clear(&mut self) {
        self.x.clear();
        self.y.clear();
    }

    pub(crate) fn append(&mut self, profile: &Profile, values: &[f32], target: f32) -> Result<()> {
        for (s, &v) in profile.columns.iter().zip(values) {
            let value = if v.is_nan() { 0. } else { s.normalize(v) };
            ensure!(value.is_finite(), "feature overflow after normalization");
            self.x.push(value);
        }
        self.x.extend(values.iter().map(|x| f32::from(x.is_nan())));
        self.y.push(target);
        Ok(())
    }
}

pub(crate) fn batches(
    path: &Path,
    profile: &Profile,
    labeled: bool,
    size: usize,
    mut consume: impl FnMut(&Batch) -> Result<()>,
) -> Result<u64> {
    ensure!((1..=65536).contains(&size), "invalid inference batch size");
    let mut rows = Rows::open(path, &profile.schema, labeled)?;
    let mut batch = Batch::default();
    while let Some((values, y)) = rows.next()? {
        batch.append(profile, values, y)?;
        if batch.y.len() == size {
            consume(&batch)?;
            batch.clear();
        }
    }
    if !batch.y.is_empty() {
        consume(&batch)?;
    }
    ensure!(rows.count > 0, "CSV contains no data rows");
    Ok(rows.count)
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
