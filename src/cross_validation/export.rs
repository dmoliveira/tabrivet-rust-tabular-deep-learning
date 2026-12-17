//! Publish one verified CSV. Time windows arrive in source order. For
//! interleaved groups, spool f32 logits in fold order and use the original
//! IDs to take the next row from the right subsequence without a sort.
use crate::{
    Schema,
    data::{CsvFolds, Scale},
    predict::FoldWriter,
    storage::{self, DigestStream},
};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::{
    fs::File,
    io::{BufWriter, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};

#[cfg(test)]
mod tests;

/// Identity of the optional source-ordered `out-of-fold.csv`. Use
/// `source_row` to locate the original one-based record in `data.train`.
/// Grouped runs cover the entire file; backtests cover the test suffix.
#[derive(Debug, Serialize)]
pub struct FoldPredictions {
    /// Output location under the run directory.
    pub path: PathBuf,
    /// Scored records, excluding the header.
    pub rows: u64,
    /// Actual CSV bytes, including the header.
    pub bytes: u64,
    /// SHA-256 of those same bytes.
    pub sha256: String,
}

pub(super) type Output<'a> = FoldWriter<&'a mut dyn Write>;

pub(super) fn publish<T>(
    run: &Path,
    schema: &Schema,
    rows: u64,
    check: impl Fn() -> Result<()>,
    write: impl FnOnce(&mut Output<'_>) -> Result<T>,
) -> Result<(T, FoldPredictions)> {
    let path = run.join("out-of-fold.csv");
    let (value, bytes, sha256) = storage::atomic(&path, false, |output| {
        let mut digest = DigestStream::new(output);
        let mut csv = FoldWriter::new(&mut digest as &mut dyn Write, schema)?;
        let value = write(&mut csv)?;
        csv.finish()?;
        check()?;
        let (output, hash) = digest.finish();
        Ok((value, output.metadata()?.len(), hash))
    })?;
    Ok((
        value,
        FoldPredictions {
            path,
            rows,
            bytes,
            sha256,
        },
    ))
}

pub(super) struct Spool {
    out: BufWriter<File>,
    parts: Vec<Part>,
    stride: u64,
}

impl Spool {
    pub fn new(run: &Path, schema: &Schema) -> Result<Self> {
        Ok(Self {
            out: BufWriter::new(tempfile::tempfile_in(run)?),
            parts: Vec::new(),
            stride: schema.outputs() as u64 * 4,
        })
    }

    pub fn append(&mut self, logits: &[f32]) -> Result<()> {
        for value in logits {
            self.out.write_all(&value.to_le_bytes())?;
        }
        Ok(())
    }

    pub fn seal(&mut self, rows: u64, target: Scale) -> Result<()> {
        let next = self.parts.last().map_or(0, |part| part.end);
        let end = rows
            .checked_mul(self.stride)
            .and_then(|bytes| next.checked_add(bytes))
            .context("out-of-fold prediction size overflow")?;
        ensure!(
            self.out.stream_position()? == end,
            "incorrect held-out prediction count"
        );
        self.parts.push(Part {
            target,
            next,
            end,
            page: Vec::new(),
            used: 0,
        });
        Ok(())
    }

    pub fn publish(
        self,
        run: &Path,
        plan: &CsvFolds,
        schema: &Schema,
        check: impl Fn() -> Result<()>,
    ) -> Result<FoldPredictions> {
        let mut file = self.out.into_inner()?;
        let mut parts = self.parts;
        let summary = plan.summary();
        ensure!(
            parts.len() == summary.folds.len(),
            "missing prediction fold"
        );
        let ((), predictions) = publish(run, schema, summary.input.rows, &check, |csv| {
            let mut logits = vec![0.; schema.outputs()];
            plan.source_order(&check, |row, fold| {
                let part = &mut parts[fold];
                part.read(&mut file, &mut logits)?;
                csv.push(row, fold, part.target, &logits)
            })?;
            ensure!(parts.iter().all(Part::done), "unconsumed fold predictions");
            Ok(())
        })?;
        Ok(predictions)
    }
}

// Keep a page per fold, not a file handle or a fitted profile. Interleaved
// IDs thus cause at most one seek per page, not one seek per record.
struct Part {
    target: Scale,
    next: u64,
    end: u64,
    page: Vec<u8>,
    used: usize,
}

impl Part {
    fn done(&self) -> bool {
        self.next == self.end && self.used == self.page.len()
    }

    fn read(&mut self, file: &mut File, logits: &mut [f32]) -> Result<()> {
        let stride = std::mem::size_of_val(logits);
        if self.used == self.page.len() {
            ensure!(
                self.next < self.end,
                "too many source records for prediction fold"
            );
            // Read only whole records, including for widths that do not
            // divide 8 KiB. A validated schema has 1..=256 outputs.
            let capacity = (8192 / stride * stride) as u64;
            let bytes = capacity.min(self.end - self.next);
            self.page.resize(bytes as usize, 0);
            file.seek(SeekFrom::Start(self.next))?;
            file.read_exact(&mut self.page)?;
            self.next += bytes;
            self.used = 0;
        }
        let record = &self.page[self.used..self.used + stride];
        for (value, &bytes) in logits.iter_mut().zip(record.as_chunks::<4>().0) {
            *value = f32::from_le_bytes(bytes);
        }
        self.used += stride;
        Ok(())
    }
}
