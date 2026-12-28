//! Normalize the source once for a complete backtest. Only the byte
//! positions of window boundaries survive the scan. Overlapping histories
//! then reuse the same bytes, even when CSV records span several lines.
use super::{CsvTimeFolds, TimeWindow, clock::Source, write_row};
use crate::{
    data::{Dataset, parse_weight},
    storage::DigestStream,
};
use anyhow::{Context, Result, ensure};
use csv::Writer;
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{Read, Seek, SeekFrom, Write},
    ops::Range,
    path::Path,
};

pub(crate) struct Snapshot<'a> {
    file: File,
    header: u64,
    offsets: BTreeMap<u64, u64>,
    windows: &'a [TimeWindow],
}

fn position(out: &mut Writer<File>) -> Result<u64> {
    out.flush()?;
    Ok(out.get_ref().stream_position()?)
}

impl CsvTimeFolds {
    pub(crate) fn snapshot(
        &self,
        parent: &Path,
        weight: Option<&str>,
        check: impl Fn() -> Result<()>,
    ) -> Result<Snapshot<'_>> {
        let plan = self.summary();
        let source = Source::open(&self.path, &plan.axis)?;
        let fields = source.header()?;
        let weight = if let Some(name) = weight {
            self.recipe()?.schema.validate_weight_column(name)?;
            ensure!(
                name != plan.axis.time && Some(name) != plan.axis.origin.as_deref(),
                "weight_column must be separate from time and origin"
            );
            let column = (0..fields.len())
                .find(|&i| fields.field(i) == name)
                .with_context(|| format!("missing CSV weight column {name}"))?;
            Some((name, column))
        } else {
            None
        };
        let mut out = Writer::from_writer(tempfile::tempfile_in(parent)?);
        write_row(&mut out, fields)?;
        let header = position(&mut out)?;
        let mut offsets = BTreeMap::new();
        for w in &plan.windows {
            let selection = w.selection.as_ref().context("missing selection window")?;
            for range in [&w.train, selection, &w.test] {
                offsets.insert(range.start, 0);
                offsets.insert(range.end, 0);
            }
        }
        let first = &plan.windows[0];
        let mut boundaries = offsets.iter_mut().peekable();
        let mut positive = false;
        let mut fold = 0;
        let input = source.scan(|i, fields, _, _| {
            if i.is_multiple_of(65536) {
                check()?;
            }
            if i < first.train.start {
                return Ok(());
            }
            if let Some((_, offset)) = boundaries.next_if(|&(&row, _)| row == i) {
                *offset = position(&mut out)?;
            }
            // Evaluation weights need only be present on the test suffix.
            // Reject a zero-mass week before fitting any model.
            if let Some((name, column)) = weight
                && i >= first.test.start
                && i < plan.input.rows
            {
                positive |= parse_weight(fields.field(column), i + 1, name)? > 0.;
                if i + 1 == plan.windows[fold].test.end {
                    ensure!(
                        positive,
                        "outer fold {fold} needs at least one positive weight"
                    );
                    fold += 1;
                    positive = false;
                }
            }
            write_row(&mut out, fields)
        })?;
        ensure!(
            super::clock::same_input(&plan.input, &input),
            "CSV changed since planning time folds"
        );
        offsets.insert(input.rows, position(&mut out)?);
        check()?;
        Ok(Snapshot {
            file: out.into_inner().map_err(csv::IntoInnerError::into_error)?,
            header,
            offsets,
            windows: &plan.windows,
        })
    }
}

impl Snapshot<'_> {
    pub(crate) fn bytes(&self) -> Result<u64> {
        Ok(self.file.metadata()?.len())
    }

    pub(crate) fn write(
        &mut self,
        fold: usize,
        dir: &Path,
        check: impl Fn() -> Result<()>,
    ) -> Result<[Dataset; 3]> {
        let window = self.windows.get(fold).context("missing backtest window")?;
        fs::create_dir(dir)?;
        let mut buf = vec![0; 128 * 1024];
        let mut copy = |name, rows: &Range<u64>| -> Result<Dataset> {
            let mut out = DigestStream::new(File::create_new(dir.join(name))?);
            let data = self.offsets[&rows.start]..self.offsets[&rows.end];
            for range in [0..self.header, data] {
                self.file.seek(SeekFrom::Start(range.start))?;
                let mut remaining = range.end - range.start;
                while remaining > 0 {
                    check()?;
                    let n = remaining.min(buf.len() as u64) as usize;
                    self.file.read_exact(&mut buf[..n])?;
                    out.write_all(&buf[..n])?;
                    remaining -= n as u64;
                }
            }
            let (file, sha256) = out.finish();
            file.sync_all()?;
            Ok(Dataset {
                rows: rows.end - rows.start,
                groups: None,
                sha256,
            })
        };
        Ok([
            copy("train.csv", &window.train)?,
            copy(
                "validation.csv",
                window.selection.as_ref().context("missing selection")?,
            )?,
            copy("test.csv", &window.test)?,
        ])
    }
}
