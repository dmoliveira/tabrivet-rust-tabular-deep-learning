//! Bounded CSV decoder. The decoded record and the field index are reused.
use super::{Dataset, Schema};
use crate::config::Task;
use anyhow::{Context, Result, bail, ensure};
use csv_core::{ReadRecordResult, Reader};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom};
use std::path::Path;

const RECORD_LIMIT: usize = 1024 * 1024;
const COLUMN_LIMIT: usize = 4096;

// Hash complete input buffers once during the statistics pass. Epoch reads
// and scoring skip the hash. A resumed run independently verifies the input.
struct Source {
    file: File,
    digest: Option<Sha256>,
}

impl Read for Source {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        let n = self.file.read(bytes)?;
        if let Some(hash) = &mut self.digest {
            hash.update(&bytes[..n]);
        }
        Ok(n)
    }
}

impl Seek for Source {
    fn seek(&mut self, position: SeekFrom) -> io::Result<u64> {
        if self.digest.is_some() {
            return Err(io::Error::other("cannot seek during inspection"));
        }
        self.file.seek(position)
    }
}

struct Decoder {
    reader: Reader,
    file: BufReader<Source>,
    data: Vec<u8>,
    ends: Vec<usize>,
    offset: u64,
}

impl Decoder {
    fn read(&mut self) -> Result<Option<usize>> {
        let (mut bytes, mut fields) = (0, 0);
        loop {
            let input = self.file.fill_buf()?;
            let (result, used, written, nfields) =
                self.reader
                    .read_record(input, &mut self.data[bytes..], &mut self.ends[fields..]);
            self.file.consume(used);
            self.offset += used as u64;
            bytes += written;
            fields += nfields;
            match result {
                ReadRecordResult::Record => {
                    let text =
                        std::str::from_utf8(&self.data[..bytes]).context("CSV must be UTF-8")?;
                    ensure!(
                        text.is_ascii()
                            || self.ends[..fields]
                                .iter()
                                .all(|&end| text.is_char_boundary(end)),
                        "invalid UTF-8 across CSV fields"
                    );
                    return Ok(Some(fields));
                }
                ReadRecordResult::End => return Ok(None),
                ReadRecordResult::InputEmpty => continue,
                ReadRecordResult::OutputFull => bail!("decoded CSV record exceeds 1 MiB"),
                ReadRecordResult::OutputEndsFull => bail!("CSV exceeds {COLUMN_LIMIT} fields"),
            }
        }
    }

    fn field(&self, index: usize) -> &str {
        let start = if index == 0 { 0 } else { self.ends[index - 1] };
        // All bytes were validated and delimiters are ASCII.
        std::str::from_utf8(&self.data[start..self.ends[index]])
            .expect("validated CSV field")
            .trim()
    }
}

pub(super) struct Rows<'a> {
    decoder: Decoder,
    schema: &'a Schema,
    width: usize,
    columns: Vec<usize>,
    target: Option<usize>,
    values: Vec<f32>,
    pub(super) count: u64,
}

impl<'a> Rows<'a> {
    pub(super) fn open(path: &Path, schema: &'a Schema, labeled: bool) -> Result<Self> {
        Self::create(path, schema, labeled, false)
    }

    pub(super) fn scan(path: &Path, schema: &'a Schema) -> Result<Self> {
        Self::create(path, schema, true, true)
    }

    pub(super) fn dataset(self) -> Result<Dataset> {
        let source = self.decoder.file.into_inner();
        let hash = source.digest.context("missing scan digest")?;
        Ok(Dataset {
            rows: self.count,
            sha256: hex::encode(hash.finalize()),
        })
    }

    fn create(path: &Path, schema: &'a Schema, labeled: bool, hash: bool) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
        ensure!(file.metadata()?.is_file(), "expected a regular CSV file");
        let mut decoder = Decoder {
            reader: Reader::new(),
            file: BufReader::with_capacity(
                128 * 1024,
                Source {
                    file,
                    digest: hash.then(Sha256::new),
                },
            ),
            data: vec![0; RECORD_LIMIT],
            ends: vec![0; COLUMN_LIMIT],
            offset: 0,
        };
        let width = decoder.read()?.context("CSV has no header")?;
        let mut indices = HashMap::new();
        for i in 0..width {
            let name = decoder.field(i);
            ensure!(
                !name.is_empty() && !name.contains(char::is_control),
                "invalid CSV header at column {}",
                i + 1
            );
            ensure!(
                indices.insert(name, i).is_none(),
                "duplicate CSV column at position {}",
                i + 1
            );
        }
        let lookup = |s: &str| {
            indices
                .get(s)
                .copied()
                .with_context(|| format!("missing CSV column {s}"))
        };
        let columns = schema
            .features
            .iter()
            .map(|s| lookup(s))
            .collect::<Result<Vec<_>>>()?;
        let target = if labeled {
            Some(lookup(&schema.target)?)
        } else {
            None
        };
        Ok(Self {
            decoder,
            schema,
            width,
            target,
            columns,
            values: vec![0.; schema.features.len()],
            count: 0,
        })
    }

    #[cfg(any(feature = "torch", test))]
    pub(super) fn position(&self) -> u64 {
        self.decoder.offset
    }

    #[cfg(any(feature = "torch", test))]
    pub(super) fn seek(&mut self, offset: u64, count: u64) -> Result<()> {
        ensure!(
            offset >= self.position()
                && offset <= self.decoder.file.get_ref().file.metadata()?.len(),
            "checkpoint CSV offset is out of range"
        );
        self.decoder.file.seek(SeekFrom::Start(offset))?;
        self.decoder.reader.reset();
        self.decoder.offset = offset;
        self.count = count;
        Ok(())
    }

    pub(super) fn next(&mut self) -> Result<Option<(&[f32], f32)>> {
        let Some(width) = self.decoder.read()? else {
            return Ok(None);
        };
        self.count += 1;
        let row = self.count;
        ensure!(
            width == self.width,
            "data row {row}: expected {} columns, got {width}",
            self.width
        );
        for (i, col) in self.columns.iter().enumerate() {
            let text = self.decoder.field(*col);
            self.values[i] = if text.is_empty()
                || text.eq_ignore_ascii_case("NA")
                || text.eq_ignore_ascii_case("null")
            {
                f32::NAN
            } else {
                finite(text, row, &self.schema.features[i])?
            };
        }
        let label = if let Some(col) = self.target {
            let text = self.decoder.field(col);
            match self.schema.task {
                Task::Regression => finite(text, row, &self.schema.target)?,
                Task::Binary | Task::Multiclass => {
                    let classes = self.schema.classes.unwrap_or(2);
                    let value = text.parse::<f64>().unwrap_or(f64::NAN);
                    ensure!(
                        value >= 0. && value < classes as f64 && value.fract() == 0.,
                        "data row {row}: expected an integer class 0..{} in {}",
                        classes - 1,
                        self.schema.target
                    );
                    value as f32
                }
            }
        } else {
            0.
        };
        Ok(Some((&self.values, label)))
    }
}

fn finite(text: &str, row: u64, name: &str) -> Result<f32> {
    let value = text.parse::<f32>().unwrap_or(f32::NAN);
    ensure!(
        value.is_finite(),
        "data row {row}: expected a finite number in {name}"
    );
    Ok(value)
}
