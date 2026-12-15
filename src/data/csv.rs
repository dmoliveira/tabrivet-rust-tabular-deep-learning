//! Bounded CSV decoder. The decoded record and the field index are reused.
mod quotes;

use super::{Dataset, Keys, Schema, categories::missing};
use crate::config::Task;
use anyhow::{Context, Result, bail, ensure};
use csv_core::{ReadRecordResult, Reader};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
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

pub(crate) struct Decoder {
    strict: bool,
    reader: Reader,
    file: BufReader<Source>,
    data: Vec<u8>,
    ends: Vec<usize>,
    offset: u64,
}

impl Decoder {
    pub(crate) fn read(&mut self) -> Result<Option<usize>> {
        let mut quotes = quotes::Quotes::Start;
        let (mut bytes, mut fields) = (0, 0);
        loop {
            let input = self.file.fill_buf()?;
            let (result, used, written, nfields) =
                self.reader
                    .read_record(input, &mut self.data[bytes..], &mut self.ends[fields..]);
            if self.strict {
                quotes.check(&input[..used], self.offset)?;
                if matches!(result, ReadRecordResult::Record | ReadRecordResult::End) {
                    quotes.finish()?;
                }
            }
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
        self.raw_field(index).trim()
    }

    pub(crate) fn raw_field(&self, index: usize) -> &str {
        let start = if index == 0 { 0 } else { self.ends[index - 1] };
        // All bytes were validated and delimiters are ASCII.
        std::str::from_utf8(&self.data[start..self.ends[index]]).expect("validated CSV field")
    }

    pub(crate) fn into_sha256(self) -> Result<String> {
        let hash = self
            .file
            .into_inner()
            .digest
            .context("missing scan digest")?;
        Ok(hex::encode(hash.finalize()))
    }
}

pub(super) struct Rows<'a> {
    decoder: Decoder,
    schema: &'a Schema,
    width: usize,
    columns: Vec<usize>,
    categorical: Vec<usize>,
    group: Option<usize>,
    item: Option<usize>,
    last_group: String,
    groups: u64,
    has_positive: bool,
    previous_offset: u64,
    deferred: bool,
    target: Option<usize>,
    weight: Option<(usize, &'a str)>,
    values: Vec<f32>,
    pub(super) count: u64,
}

pub(super) struct Record<'a> {
    pub values: &'a [f32],
    pub label: f32,
    pub weight: Option<f32>,
    pub group: &'a str,
    pub item: &'a str,
    pub new_group: bool,
    pub(super) decoder: &'a Decoder,
    categorical: &'a [usize],
}

impl Record<'_> {
    pub fn categories(&self) -> impl Iterator<Item = &str> {
        self.categorical.iter().map(|&i| self.decoder.field(i))
    }
}

impl Decoder {
    pub(crate) fn open_strict(path: &Path, hash: bool) -> Result<(Self, HashMap<String, usize>)> {
        Self::create(path, hash, true)
    }

    fn open(path: &Path, hash: bool) -> Result<(Self, HashMap<String, usize>)> {
        Self::create(path, hash, false)
    }

    fn create(path: &Path, hash: bool, strict: bool) -> Result<(Self, HashMap<String, usize>)> {
        let file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
        ensure!(file.metadata()?.is_file(), "expected a regular CSV file");
        let mut decoder = Decoder {
            strict,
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
                indices.insert(name.to_owned(), i).is_none(),
                "duplicate CSV column at position {}",
                i + 1
            );
        }
        Ok((decoder, indices))
    }
}

/// Suggest numeric and categorical inputs from the training CSV alone.
/// The target, group and explicitly excluded columns are never inputs.
/// Pre-filled categorical names force typed codes (such as ZIP codes) to
/// remain categorical. Review the resulting features for indirect leakage.
pub fn infer_features(path: &Path, schema: &mut Schema, exclude: &[String]) -> Result<()> {
    ensure!(
        schema.features.is_empty(),
        "inference requires an empty numeric feature list"
    );
    let (mut decoder, indices) = Decoder::open(path, false)?;
    let width = indices.len();
    let mut reserved = HashSet::new();
    for name in std::iter::once(&schema.target)
        .chain(&schema.group)
        .chain(exclude)
        .chain(&schema.categorical)
    {
        ensure!(indices.contains_key(name), "missing CSV column {name}");
        ensure!(
            reserved.insert(name),
            "duplicate input or excluded column: {name}"
        );
    }
    let mut candidates: Vec<_> = indices
        .iter()
        .filter(|(name, _)| !reserved.contains(*name))
        .map(|(name, &index)| (index, name, false, false))
        .collect();
    candidates.sort_unstable_by_key(|c| c.0);
    let mut row = 0u64;
    while let Some(fields) = decoder.read()? {
        row += 1;
        ensure!(
            width == fields,
            "data row {row}: expected {width} columns, got {fields}"
        );
        for (index, name, observed, text) in &mut candidates {
            let value = decoder.field(*index);
            if !*text && !missing(value) {
                *observed = true;
                match value.parse::<f32>() {
                    Ok(x) => ensure!(
                        x.is_finite(),
                        "data row {row}: expected a finite number in {name}"
                    ),
                    Err(_) => *text = true,
                }
            }
        }
    }
    ensure!(row > 0, "empty training data");
    let mut proposed = schema.clone();
    for (_, name, observed, text) in candidates {
        ensure!(
            observed,
            "training column {name} has no observed values; exclude it or specify its type"
        );
        if text {
            proposed.categorical.push(name.clone());
        } else {
            proposed.features.push(name.clone());
        }
    }
    proposed.validate()?;
    *schema = proposed;
    Ok(())
}

impl<'a> Rows<'a> {
    pub(super) fn training(
        path: &Path,
        schema: &'a Schema,
        weight: Option<&'a str>,
        hash: bool,
    ) -> Result<Self> {
        Self::from_csv(Decoder::open(path, hash)?, schema, true, None, weight)
    }

    pub(super) fn scan(path: &Path, schema: &'a Schema) -> Result<Self> {
        Self::create(path, schema, true, true, None)
    }

    pub(super) fn dataset(self) -> Result<Dataset> {
        ensure!(
            self.group.is_none() || self.has_positive,
            "ranking evaluation needs at least one positive relevance"
        );
        self.fingerprint()
    }

    // Descriptive scans must also be able to diagnose a table with no gains.
    pub(super) fn fingerprint(self) -> Result<Dataset> {
        Ok(Dataset {
            rows: self.count,
            groups: self.group.map(|_| self.groups),
            sha256: self.decoder.into_sha256()?,
        })
    }

    pub(super) fn create(
        path: &Path,
        schema: &'a Schema,
        labeled: bool,
        hash: bool,
        keys: Option<Keys<'_>>,
    ) -> Result<Self> {
        Self::from_csv(Decoder::open(path, hash)?, schema, labeled, keys, None)
    }

    pub(super) fn from_csv(
        (decoder, indices): (Decoder, HashMap<String, usize>),
        schema: &'a Schema,
        labeled: bool,
        keys: Option<Keys<'_>>,
        weight: Option<&'a str>,
    ) -> Result<Self> {
        let width = indices.len();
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
        let categorical = schema
            .categorical
            .iter()
            .map(|s| lookup(s))
            .collect::<Result<_>>()?;
        let (group, item) = if let Some(Keys { group, item }) = keys {
            ensure!(
                group != Some(item),
                "group and item must be different columns"
            );
            (group.map(lookup).transpose()?, Some(lookup(item)?))
        } else if labeled {
            (schema.group.as_deref().map(lookup).transpose()?, None)
        } else {
            (None, None)
        };
        let target = if labeled {
            Some(lookup(&schema.target)?)
        } else {
            None
        };
        let weight = weight
            .map(|name| lookup(name).map(|i| (i, name)))
            .transpose()?;
        Ok(Self {
            decoder,
            schema,
            width,
            target,
            weight,
            columns,
            categorical,
            group,
            item,
            last_group: String::new(),
            groups: 0,
            has_positive: false,
            previous_offset: 0,
            deferred: false,
            values: vec![0.; schema.features.len()],
            count: 0,
        })
    }

    #[cfg(any(feature = "train", test))]
    pub(super) fn position(&self) -> u64 {
        if self.deferred {
            self.previous_offset
        } else {
            self.decoder.offset
        }
    }

    // Keep one decoded record for the next shuffle block, without committing
    // its byte offset. The next call must still see a group boundary.
    #[cfg(any(feature = "train", test))]
    pub(super) fn defer_group(&mut self) {
        self.deferred = true;
        self.count -= 1;
    }

    #[cfg(any(feature = "train", test))]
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

    pub(super) fn current_group(&self) -> &str {
        &self.last_group
    }

    pub(super) fn next(&mut self) -> Result<Option<Record<'_>>> {
        let deferred = std::mem::take(&mut self.deferred);
        if !deferred {
            self.previous_offset = self.decoder.offset;
            let Some(width) = self.decoder.read()? else {
                return Ok(None);
            };
            ensure!(
                width == self.width,
                "data row {}: expected {} columns, got {width}",
                self.count + 1,
                self.width
            );
        }
        self.count += 1;
        let row = self.count;
        let mut new_group = deferred;
        if let Some(i) = self.group {
            let group = key(self.decoder.field(i), row)?;
            ensure!(
                group >= self.last_group.as_str(),
                "data row {row}: group IDs must be sorted in ascending UTF-8 order"
            );
            if group != self.last_group {
                self.last_group.clear();
                self.last_group.push_str(group);
                self.groups += 1;
                new_group = true;
            }
        }
        let item = if let Some(i) = self.item {
            key(self.decoder.field(i), row)?
        } else {
            ""
        };
        for (i, col) in self.columns.iter().enumerate() {
            let text = self.decoder.field(*col);
            self.values[i] = if missing(text) {
                f32::NAN
            } else {
                finite(text, row, &self.schema.features[i])?
            };
        }
        let label = if let Some(col) = self.target {
            let text = self.decoder.field(col);
            match self.schema.task {
                Task::Regression | Task::Quantile => finite(text, row, &self.schema.target)?,
                Task::Poisson => {
                    // Check before rounding to float32. Every integer up to
                    // and including 2^24 is exactly representable.
                    let value = text.parse::<f64>().unwrap_or(f64::NAN);
                    ensure!(
                        (0.0..=16_777_216.).contains(&value) && value.fract() == 0.,
                        "data row {row}: expected integer count 0..16777216 in {}",
                        self.schema.target
                    );
                    value as f32
                }
                Task::Ranking => {
                    let value = text.parse::<f64>().unwrap_or(f64::NAN);
                    ensure!(
                        (0.0..=31.).contains(&value) && value.fract() == 0.,
                        "data row {row}: expected integer relevance 0..31"
                    );
                    self.has_positive |= value > 0.;
                    value as f32
                }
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
        let weight = self
            .weight
            .map(|(i, name)| super::weights::parse(self.decoder.field(i), row, name))
            .transpose()?;
        Ok(Some(Record {
            values: &self.values,
            label,
            weight,
            group: &self.last_group,
            item,
            new_group,
            decoder: &self.decoder,
            categorical: &self.categorical,
        }))
    }
}

pub(super) fn key(value: &str, row: u64) -> Result<&str> {
    ensure!(
        !value.is_empty() && value.len() <= 256 && !value.contains(char::is_control),
        "data row {row}: group and item IDs must be nonempty and at most 256 bytes"
    );
    Ok(value)
}

fn finite(text: &str, row: u64, name: &str) -> Result<f32> {
    let value = text.parse::<f32>().unwrap_or(f32::NAN);
    ensure!(
        value.is_finite(),
        "data row {row}: expected a finite number in {name}"
    );
    Ok(value)
}
