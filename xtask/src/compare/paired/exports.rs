//! Concatenate exact prediction CSVs in first-occurrence order. Repeated
//! outputs (e.g. deterministic trees) need only a second digest reference.
use super::{digest, valid_hash};
use crate::install::sha256;
use anyhow::{Result, ensure};
use flate2::{Compression, bufread::GzDecoder, write::GzEncoder};
use std::{
    collections::BTreeSet,
    fs,
    io::{BufRead, BufReader, BufWriter, Read, Write},
    path::{Path, PathBuf},
};

pub(super) fn predictions(bytes: &[u8], rows: usize, classes: usize) -> Result<Vec<f64>> {
    let mut csv = csv::Reader::from_reader(bytes);
    let expected = std::iter::once("prediction".to_owned())
        .chain((0..classes).map(|i| format!("probability_{i}")));
    ensure!(
        csv.headers()?.iter().eq(expected),
        "wrong prediction columns"
    );
    let n = rows * (classes + 1);
    let mut values = Vec::with_capacity(n);
    let mut record = csv::StringRecord::new();
    while csv.read_record(&mut record)? {
        ensure!(values.len() < n, "too many prediction rows");
        for field in &record {
            values.push(field.parse()?);
        }
    }
    ensure!(values.len() == n, "truncated prediction CSV");
    Ok(values)
}

pub(super) fn write<'a>(
    file: &Path,
    outputs: impl Iterator<Item = (PathBuf, &'a str)>,
) -> Result<String> {
    let mut out = GzEncoder::new(
        BufWriter::new(fs::File::create_new(file)?),
        Compression::fast(),
    );
    let mut seen = BTreeSet::new();
    for (path, id) in outputs {
        if seen.insert(id) {
            let bytes = fs::read(path)?;
            ensure!(sha256(&bytes[..])? == id);
            out.write_all(&bytes)?;
        }
    }
    out.finish()?.flush()?;
    digest(file)
}

pub(super) struct Reader(GzDecoder<BufReader<fs::File>>);

impl Reader {
    pub(super) fn open(path: &Path, hash: &str) -> Result<Self> {
        ensure!(digest(path)? == hash, "changed prediction archive");
        Ok(Self(GzDecoder::new(BufReader::new(fs::File::open(path)?))))
    }

    pub(super) fn next(
        &mut self,
        id: &str,
        len: usize,
        rows: usize,
        classes: usize,
    ) -> Result<Vec<f64>> {
        predictions(&self.bytes(id, len, rows, classes)?, rows, classes)
    }

    /// Retain original decimal spellings for byte-level export checks.
    pub(super) fn bytes(
        &mut self,
        id: &str,
        len: usize,
        rows: usize,
        classes: usize,
    ) -> Result<Vec<u8>> {
        // Header, then the prediction and up to 256 shortest f64 decimals per row.
        ensure!(valid_hash(id) && classes <= 256 && len <= (rows + 1) * (classes + 1) * 32);
        let mut bytes = vec![0; len];
        self.0.read_exact(&mut bytes)?;
        ensure!(sha256(&bytes[..])? == id, "prediction trace mismatch");
        Ok(bytes)
    }

    pub(super) fn finish(mut self) -> Result<()> {
        ensure!(
            self.0.read(&mut [0])? == 0 && self.0.into_inner().fill_buf()?.is_empty(),
            "extra prediction data"
        );
        Ok(())
    }
}
