//! Bounded, ordered JSONL traces. A record digest covers the JSON without LF.
use super::digest;
use crate::install::sha256;
use anyhow::{Result, ensure};
use flate2::{Compression, bufread::GzDecoder, write::GzEncoder};
use serde::{Serialize, de::DeserializeOwned};
use std::{
    fs,
    io::{BufRead, BufReader, BufWriter, Read, Write},
    path::Path,
};

pub(super) struct Writer(GzEncoder<BufWriter<fs::File>>);

impl Writer {
    pub(super) fn new(file: &Path) -> Result<Self> {
        Ok(Self(GzEncoder::new(
            BufWriter::new(fs::File::create_new(file)?),
            Compression::fast(),
        )))
    }

    pub(super) fn line(&mut self, value: &impl Serialize) -> Result<String> {
        let bytes = serde_json::to_vec(value)?;
        self.0.write_all(&bytes)?;
        self.0.write_all(b"\n")?;
        sha256(&bytes[..])
    }

    pub(super) fn finish(self, path: &Path) -> Result<String> {
        self.0.finish()?.flush()?;
        digest(path)
    }
}

pub(super) struct Reader<const LIMIT: u64 = { 12 << 20 }>(
    BufReader<GzDecoder<BufReader<fs::File>>>,
);

impl<const LIMIT: u64> Reader<LIMIT> {
    pub(super) fn open(path: &Path, hash: &str) -> Result<Self> {
        ensure!(digest(path)? == hash, "changed {}", path.display());
        Ok(Self(BufReader::new(GzDecoder::new(BufReader::new(
            fs::File::open(path)?,
        )))))
    }

    pub(super) fn record(&mut self, hash: Option<&str>) -> Result<Vec<u8>> {
        let mut bytes = Vec::new();
        (&mut self.0).take(LIMIT).read_until(b'\n', &mut bytes)?;
        ensure!(
            bytes.pop() == Some(b'\n'),
            "truncated or oversized archive record"
        );
        if let Some(hash) = hash {
            ensure!(sha256(&bytes[..])? == hash, "changed trace record");
        }
        Ok(bytes)
    }

    pub(super) fn next<T: DeserializeOwned>(&mut self, hash: Option<&str>) -> Result<T> {
        Ok(serde_json::from_slice(&self.record(hash)?)?)
    }

    pub(super) fn finish(mut self) -> Result<()> {
        ensure!(
            self.0.fill_buf()?.is_empty()
                && self.0.into_inner().into_inner().fill_buf()?.is_empty(),
            "extra records or trailing data"
        );
        Ok(())
    }
}
