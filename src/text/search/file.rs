//! Portable lexical indexes. Stream one SafeTensors payload directly into
//! the final CSR and vocabulary. The checksum is independent of the order
//! of outer metadata keys. It detects damage, not forgery.
mod payload;
#[cfg(test)]
mod tests;

use super::{SearchIndex, SearchMethod, SearchSource, VocabularyLimits};
use crate::{
    artifact,
    storage::{self, DigestStream},
};
use anyhow::{Context, Result, ensure};
use safetensors::{
    Dtype,
    tensor::{Metadata, TensorInfo},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    path::Path,
};

const KEY: &str = "tabrivet_search_index";
const VERSION: u32 = 1;
const MAX_INDEX: usize = 256 << 20;
const MAX_HEADER: usize = 32 << 10;
const BUFFER: usize = 64 << 10;

/// Identity and sizes of a saved or verified lexical index. The content
/// digest covers the settings, optional CSV identity and all tensor values.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SearchIndexInfo {
    pub version: u32,
    pub method: SearchMethod,
    #[serde(flatten)]
    pub source: Option<SearchSource>,
    pub documents: usize,
    pub terms: usize,
    pub postings: usize,
    /// Logical bytes on the current platform, as in [`SearchIndex::storage_bytes`].
    pub index_bytes: usize,
    /// Complete file size, including the SafeTensors envelope.
    pub artifact_bytes: usize,
    pub content_sha256: String,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Header {
    version: u32,
    method: SearchMethod,
    source: Option<SearchSource>,
    documents: usize,
    terms: usize,
    term_bytes: usize,
    postings: usize,
}

impl Header {
    // Bound every factor before computing sizes, including on 32-bit targets.
    fn check(&self, limit: usize) -> Result<usize> {
        let limits = VocabularyLimits::default();
        self.method.validate()?;
        ensure!(self.version == VERSION, "unsupported search index version");
        ensure!(
            (1..=i32::MAX as usize).contains(&self.documents)
                && (1..=limits.max_terms).contains(&self.terms)
                && (self.terms..=self.terms * limits.max_token_bytes).contains(&self.term_bytes)
                && (self.terms..=MAX_INDEX / 8).contains(&self.postings),
            "invalid search index dimensions"
        );
        if let Some(source) = &self.source {
            let sha = &source.catalog.sha256;
            ensure!(
                source.catalog.rows == self.documents as u64
                    && source.catalog.groups.is_none()
                    && sha.len() == 64
                    && sha
                        .bytes()
                        .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
                    && (1..=4096).contains(&source.text.len())
                    && source.text.trim() == source.text
                    && !source.text.contains(char::is_control),
                "invalid search catalog metadata"
            );
        }
        let bytes = self.postings * 8
            + (self.terms + 1) * size_of::<usize>()
            + self.terms * size_of::<String>()
            + self.term_bytes
            + if self.method == SearchMethod::Tfidf {
                self.terms * 8
            } else {
                0
            };
        ensure!(
            bytes <= limit.min(MAX_INDEX),
            "search index exceeds byte budget"
        );
        Ok(bytes)
    }

    // The wire format always uses 32-bit offsets, not the host's usize.
    fn tensors(&self) -> Vec<(String, TensorInfo)> {
        let mut tensors = Vec::new();
        let mut end = 0;
        let mut add = |name: &str, dtype: Dtype, n: usize| {
            let start = end;
            end += n * (dtype.bitsize() / 8);
            tensors.push((
                name.to_owned(),
                TensorInfo {
                    dtype,
                    shape: vec![n],
                    data_offsets: (start, end),
                },
            ));
        };
        if self.method == SearchMethod::Tfidf {
            add("query_idf", Dtype::F64, self.terms);
        }
        add("row_offsets", Dtype::U32, self.terms + 1);
        add("document_ids", Dtype::U32, self.postings);
        add("weights", Dtype::F32, self.postings);
        add("vocabulary", Dtype::U8, self.term_bytes + 2 * self.terms);
        tensors
    }

    fn envelope(&self, header: &str, sha256: &str) -> Result<Vec<u8>> {
        let map = HashMap::from([
            (KEY.into(), header.to_owned()),
            ("sha256".into(), sha256.to_owned()),
        ]);
        let metadata = Metadata::new(Some(map), self.tensors())?;
        let mut bytes = serde_json::to_vec(&metadata)?;
        bytes.resize(bytes.len().next_multiple_of(8), b' ');
        ensure!(bytes.len() <= MAX_HEADER, "oversized search index header");
        Ok(bytes)
    }
}

fn start(header: &str) -> Sha256 {
    let mut hash = Sha256::new();
    hash.update(b"tabrivet-search-index-v1\0");
    hash.update((header.len() as u64).to_le_bytes());
    hash.update(header.as_bytes());
    hash
}

impl SearchIndex {
    fn info(&self, artifact_bytes: usize, content_sha256: String) -> SearchIndexInfo {
        let layout = self.postings.summary();
        SearchIndexInfo {
            version: VERSION,
            method: self.method,
            source: self.source.clone(),
            documents: layout.columns,
            terms: layout.rows,
            postings: layout.nonzero,
            index_bytes: self.bytes,
            artifact_bytes,
            content_sha256,
        }
    }

    /// Atomically publish a new SafeTensors file. Saves the vocabulary,
    /// weights, method and any CSV identity. Keep the mapping from row IDs
    /// to titles separately. The logical index must fit 256 MiB and any
    /// catalog column name must fit 4,096 UTF-8 bytes.
    ///
    /// ```
    /// use tabrivet::text::{SearchIndex, SearchMethod};
    /// let dir = tempfile::tempdir()?;
    /// let file = dir.path().join("news.safetensors");
    /// let index = SearchIndex::new(["Train times", "Bus times"], SearchMethod::default(), 1024)?;
    /// let saved = index.save(&file)?;
    /// let (restored, info) = SearchIndex::load_with_info(&file, 1024)?;
    /// assert_eq!(info.content_sha256, saved.content_sha256);
    /// assert_eq!(restored.session().search("bus", 1)?[0].0, 1);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn save(&self, path: &Path) -> Result<SearchIndexInfo> {
        let layout = self.postings.summary();
        let h = Header {
            version: VERSION,
            method: self.method,
            source: self.source.clone(),
            documents: layout.columns,
            terms: layout.rows,
            postings: layout.nonzero,
            term_bytes: self.terms().map(str::len).sum(),
        };
        ensure!(h.check(MAX_INDEX)? == self.bytes, "inconsistent index size");
        let header = serde_json::to_string(&h)?;
        let len = h.envelope(&header, &"0".repeat(64))?.len();
        storage::atomic(path, false, |file| {
            // Reserve the envelope, hash and write each byte once, then
            // complete the header before publishing the temporary file.
            file.seek(SeekFrom::Start((8 + len) as u64))?;
            let mut stream = DigestStream::with_hash(file, start(&header));
            let mut writer = BufWriter::with_capacity(BUFFER, &mut stream);
            payload::write(self, &mut writer)?;
            writer.flush()?;
            drop(writer);
            let (file, sha256) = stream.finish();
            let size = file.stream_position()? as usize;
            let metadata = h.envelope(&header, &sha256)?;
            ensure!(metadata.len() == len, "inconsistent search header size");
            file.rewind()?;
            file.write_all(&(len as u64).to_le_bytes())?;
            file.write_all(&metadata)?;
            Ok(self.info(size, sha256))
        })
    }

    /// Read and verify an index without the catalog. `max_bytes` bounds the
    /// logical index, up to 256 MiB. The loader also uses a 64 KiB stream
    /// buffer and a bounded header (at most 32 KiB before decoding).
    pub fn load(path: &Path, max_bytes: usize) -> Result<Self> {
        Ok(Self::load_with_info(path, max_bytes)?.0)
    }

    /// Like [`Self::load`], also returning file size and content SHA-256.
    /// Compare that digest with [`Self::save`] to identify a particular index.
    pub fn load_with_info(path: &Path, max_bytes: usize) -> Result<(Self, SearchIndexInfo)> {
        let limit = max_bytes.min(MAX_INDEX);
        let (mut file, size) = artifact::open_bounded(path, (limit + MAX_HEADER + 8) as u64)?;
        let mut prefix = [0; 8];
        file.read_exact(&mut prefix)?;
        let len = u64::from_le_bytes(prefix);
        ensure!(
            len <= MAX_HEADER as u64 && len <= size - 8,
            "invalid search header size"
        );
        let mut bytes = vec![0; len as usize];
        file.read_exact(&mut bytes)?;
        let metadata: Metadata =
            serde_json::from_slice(&bytes).context("invalid SafeTensors header")?;
        drop(bytes);
        let map = metadata
            .metadata()
            .as_ref()
            .context("missing search metadata")?;
        let header = map.get(KEY).context("not a TabRivet search index")?;
        let expected = map.get("sha256").context("missing search checksum")?;
        let h: Header = serde_json::from_str(header)?;
        let logical = h.check(limit)?;
        let tensors = h.tensors();
        ensure!(
            map.len() == 2
                && metadata.data_len() as u64 == size - len - 8
                && metadata.tensors().len() == tensors.len()
                && tensors.iter().all(|(name, t)| metadata
                    .info(name)
                    .is_some_and(|v| v.dtype == t.dtype
                        && v.shape == t.shape
                        && v.data_offsets == t.data_offsets)),
            "invalid search index tensors"
        );
        let stream = DigestStream::with_hash(file, start(header));
        let mut reader = BufReader::with_capacity(BUFFER, stream);
        let index = payload::read(h, logical, &mut reader)?;
        ensure!(reader.read(&mut [0])? == 0, "trailing search index data");
        let (_, hash) = reader.into_inner().finish();
        ensure!(&hash == expected, "search index checksum mismatch");
        let info = index.info(size as usize, hash);
        Ok((index, info))
    }
}
