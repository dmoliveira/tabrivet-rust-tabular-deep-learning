//! A model-bound SafeTensors reference. Recompute class support from the
//! verified labels, so no independently supplied mask can disagree with them.
use super::{IndexPrecision, NeighborClassifier, NeighborOptions, Predictor, ReferenceSupport};
use crate::{
    artifact,
    ranking::CosineIndex,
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

const KEY: &str = "tabrivet_neighbor_index";
const MAX_HEADER: usize = 4096;
const MAX_INDEX: usize = 256 << 20;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Header {
    version: u32,
    model: String,
    source: Option<String>,
    rows: usize,
    width: usize,
    precision: IndexPrecision,
    preserve_unrepresented: bool,
    search_below: Option<f64>,
}

impl Header {
    fn check(&self, model: &Predictor, limit: usize) -> Result<()> {
        ensure!(
            self.version == 1
                && self.model == model.content_sha256()
                && self.width == model.profile.model.width,
            "neighbor index requires the original model"
        );
        ensure!(
            self.source.as_ref().is_none_or(|s| s.len() == 64
                && s.bytes()
                    .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())),
            "invalid reference identity"
        );
        ensure!(
            self.search_below.is_none_or(|p| (0.0..=1.).contains(&p)),
            "invalid confidence cutoff"
        );
        let bytes = self.precision.row_bytes(self.width)? + 1;
        ensure!(
            self.rows > 0 && self.rows <= limit.min(MAX_INDEX) / bytes,
            "empty or oversized neighbor index"
        );
        Ok(())
    }

    fn tensors(&self) -> Vec<(String, TensorInfo)> {
        let dtype = match self.precision {
            IndexPrecision::F32 => Dtype::F32,
            IndexPrecision::Int8 => Dtype::I8,
        };
        let size = self.rows * self.width * (dtype.bitsize() / 8);
        vec![
            (
                "coordinates".into(),
                TensorInfo {
                    dtype,
                    shape: vec![self.rows, self.width],
                    data_offsets: (0, size),
                },
            ),
            (
                "labels".into(),
                TensorInfo {
                    dtype: Dtype::U8,
                    shape: vec![self.rows],
                    data_offsets: (size, size + self.rows),
                },
            ),
        ]
    }

    fn envelope(&self, header: &str, digest: &str) -> Result<Vec<u8>> {
        let map = HashMap::from([
            (KEY.into(), header.to_owned()),
            ("sha256".into(), digest.to_owned()),
        ]);
        let mut bytes = serde_json::to_vec(&Metadata::new(Some(map), self.tensors())?)?;
        bytes.resize(bytes.len().next_multiple_of(8), b' ');
        ensure!(bytes.len() <= MAX_HEADER, "oversized neighbor header");
        Ok(bytes)
    }
}

fn start(header: &str) -> Sha256 {
    let mut hash = Sha256::new();
    hash.update(b"tabrivet-neighbor-index-v1\0");
    hash.update((header.len() as u64).to_le_bytes());
    hash.update(header.as_bytes());
    hash
}

impl NeighborClassifier<'_> {
    /// Save the labeled reference, precision, confidence cutoff and support
    /// policy in a new file. Limit: 256 MiB of logical index storage.
    /// The index contains training labels and embeddings; keep it private.
    pub fn save_index(&self, path: &Path) -> Result<()> {
        let (rows, width) = self.index.shape();
        let h = Header {
            version: 1,
            model: self.model.content_sha256().into(),
            source: self.source.clone(),
            rows,
            width,
            precision: self.index_precision(),
            preserve_unrepresented: self.preserve,
            search_below: self.search_below,
        };
        h.check(self.model, self.options.max_index_bytes)?;
        let header = serde_json::to_string(&h)?;
        let len = h.envelope(&header, &"0".repeat(64))?.len();
        storage::atomic(path, false, |file| {
            file.seek(SeekFrom::Start((len + 8) as u64))?;
            let mut stream = DigestStream::with_hash(file, start(&header));
            let mut writer = BufWriter::new(&mut stream);
            self.index.write_coordinates(&mut writer)?;
            writer.write_all(&self.labels)?;
            writer.flush()?;
            drop(writer);
            let (file, digest) = stream.finish();
            let metadata = h.envelope(&header, &digest)?;
            ensure!(metadata.len() == len, "neighbor header size changed");
            file.rewind()?;
            file.write_all(&(len as u64).to_le_bytes())?;
            file.write_all(&metadata)?;
            Ok(())
        })
    }
}

impl Predictor {
    /// Load a saved labeled index for this exact model. Supply the current
    /// query settings (including k and weight) and index budget. Class flags
    /// are reconstructed from the stored labels before serving any queries.
    pub fn load_neighbor_index(
        &self,
        path: &Path,
        options: NeighborOptions,
    ) -> Result<NeighborClassifier<'_>> {
        self.check_neighbors(options)?;
        let limit = options.max_index_bytes.min(MAX_INDEX);
        let (mut file, size) = artifact::open_bounded(path, (8 + MAX_HEADER + limit) as u64)?;
        let mut bytes = [0; 8];
        file.read_exact(&mut bytes)?;
        let len = u64::from_le_bytes(bytes);
        ensure!(
            len <= MAX_HEADER as u64 && len <= size - 8,
            "invalid neighbor header size"
        );
        let mut bytes = vec![0; len as usize];
        file.read_exact(&mut bytes)?;
        let metadata: Metadata = serde_json::from_slice(&bytes)?;
        let map = metadata
            .metadata()
            .as_ref()
            .context("missing neighbor metadata")?;
        let header = map.get(KEY).context("expected a neighbor index")?;
        let expected = map.get("sha256").context("missing neighbor checksum")?;
        let h: Header = serde_json::from_str(header)?;
        h.check(self, limit)?;
        ensure!(
            map.len() == 2
                && metadata.data_len() as u64 == size - 8 - len
                && metadata.tensors().len() == 2
                && h.tensors().iter().all(|(name, t)| metadata
                    .info(name)
                    .is_some_and(|v| v.dtype == t.dtype
                        && v.shape == t.shape
                        && v.data_offsets == t.data_offsets)),
            "invalid neighbor tensor layout"
        );
        let mut reader = BufReader::new(DigestStream::with_hash(file, start(header)));
        let index = CosineIndex::read_coordinates(
            &mut reader,
            h.rows,
            h.width,
            h.precision,
            self.search_pool(options.search_threads)?,
        )?;
        let mut labels = vec![0; h.rows];
        reader.read_exact(&mut labels)?;
        ensure!(
            reader.read(&mut [0])? == 0,
            "unexpected trailing neighbor data"
        );
        let (_, digest) = reader.into_inner().finish();
        ensure!(&digest == expected, "neighbor checksum mismatch");
        let support = ReferenceSupport::new(self.profile.schema.classes.unwrap_or(2), &labels)?;
        Ok(NeighborClassifier {
            model: self,
            index,
            labels,
            support,
            preserve: h.preserve_unrepresented,
            source: h.source,
            options,
            search_below: h.search_below,
        })
    }
}
