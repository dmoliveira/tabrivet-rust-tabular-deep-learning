//! Read the footer and exact byte ranges of the selected columns. The
//! page decoder sees only its own chunk; there is no hidden read-ahead.
use super::{Group, MAX_COLUMNS};
use anyhow::{Context, Result, ensure};
use bytes::Bytes;
use parquet::{
    basic::{ConvertedType, LogicalType, Type},
    column::reader::get_column_reader,
    errors::{ParquetError, Result as ParquetResult},
    file::{
        metadata::{ParquetMetaData, ParquetMetaDataReader},
        reader::{ChunkReader, Length},
        serialized_reader::SerializedPageReader,
    },
};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{Cursor, Read, Seek, SeekFrom},
    path::Path,
    sync::Arc,
};

const FOOTER_LIMIT: usize = 8 * 1024 * 1024;
const GROUP_LIMIT: u64 = 64 * 1024 * 1024;

struct Chunk {
    start: u64,
    data: Bytes,
}

impl Length for Chunk {
    fn len(&self) -> u64 {
        self.start + self.data.len() as u64
    }
}

impl ChunkReader for Chunk {
    type T = Cursor<Bytes>;

    fn get_read(&self, start: u64) -> ParquetResult<Self::T> {
        if !(self.start..=self.len()).contains(&start) {
            return Err(ParquetError::EOF("offset outside selected chunk".into()));
        }
        Ok(Cursor::new(
            self.data.slice((start - self.start) as usize..),
        ))
    }

    fn get_bytes(&self, start: u64, length: usize) -> ParquetResult<Bytes> {
        let bytes = self.get_read(start)?.into_inner();
        if length > bytes.len() {
            return Err(ParquetError::EOF("page exceeds selected chunk".into()));
        }
        Ok(bytes.slice(..length))
    }
}

pub(super) struct Shard {
    file: File,
    footer: u64,
    meta: ParquetMetaData,
    indices: Vec<usize>,
    pub types: Vec<Type>,
    pub groups: Vec<usize>,
    #[cfg(any(feature = "train", test))]
    pub rows: u64,
}

impl Shard {
    pub fn open(path: &Path, columns: &[String], fetched: &mut u64) -> Result<Self> {
        let mut file =
            File::open(path).with_context(|| format!("open Parquet shard {}", path.display()))?;
        let len = file.metadata()?.len();
        ensure!(len >= 12, "truncated Parquet shard");
        let mut header = [0; 4];
        file.read_exact(&mut header)?;
        file.seek(SeekFrom::End(-8))?;
        let mut trailer = [0; 8];
        file.read_exact(&mut trailer)?;
        ensure!(
            &header == b"PAR1" && &trailer[4..] == b"PAR1",
            "expected an unencrypted Parquet file"
        );
        let size = u32::from_le_bytes(trailer[..4].try_into()?) as usize;
        ensure!(
            (1..=FOOTER_LIMIT).contains(&size) && size as u64 <= len - 12,
            "invalid or oversized Parquet footer"
        );
        let footer = len - 8 - size as u64;
        file.seek(SeekFrom::Start(footer))?;
        let mut bytes = vec![0; size];
        file.read_exact(&mut bytes)?;
        *fetched = fetched
            .checked_add(size as u64 + 12)
            .context("Parquet byte count overflow")?;
        let meta = ParquetMetaDataReader::decode_metadata(&bytes)?;
        let schema = meta.file_metadata().schema_descr();
        ensure!(
            schema.num_columns() <= 4096 && columns.len() <= MAX_COLUMNS,
            "too many Parquet columns"
        );
        let mut names = BTreeMap::new();
        for (i, col) in schema.columns().iter().enumerate() {
            ensure!(
                col.path().parts().len() == 1
                    && col.max_rep_level() == 0
                    && names.insert(col.name(), i).is_none(),
                "expected unique flat, non-repeated Parquet fields"
            );
        }
        let mut indices = Vec::new();
        let mut types = Vec::new();
        for name in columns {
            let index = *names
                .get(name.as_str())
                .with_context(|| format!("missing Parquet column {name}"))?;
            let col = schema.column(index);
            let kind = col.physical_type();
            let logical = col.logical_type_ref();
            let converted = col.converted_type();
            let supported = match kind {
                Type::BOOLEAN | Type::FLOAT | Type::DOUBLE => {
                    logical.is_none() && converted == ConvertedType::NONE
                }
                // Writers can use either the legacy converted type or its
                // logical equivalent. A date or unsigned ID must not be
                // silently interpreted as a signed physical integer.
                Type::INT32 => {
                    matches!(converted, ConvertedType::NONE | ConvertedType::INT_32)
                        && logical.is_none_or(|t| t == &LogicalType::integer(32, true))
                }
                Type::INT64 => {
                    matches!(converted, ConvertedType::NONE | ConvertedType::INT_64)
                        && logical.is_none_or(|t| t == &LogicalType::integer(64, true))
                }
                Type::BYTE_ARRAY => {
                    matches!(logical, Some(LogicalType::String))
                        || (logical.is_none() && converted == ConvertedType::UTF8)
                }
                _ => false,
            };
            ensure!(
                supported && (0..=1).contains(&col.max_def_level()),
                "unsupported Parquet type for {name}"
            );
            indices.push(index);
            types.push(kind);
        }
        ensure!(
            (1..=65536).contains(&meta.num_row_groups()),
            "invalid Parquet row group count"
        );
        let mut groups = Vec::new();
        let mut rows = 0_u64;
        for group in meta.row_groups() {
            let n = u32::try_from(group.num_rows())?;
            ensure!(
                n > 0 && group.num_columns() == schema.num_columns(),
                "invalid Parquet row group"
            );
            groups.push(n as usize);
            rows += u64::from(n);
        }
        ensure!(
            u64::try_from(meta.file_metadata().num_rows())? == rows,
            "Parquet row count disagreement"
        );
        Ok(Self {
            file,
            footer,
            meta,
            indices,
            types,
            groups,
            #[cfg(any(feature = "train", test))]
            rows,
        })
    }

    pub fn read_group(&mut self, id: usize, fetched: &mut u64) -> Result<Group> {
        let part = self.meta.row_group(id);
        let mut columns = Vec::new();
        let mut budget = GROUP_LIMIT;
        for &index in &self.indices {
            let col = part.column(index);
            let start = u64::try_from(
                col.dictionary_page_offset()
                    .unwrap_or(col.data_page_offset()),
            )?;
            let size = u64::try_from(col.compressed_size())?;
            let decoded = u64::try_from(col.uncompressed_size())?;
            ensure!(
                col.file_path().is_none()
                    && col.num_values() == part.num_rows()
                    && start >= 4
                    && col.data_page_offset() >= start as i64
                    && size > 0
                    && decoded > 0
                    && start
                        .checked_add(size)
                        .is_some_and(|end| end <= self.footer),
                "invalid or external Parquet column chunk"
            );
            budget = budget
                .checked_sub(size.max(decoded))
                .context("projected Parquet row group exceeds 64 MiB")?;
            self.file.seek(SeekFrom::Start(start))?;
            let mut data = vec![0; size as usize];
            self.file.read_exact(&mut data)?;
            *fetched = fetched
                .checked_add(size)
                .context("Parquet byte count overflow")?;
            let source = Arc::new(Chunk {
                start,
                data: data.into(),
            });
            let pages = SerializedPageReader::new(source, col, self.groups[id], None)?;
            let desc = col.column_descr_ptr();
            columns.push((
                desc.max_def_level() == 1,
                get_column_reader(desc, Box::new(pages)),
            ));
        }
        Ok(Group::new(columns))
    }
}
