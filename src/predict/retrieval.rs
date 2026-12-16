//! Encode a catalog once, then stream query batches and their nearest neighbors.
use super::{Embeddings, Predictor, data, ranking, storage};
use crate::{IndexPrecision, model, ranking::CosineIndex};
use anyhow::{Context, Result, ensure};
use std::path::Path;

/// Settings for [`Predictor::neighbors_batch_csv`] and [`Predictor::related_csv`].
#[derive(Clone, Copy, Debug)]
pub struct RetrievalOptions<'a> {
    /// Maximum hits per query, 1–65,536. Defaults to 10.
    pub k: usize,
    /// Rows per encoding batch in both files. Defaults to 512.
    pub batch_size: usize,
    /// Optional catalog ID column. Row indices are always written.
    pub item: Option<&'a str>,
    /// Logical catalog budget, including norms and IDs. Defaults to 256 MiB.
    /// See [`RetrievalReport::index_bytes`] for the exact accounting.
    pub max_index_bytes: usize,
    /// Override the CPU search pool with 1–256 threads. By default search
    /// reuses the native predictor's pool or runs serially in a Torch build.
    pub search_threads: Option<usize>,
}

impl Default for RetrievalOptions<'_> {
    fn default() -> Self {
        Self {
            k: 10,
            batch_size: 512,
            item: None,
            max_index_bytes: 256 * 1024 * 1024,
            search_threads: None,
        }
    }
}

/// Size of a completed CSV retrieval job. All row counts exclude headers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub struct RetrievalReport {
    /// Number of output records (one per match).
    pub rows: u64,
    pub query_rows: u64,
    pub catalog_rows: usize,
    /// Each catalog row needs `4 × model width + 8` bytes in float32,
    /// or `model width + 8` with [`IndexPrecision::Int8`]. With item IDs,
    /// add one `usize` per row and the UTF-8 bytes of all trimmed IDs.
    /// Excludes spare capacity, model weights, threads, CSV buffers,
    /// encoding batches and search scratch. This is not peak process RAM.
    pub index_bytes: usize,
}

// Store each ID once in a single string. No per-item String allocations
// survive the encoding batch, and no offsets are needed without an ID column.
#[derive(Default)]
struct Items {
    text: String,
    ends: Vec<usize>,
}

impl Items {
    fn storage_bytes(&self) -> usize {
        self.text.len() + size_of_val(self.ends.as_slice())
    }

    fn get(&self, i: usize) -> &str {
        if self.ends.is_empty() {
            return "";
        }
        let start = if i == 0 { 0 } else { self.ends[i - 1] };
        &self.text[start..self.ends[i]]
    }
}

fn keys(item: Option<&str>) -> Option<data::Keys<'_>> {
    item.map(|item| data::Keys { group: None, item })
}

// Both retrieval and classification keep a contiguous embedding catalog.
// Charge a full batch, including the caller's IDs or labels and future norms,
// before growing any catalog buffer.
pub(super) struct Catalog<'a> {
    predictor: &'a Predictor,
    builder: ranking::IndexBuilder,
    row_bytes: usize,
    limit: usize,
    left: usize,
}

impl<'a> Catalog<'a> {
    pub fn new(
        predictor: &'a Predictor,
        limit: usize,
        threads: Option<usize>,
        precision: IndexPrecision,
    ) -> Result<Self> {
        predictor.require_single()?;
        ensure!(limit > 0, "expected a positive index budget");
        let width = predictor.profile.model.width;
        Ok(Self {
            predictor,
            builder: ranking::IndexBuilder::new(width, precision, predictor.search_pool(threads)?)?,
            row_bytes: precision.row_bytes(width)?,
            limit,
            left: limit,
        })
    }

    pub fn push(&mut self, batch: &data::Batch, extra_bytes: usize) -> Result<()> {
        let width = self.predictor.profile.model.width;
        let rows = batch.y.len();
        // At most 65,536 rows × (1,024 floats + norm + offset + 256 ID bytes).
        let bytes = rows * self.row_bytes + extra_bytes;
        ensure!(
            bytes <= self.left,
            "catalog index exceeds {} bytes; increase the index budget",
            self.limit
        );
        self.left -= bytes;
        let part = self.predictor.net.embed(&batch.x, rows)?;
        self.builder.append(Embeddings::from_flat(width, part)?)
    }

    pub fn finish(self, extra_bytes: usize) -> Result<CosineIndex> {
        let index = self.builder.finish()?;
        debug_assert_eq!(self.limit - self.left, index.storage_bytes() + extra_bytes);
        Ok(index)
    }
}

impl Predictor {
    pub(super) fn search_pool(&self, threads: Option<usize>) -> Result<model::Pool> {
        match threads {
            Some(n) => model::pool(n),
            #[cfg(not(feature = "torch"))]
            None => Ok(self.net.pool.clone()),
            #[cfg(feature = "torch")]
            None => Ok(None),
        }
    }

    /// Search one catalog for every query in a CSV, without collecting the
    /// queries or the results. Both files need the model's feature columns
    /// but no targets. Use [`Self::neighbors_csv`] for a single query when
    /// the catalog is too large to keep in memory.
    ///
    /// The new CSV contains `query_index,query_id,rank,index,item,cosine`.
    /// Indices count from zero, ranks from one. Unspecified IDs are blank;
    /// duplicate IDs are allowed. Results follow query order, then decreasing
    /// cosine with earlier catalog rows winning ties. All embeddings must be
    /// nonzero. No partial output is published on a bad row or budget error.
    ///
    /// ```no_run
    /// # fn example(model: &tabrivet::Predictor) -> anyhow::Result<()> {
    /// use tabrivet::RetrievalOptions;
    /// let result = model.neighbors_batch_csv(
    ///     "examples/letters/validation.csv".as_ref(),
    ///     "examples/letters/train.csv".as_ref(),
    ///     "matches.csv".as_ref(),
    ///     None,
    ///     RetrievalOptions { max_index_bytes: 5 * 1024 * 1024, ..Default::default() },
    /// )?;
    /// println!("{} hits, {} index bytes", result.rows, result.index_bytes);
    /// # Ok(()) }
    /// ```
    pub fn neighbors_batch_csv(
        &self,
        queries: &Path,
        catalog: &Path,
        output: &Path,
        query_id: Option<&str>,
        options: RetrievalOptions<'_>,
    ) -> Result<RetrievalReport> {
        self.neighbors_batch_csv_with_precision(
            queries,
            catalog,
            output,
            query_id,
            options,
            IndexPrecision::F32,
        )
    }

    /// Like [`Self::neighbors_batch_csv`], with a choice of index encoding.
    /// [`IndexPrecision::Int8`] packs each catalog batch as it arrives and
    /// rounds each query before scoring. The CSV then contains approximate
    /// cosines; rankings can change. The model remains at full precision.
    pub fn neighbors_batch_csv_with_precision(
        &self,
        queries: &Path,
        catalog: &Path,
        output: &Path,
        query_id: Option<&str>,
        options: RetrievalOptions<'_>,
        precision: IndexPrecision,
    ) -> Result<RetrievalReport> {
        self.retrieve(
            catalog,
            Some((queries, query_id)),
            output,
            options,
            precision,
        )
    }

    /// Find the nearest **other** rows for each item in one CSV. The output
    /// layout matches [`Self::neighbors_batch_csv`]; `options.item` supplies
    /// both ID fields. Skip self by row index, even if IDs or vectors repeat.
    /// A singleton produces a header only. This is an exact quadratic scan
    /// without a quadratic score matrix.
    pub fn related_csv(
        &self,
        catalog: &Path,
        output: &Path,
        options: RetrievalOptions<'_>,
    ) -> Result<RetrievalReport> {
        self.related_csv_with_precision(catalog, output, options, IndexPrecision::F32)
    }

    /// Like [`Self::related_csv`], with optional [int8 compression](CosineIndex::quantized).
    /// Self-exclusion still uses the original row index, even if rounding
    /// makes two rows identical.
    pub fn related_csv_with_precision(
        &self,
        catalog: &Path,
        output: &Path,
        options: RetrievalOptions<'_>,
        precision: IndexPrecision,
    ) -> Result<RetrievalReport> {
        self.retrieve(catalog, None, output, options, precision)
    }

    fn read_catalog(
        &self,
        catalog: &Path,
        options: RetrievalOptions<'_>,
        precision: IndexPrecision,
    ) -> Result<(CosineIndex, Items)> {
        let mut builder = Catalog::new(
            self,
            options.max_index_bytes,
            options.search_threads,
            precision,
        )?;
        let mut items = Items::default();
        data::read_batches(
            catalog,
            &self.profile,
            false,
            options.batch_size,
            keys(options.item),
            |batch| {
                let id_bytes = batch.keys.iter().map(|(_, id)| id.len()).sum::<usize>();
                builder.push(batch, batch.keys.len() * size_of::<usize>() + id_bytes)?;
                items.text.try_reserve(id_bytes)?;
                items.ends.try_reserve(batch.keys.len())?;
                for (_, id) in &batch.keys {
                    items.text.push_str(id);
                    items.ends.push(items.text.len());
                }
                Ok(())
            },
        )?;
        let index = builder.finish(items.storage_bytes())?;
        Ok((index, items))
    }

    fn retrieve(
        &self,
        catalog: &Path,
        queries: Option<(&Path, Option<&str>)>,
        output: &Path,
        options: RetrievalOptions<'_>,
        precision: IndexPrecision,
    ) -> Result<RetrievalReport> {
        let k = options.k;
        ranking::check_k(k)?;
        storage::atomic(output, false, |file| {
            let (index, items) = self.read_catalog(catalog, options, precision)?;
            let (catalog_rows, width) = index.shape();
            let mut writer = csv::Writer::from_writer(file);
            writer.write_record(["query_index", "query_id", "rank", "index", "item", "cosine"])?;
            let mut rows = 0_u64;
            let mut emit = |query: u64, id: &str, hits: &[(usize, f64)]| -> Result<()> {
                rows = rows
                    .checked_add(hits.len() as u64)
                    .context("too many matches")?;
                for (rank, &(i, score)) in hits.iter().enumerate() {
                    writer.serialize((query, id, rank + 1, i, items.get(i), score))?;
                }
                Ok(())
            };
            let query_rows = if let Some((path, query_id)) = queries {
                let mut base = 0_u64;
                data::read_batches(
                    path,
                    &self.profile,
                    false,
                    options.batch_size,
                    keys(query_id),
                    |batch| {
                        let part = self.net.embed(&batch.x, batch.y.len())?;
                        let queries = Embeddings::from_flat(width, part)?;
                        index.search_each(&queries, k, |i, hits| {
                            let id = batch.keys.get(i).map_or("", |(_, id)| id.as_str());
                            emit(base + i as u64, id, hits)
                        })?;
                        base += batch.y.len() as u64;
                        Ok(())
                    },
                )?
            } else {
                index.related_each(k, |i, hits| emit(i as u64, items.get(i), hits))?;
                catalog_rows as u64
            };
            writer.flush()?;
            Ok(RetrievalReport {
                rows,
                query_rows,
                catalog_rows,
                index_bytes: index.storage_bytes() + items.storage_bytes(),
            })
        })
    }
}
