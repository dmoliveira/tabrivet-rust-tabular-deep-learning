//! Encode a catalog once, then stream query batches and their nearest neighbors.
use super::{Embeddings, Predictor, data, ranking, storage};
use crate::{model, ranking::CosineIndex};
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
    /// Each catalog row needs `4 × model width + 8` bytes. With item IDs,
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

impl Predictor {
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
        self.retrieve(catalog, Some((queries, query_id)), output, options)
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
        self.retrieve(catalog, None, output, options)
    }

    fn read_catalog(
        &self,
        catalog: &Path,
        options: RetrievalOptions<'_>,
    ) -> Result<(CosineIndex, Items)> {
        let pool = match options.search_threads {
            Some(n) => model::pool(n)?,
            #[cfg(not(feature = "torch"))]
            None => self.net.pool.clone(),
            #[cfg(feature = "torch")]
            None => None,
        };
        let width = self.profile.model.width;
        let mut items = Items::default();
        let mut vectors = Vec::new();
        let mut left = options.max_index_bytes;
        data::read_batches(
            catalog,
            &self.profile,
            false,
            options.batch_size,
            keys(options.item),
            |batch| {
                // Bounded by 65,536 rows × (1,024 floats + norm + offset + 256 ID bytes).
                // Charge the entire incoming batch before growing any catalog buffer.
                let id_bytes = batch.keys.iter().map(|(_, id)| id.len()).sum::<usize>();
                let bytes = batch.y.len() * (width * size_of::<f32>() + size_of::<f64>())
                    + batch.keys.len() * size_of::<usize>()
                    + id_bytes;
                ensure!(
                    bytes <= left,
                    "catalog index exceeds {} bytes; increase the index budget or omit item IDs",
                    options.max_index_bytes
                );
                left -= bytes;
                items.text.try_reserve(id_bytes)?;
                items.ends.try_reserve(batch.keys.len())?;
                for (_, id) in &batch.keys {
                    items.text.push_str(id);
                    items.ends.push(items.text.len());
                }
                let part = self.net.embed(&batch.x, batch.y.len())?;
                if vectors.is_empty() {
                    vectors = part;
                } else {
                    vectors.try_reserve(part.len())?;
                    vectors.extend_from_slice(&part);
                }
                Ok(())
            },
        )?;
        let index = CosineIndex::from_batch(Embeddings::from_flat(width, vectors)?, pool)?;
        debug_assert_eq!(
            options.max_index_bytes - left,
            index.storage_bytes() + items.storage_bytes()
        );
        Ok((index, items))
    }

    fn retrieve(
        &self,
        catalog: &Path,
        queries: Option<(&Path, Option<&str>)>,
        output: &Path,
        options: RetrievalOptions<'_>,
    ) -> Result<RetrievalReport> {
        let k = options.k;
        ranking::check_k(k)?;
        ensure!(
            options.max_index_bytes > 0,
            "expected a positive index budget"
        );
        storage::atomic(output, false, |file| {
            let (index, items) = self.read_catalog(catalog, options)?;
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
