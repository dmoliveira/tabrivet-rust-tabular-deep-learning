//! Lexical retrieval. Store one sparse posting per (term, document), never
//! the original documents or the document × document score matrix.
mod build;
mod candidates;
mod file;
#[cfg(test)]
mod tests;

use super::rows;
use crate::{
    data::Dataset,
    features::{Bm25Params, VocabularyLimits, lowercase, word_parts},
    matrix::{CsrMatrix, SparseSearch},
    ranking::check_k,
    storage,
};
use anyhow::{Context, Result, ensure};
pub use file::SearchIndexInfo;
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Weighting for lexical retrieval. Neither method needs class labels.
/// Both return positive scores only. Scores are not probabilities.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase", deny_unknown_fields)]
pub enum SearchMethod {
    /// Sum one contribution per distinct query term. For `tf` occurrences
    /// in a document of length `dl`, use
    /// `ln(1 + (N - df + 0.5)/(df + 0.5)) * tf * (k1 + 1) /
    /// (tf + k1 * (1 - b + b * dl / mean_dl))`.
    /// `N` includes empty documents, `df` counts documents with the term.
    Bm25 {
        /// Nonnegative finite saturation parameter. Zero ignores repeats and length.
        k1: f64,
        /// Length normalization in 0..=1. Zero ignores length.
        b: f64,
    },
    /// Cosine of count-weighted, L2-normalized [`crate::features::Tfidf`]
    /// rows. Unlike BM25, repeated query words also affect the weights.
    Tfidf,
}

impl Default for SearchMethod {
    fn default() -> Self {
        Bm25Params::default().into()
    }
}

impl From<Bm25Params> for SearchMethod {
    fn from(Bm25Params { k1, b }: Bm25Params) -> Self {
        Self::Bm25 { k1, b }
    }
}

impl SearchMethod {
    fn validate(self) -> Result<()> {
        if let Self::Bm25 { k1, b } = self {
            Bm25Params { k1, b }.validate()?;
        }
        Ok(())
    }
}

/// Catalog identity for an index built by [`SearchIndex::from_csv`].
/// The digest covers the whole file, including its header and unused columns.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SearchSource {
    pub catalog: Dataset,
    /// Column from which terms and posting weights were computed.
    pub text: String,
}

/// An immutable, in-memory catalog. Row IDs follow input order, including
/// empty rows. Split on non-alphanumeric characters, then lowercase each
/// Unicode word, as in [`crate::features::Tfidf`]. There is no stemming,
/// stop list or normalization. Only catalog words enter the vocabulary.
///
/// ```
/// use tabrivet::text::{SearchIndex, SearchMethod};
/// let catalog = ["Harbor light", "Harbor ferry", "City park"];
/// let index = SearchIndex::new(catalog, SearchMethod::default(), 4096)?;
/// let mut s = index.session();
/// assert_eq!(s.search("HARBOUR ferry", 3)?[0].0, 1);
/// assert_eq!(s.search_excluding("harbor", &[0], 1)?[0].0, 1);
/// assert!(s.search("mountain", 1)?.is_empty());
/// # Ok::<(), anyhow::Error>(())
/// ```
#[derive(Debug)]
pub struct SearchIndex {
    method: SearchMethod,
    source: Option<SearchSource>,
    terms: Vec<String>,
    // BM25 incorporates IDF in the postings. Only TF-IDF queries need this.
    idfs: Vec<f64>,
    postings: CsrMatrix,
    bytes: usize,
}

impl SearchIndex {
    /// Index one pass over a nonempty collection with at least one word.
    /// Use at most 100,000 distinct terms, 4,096 UTF-8 bytes per document
    /// and 256 bytes per lowercase word. `max_bytes` bounds the logical
    /// index (see [`Self::storage_bytes`]). A separate construction array
    /// of eight bytes per document must also fit this limit. Building also
    /// uses temporary count lists and an ordered dictionary.
    pub fn new(
        documents: impl IntoIterator<Item = impl AsRef<str>>,
        method: SearchMethod,
        max_bytes: usize,
    ) -> Result<Self> {
        Self::try_new(documents.into_iter().map(Ok), method, max_bytes)
    }

    /// Index one named column and retain its name and the file fingerprint.
    /// Document IDs count CSV records in order, starting at zero.
    pub fn from_csv(
        catalog: &Path,
        text: &str,
        method: SearchMethod,
        max_bytes: usize,
    ) -> Result<Self> {
        let mut docs = rows::open(catalog, text, None)?;
        let mut index = Self::try_new(
            docs.by_ref().map(|row| row.map(|(s, _)| s)),
            method,
            max_bytes,
        )?;
        index.source = Some(SearchSource {
            catalog: docs.finish()?,
            text: text.into(),
        });
        Ok(index)
    }

    /// Scoring method fixed at construction, including any BM25 parameters.
    pub fn method(&self) -> SearchMethod {
        self.method
    }

    /// CSV identity, or `None` for an index built from an iterator.
    pub fn source(&self) -> Option<&SearchSource> {
        self.source.as_ref()
    }

    /// Catalog terms in posting row order, sorted by Rust string comparison.
    pub fn terms(&self) -> impl ExactSizeIterator<Item = &str> {
        self.terms.iter().map(String::as_str)
    }

    /// Term × document matrix. Multiply a [`SearchSession::encode`] row
    /// by this matrix to reproduce the scores. Weights are computed in
    /// `f64` then rounded to `f32`, including TF-IDF query weights.
    pub fn postings(&self) -> &CsrMatrix {
        &self.postings
    }

    /// Logical CSR bytes plus one `String` header and the word bytes per
    /// term, plus one `f64` per TF-IDF term. Excludes allocator overhead,
    /// spare capacity, construction scratch and per-caller buffers.
    pub fn storage_bytes(&self) -> usize {
        self.bytes
    }

    /// Create a reusable query workspace. Concurrent callers can share
    /// this index with a separate session each.
    pub fn session(&self) -> SearchSession<'_> {
        SearchSession {
            index: self,
            lower: String::new(),
            columns: Vec::new(),
            query: Vec::new(),
            search: self.postings.search_session(),
        }
    }
}

// The original Tfidf adds IDF per occurrence before normalizing. Reproduce
// the same rounding order, including repeated words in either input.
fn weight(idf: f64, count: usize) -> f64 {
    (0..count).fold(0., |sum, _| sum + idf)
}

fn visit(
    text: &str,
    lower: &mut String,
    document_bytes: usize,
    mut accept: impl FnMut(&str) -> Result<()>,
) -> Result<()> {
    ensure!(
        text.len() <= document_bytes,
        "document exceeds {document_bytes} bytes"
    );
    let limits = VocabularyLimits::default();
    for part in word_parts(text) {
        let word = lowercase(part, lower)?;
        ensure!(
            word.len() <= limits.max_token_bytes,
            "term exceeds {} bytes",
            limits.max_token_bytes
        );
        accept(&word)?;
    }
    Ok(())
}

/// A caller's reusable word, query and [`SparseSearch`] buffers. All
/// returned slices borrow the session. Use `.to_vec()` to keep a result.
pub struct SearchSession<'a> {
    index: &'a SearchIndex,
    lower: String,
    columns: Vec<u32>,
    query: Vec<(u32, f32)>,
    search: SparseSearch<'a>,
}

impl SearchSession<'_> {
    /// Retained bytes for lowercasing, term IDs, query weights and
    /// [`SparseSearch::buffer_bytes`]. Excludes the shared index, inputs,
    /// temporary Unicode strings and allocator overhead. Buffers grow on
    /// demand; drop this caller's session to release them.
    pub fn buffer_bytes(&self) -> usize {
        self.lower.capacity()
            + self.columns.capacity() * size_of::<u32>()
            + self.query.capacity() * size_of::<(u32, f32)>()
            + self.search.buffer_bytes()
    }

    /// Encode one query as sorted `(term ID, weight)` pairs. Skip unknown
    /// words. Queries accept up to 4,096 bytes and 256 bytes per lowercase word,
    /// even if the index was built with a larger catalog document limit.
    pub fn encode(&mut self, text: &str) -> Result<&[(u32, f32)]> {
        self.columns.clear();
        self.query.clear();
        let limit = VocabularyLimits::default().max_document_bytes;
        visit(text, &mut self.lower, limit, |word| {
            if let Ok(id) = self.index.terms.binary_search_by(|s| s.as_str().cmp(word)) {
                self.columns.push(id as u32);
            }
            Ok(())
        })?;
        self.columns.sort_unstable();
        if self.index.method != SearchMethod::Tfidf {
            self.columns.dedup();
            self.query.extend(self.columns.iter().map(|&id| (id, 1.)));
        } else {
            let weights = self.columns.chunk_by(|a, b| a == b).map(|group| {
                let id = group[0];
                (id, weight(self.index.idfs[id as usize], group.len()))
            });
            let norm = weights.clone().map(|(_, x)| x * x).sum::<f64>().sqrt();
            self.query
                .extend(weights.map(|(id, x)| (id, (x / norm) as f32)));
        }
        Ok(&self.query)
    }

    /// Return up to `k` (1–65,536) positive `(document ID, score)` pairs.
    /// Sum products in lexical term order in `f32`. Higher scores come
    /// first and earlier catalog rows win ties. No shared terms: no hits.
    pub fn search(&mut self, text: &str, k: usize) -> Result<&[(u32, f32)]> {
        self.search_excluding(text, &[], k)
    }

    /// Skip these strictly increasing zero-based catalog IDs before
    /// selecting the best matches. A failed request can be retried.
    pub fn search_excluding(
        &mut self,
        text: &str,
        excluded: &[u32],
        k: usize,
    ) -> Result<&[(u32, f32)]> {
        self.encode(text)?;
        self.search.search_excluding(&self.query, excluded, k)
    }

    /// Rank only the supplied documents, using the **original** catalog's
    /// vocabulary, frequencies and weights. Supply strictly increasing
    /// zero-based IDs. An empty list gives no matches. The eligible list
    /// can change between queries. Like [`Self::search`], the result borrows
    /// the session and contains only positive scores.
    ///
    /// ```
    /// use tabrivet::text::{SearchIndex, SearchMethod};
    /// let titles = ["Harbor tours", "Museum tours", "Harbor market", "City park"];
    /// let index = SearchIndex::new(titles, SearchMethod::default(), 4096)?;
    /// let mut s = index.session();
    /// assert_eq!(s.search("Harbor", 1)?[0].0, 0);
    /// // Row 0 is unavailable. Select after applying the filter.
    /// assert_eq!(s.search_within("Harbor", &[1, 2], 1)?[0].0, 2);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn search_within(
        &mut self,
        text: &str,
        eligible: &[u32],
        k: usize,
    ) -> Result<&[(u32, f32)]> {
        self.encode(text)?;
        self.search.search_within(&self.query, eligible, k)
    }
}

/// Configuration for [`Self::search_csv`]. Defaults to BM25, ten matches
/// and a 64 MiB logical index limit.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SearchOptions {
    pub method: SearchMethod,
    pub k: usize,
    pub max_index_bytes: usize,
}

impl Default for SearchOptions {
    fn default() -> Self {
        Self {
            method: SearchMethod::default(),
            k: 10,
            max_index_bytes: 64 << 20,
        }
    }
}

/// Fingerprints and counts for a complete lexical search export.
#[derive(Debug, Serialize)]
pub struct SearchReport {
    pub catalog: Dataset,
    pub queries: Dataset,
    /// Identity of the optional single-column candidate CSV.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub within: Option<Dataset>,
    pub options: SearchOptions,
    pub exclude_self: bool,
    pub terms: usize,
    pub postings: usize,
    pub index_bytes: usize,
    /// Queries returning no matches, including unknown-only text.
    pub empty_lists: u64,
    /// Number of matches written, excluding the header.
    pub output_rows: u64,
}

/// Result of exporting a separate query CSV against an existing index.
#[derive(Debug, Serialize)]
pub struct SearchExport {
    pub queries: Dataset,
    /// Identity of the optional single-column candidate CSV.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub within: Option<Dataset>,
    pub k: usize,
    pub empty_lists: u64,
    pub output_rows: u64,
}

impl SearchOptions {
    /// Read a catalog, then stream queries in order. Use the named column
    /// in both CSVs. `None` searches each catalog row against **other**
    /// rows, excluding itself by index. Explicit query files allow
    /// self-matches. Output columns: `query_index,rank,index,score`, with
    /// zero-based row IDs and one-based ranks. Empty lists emit no records.
    /// Indices count CSV data records, skipping blank physical lines. Quote
    /// an empty field (`""`) to preserve a one-column record. Only publish
    /// a complete new CSV, never overwrite an existing file.
    pub fn search_csv(
        self,
        catalog: &Path,
        queries: Option<&Path>,
        text: &str,
        output: &Path,
    ) -> Result<SearchReport> {
        self.search_csv_filtered(catalog, queries, text, None, output)
    }

    /// Like [`Self::search_csv`], optionally limiting matches to the IDs
    /// in a separate `index` CSV. See [`SearchIndex::search_csv_filtered`]
    /// for the format. All catalog rows still determine word weights.
    /// Omitting `queries` still hides each row from its own results.
    pub fn search_csv_filtered(
        self,
        catalog: &Path,
        queries: Option<&Path>,
        text: &str,
        within: Option<&Path>,
        output: &Path,
    ) -> Result<SearchReport> {
        check_k(self.k)?;
        storage::atomic(output, false, |file| {
            let index = SearchIndex::from_csv(catalog, text, self.method, self.max_index_bytes)?;
            let export = index.export(
                queries.unwrap_or(catalog),
                text,
                self.k,
                queries.is_none(),
                within,
                file,
            )?;
            let catalog = index.source.context("missing catalog identity")?.catalog;
            ensure!(
                queries.is_some() || export.queries == catalog,
                "catalog changed during search"
            );
            Ok(SearchReport {
                catalog,
                queries: export.queries,
                within: export.within,
                options: self,
                exclude_self: queries.is_none(),
                terms: index.terms.len(),
                postings: index.postings.summary().nonzero,
                index_bytes: index.bytes,
                empty_lists: export.empty_lists,
                output_rows: export.output_rows,
            })
        })
    }
}

impl SearchIndex {
    /// Stream a separate CSV of queries against this index. The text
    /// column may differ from the catalog's. Self-matches are eligible.
    /// Uses the same atomic output format as [`SearchOptions::search_csv`].
    pub fn search_csv(
        &self,
        queries: &Path,
        text: &str,
        k: usize,
        output: &Path,
    ) -> Result<SearchExport> {
        self.search_csv_filtered(queries, text, None, k, output)
    }

    /// Stream queries against a fixed list of eligible documents.
    /// `within` is a CSV with one column, `index`, containing up to
    /// 1,048,576 strictly increasing zero-based catalog IDs. Header only
    /// means no eligible titles. `None` means the full catalog. The
    /// returned fingerprint covers the entire filter file. To change the
    /// list per request, use [`SearchSession::search_within`] instead.
    pub fn search_csv_filtered(
        &self,
        queries: &Path,
        text: &str,
        within: Option<&Path>,
        k: usize,
        output: &Path,
    ) -> Result<SearchExport> {
        check_k(k)?;
        storage::atomic(output, false, |file| {
            self.export(queries, text, k, false, within, file)
        })
    }

    fn export(
        &self,
        path: &Path,
        text: &str,
        k: usize,
        exclude_self: bool,
        within: Option<&Path>,
        file: &mut std::fs::File,
    ) -> Result<SearchExport> {
        let candidates = within
            .map(|path| candidates::read(path, self.postings.shape().1))
            .transpose()?;
        let mut input = rows::open(path, text, None)?;
        let mut session = self.session();
        let mut csv = csv::Writer::from_writer(file);
        csv.write_record(["query_index", "rank", "index", "score"])?;
        let (mut empty_lists, mut output_rows) = (0, 0);
        for (i, row) in input.by_ref().enumerate() {
            let (s, _) = row?;
            let hide = exclude_self.then(|| u32::try_from(i)).transpose()?;
            let context = || format!("searching query {}", i + 1);
            let list = if let Some((ids, _)) = &candidates {
                session.encode(&s).with_context(context)?;
                session.search.within(&session.query, ids, hide, k)
            } else {
                session.search_excluding(&s, hide.as_slice(), k)
            }
            .with_context(context)?;
            empty_lists += u64::from(list.is_empty());
            for (rank, &(id, score)) in list.iter().enumerate() {
                csv.serialize((i, rank + 1, id, score))?;
                output_rows += 1;
            }
        }
        csv.flush()?;
        Ok(SearchExport {
            queries: input.finish()?,
            within: candidates.map(|(_, source)| source),
            k,
            empty_lists,
            output_rows,
        })
    }
}
