//! Accumulate raw counts once. After the last document fixes N and df,
//! consume the dictionary in lexical order to write the final posting lists.
use super::{Bm25Params, SearchIndex, SearchMethod, VocabularyLimits, visit, weight};
use crate::{features::tfidf_idf, matrix::CsrBuilder};
use anyhow::{Context, Result, ensure};
use std::{collections::BTreeMap, slice};

type Posting = (u32, u32);

// Each term starts with one document, even if it occurs many times there.
// Only a second distinct document needs a separately allocated count list.
enum Counts {
    One(Posting),
    Many(Vec<Posting>),
}

impl Counts {
    fn as_slice(&self) -> &[Posting] {
        match self {
            Self::One(first) => slice::from_ref(first),
            Self::Many(list) => list,
        }
    }

    fn record(&mut self, doc: u32, remaining: &mut usize) -> Result<()> {
        let (last, count) = match self {
            Self::One(first) => first,
            Self::Many(list) => list.last_mut().expect("at least two documents"),
        };
        if *last == doc {
            *count += 1;
            return Ok(());
        }
        charge(remaining, size_of::<(u32, f32)>())?;
        match self {
            Self::One(first) => {
                let mut list = Vec::new();
                list.extend([*first, (doc, 1)]);
                *self = Self::Many(list);
            }
            Self::Many(list) => list.push((doc, 1)),
        }
        Ok(())
    }
}

struct Catalog {
    counts: BTreeMap<String, Counts>,
    lengths: Vec<f64>,
    remaining: usize,
}

fn charge(remaining: &mut usize, bytes: usize) -> Result<()> {
    *remaining = remaining
        .checked_sub(bytes)
        .context("search index exceeds byte budget")?;
    Ok(())
}

impl Catalog {
    fn add(&mut self, word: &str, doc: u32, tfidf: bool) -> Result<()> {
        if let Some(list) = self.counts.get_mut(word) {
            return list.record(doc, &mut self.remaining);
        }
        ensure!(
            self.counts.len() < VocabularyLimits::default().max_terms,
            "too many search terms"
        );
        let idf = if tfidf { size_of::<f64>() } else { 0 };
        let term = size_of::<String>() + word.len() + idf + size_of::<usize>();
        charge(&mut self.remaining, term + size_of::<(u32, f32)>())?;
        self.counts.insert(word.to_owned(), Counts::One((doc, 1)));
        Ok(())
    }

    // Reuse the document lengths for denominators. Empty documents have
    // no postings; we never divide by their zero norms.
    fn prepare(&mut self, method: SearchMethod) -> Vec<f64> {
        let n = self.lengths.len();
        let mut idfs = Vec::new();
        match method {
            SearchMethod::Bm25 { k1, b } => {
                Bm25Params { k1, b }.normalize_lengths(&mut self.lengths)
            }
            SearchMethod::Tfidf => {
                self.lengths.fill(0.);
                for list in self.counts.values().map(Counts::as_slice) {
                    let idf = tfidf_idf(n, list.len());
                    idfs.push(idf);
                    for &(doc, count) in list {
                        let w = weight(idf, count as usize);
                        self.lengths[doc as usize] += w * w;
                    }
                }
                for norm in &mut self.lengths {
                    *norm = norm.sqrt();
                }
            }
        }
        idfs
    }
}

impl SearchIndex {
    /// Like [`Self::new`], accepting a fallible stream. Stops at the
    /// first bad document or failed read. No second pass over the input.
    pub fn try_new(
        documents: impl IntoIterator<Item = Result<impl AsRef<str>>>,
        method: SearchMethod,
        max_bytes: usize,
    ) -> Result<Self> {
        Self::try_new_with_document_limit(
            documents,
            method,
            max_bytes,
            VocabularyLimits::default().max_document_bytes,
        )
    }

    /// Like [`Self::try_new`], with a caller-selected maximum of 1 byte to
    /// 1 MiB per catalog document. Reject oversize UTF-8 input before
    /// tokenizing it; never truncate text or split a document into results.
    /// This limit applies during construction only. The index format, term
    /// limits, query limit (4 KiB), and `max_bytes` budget are independent.
    ///
    /// ```
    /// use tabrivet::text::{SearchIndex, SearchMethod};
    /// let paper = "methods ".repeat(700) + "conclusion";
    /// let index = SearchIndex::try_new_with_document_limit(
    ///     [Ok(paper)], SearchMethod::default(), 1 << 20, 16 << 10,
    /// )?;
    /// assert_eq!(index.session().search("conclusion", 1)?[0].0, 0);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn try_new_with_document_limit(
        documents: impl IntoIterator<Item = Result<impl AsRef<str>>>,
        method: SearchMethod,
        max_bytes: usize,
        max_document_bytes: usize,
    ) -> Result<Self> {
        method.validate()?;
        ensure!(
            (1..=1 << 20).contains(&max_document_bytes),
            "max_document_bytes must be between 1 and 1048576"
        );
        let mut data = Catalog {
            counts: BTreeMap::new(),
            lengths: vec![],
            remaining: max_bytes,
        };
        charge(&mut data.remaining, size_of::<usize>())?; // initial CSR offset
        let mut lower = String::new();
        for (i, doc) in documents.into_iter().enumerate() {
            let doc = doc.with_context(|| format!("reading catalog row {}", i + 1))?;
            ensure!(
                i < i32::MAX as usize && i < max_bytes / size_of::<f64>(),
                "catalog lengths exceed index budget or CSR width"
            );
            let mut length = 0.;
            visit(doc.as_ref(), &mut lower, max_document_bytes, |word| {
                length += 1.;
                data.add(word, i as u32, method == SearchMethod::Tfidf)
            })
            .with_context(|| format!("indexing catalog row {}", i + 1))?;
            data.lengths.push(length);
        }
        ensure!(!data.counts.is_empty(), "no words in catalog");
        let idfs = data.prepare(method);
        let n = data.lengths.len();
        let mut terms = Vec::with_capacity(data.counts.len());
        let mut postings = CsrBuilder::new(n, max_bytes)?;
        for (column, (term, list)) in data.counts.into_iter().enumerate() {
            terms.push(term);
            let list = list.as_slice();
            let df = list.len() as f64;
            let idf = match method {
                SearchMethod::Bm25 { .. } => ((n as f64 - df + 0.5) / (df + 0.5)).ln_1p(),
                SearchMethod::Tfidf => idfs[column],
            };
            postings.push_row(list.iter().map(|&(doc, count)| {
                let length = data.lengths[doc as usize];
                let tf = f64::from(count);
                let value = match method {
                    // Preserve lexical posting arithmetic: IDF first. Counts
                    // are u32 here; rescale for extreme finite k1.
                    SearchMethod::Bm25 { k1, .. } if k1 > 1e290 => {
                        idf * tf * (1. + k1.recip()) / (tf / k1 + length)
                    }
                    SearchMethod::Bm25 { k1, .. } => idf * tf * (k1 + 1.) / (tf + k1 * length),
                    SearchMethod::Tfidf => weight(idf, count as usize) / length,
                };
                (doc as usize, value as f32)
            }))?;
        }
        Ok(Self {
            method,
            source: None,
            terms,
            idfs,
            postings: postings.finish()?,
            bytes: max_bytes - data.remaining,
        })
    }
}
