//! Accumulate raw counts once. After the last document fixes N and df,
//! consume the dictionary in lexical order to write the final posting lists.
use super::{SearchIndex, SearchMethod, VocabularyLimits, visit, weight};
use crate::{features::tfidf_idf, matrix::CsrBuilder};
use anyhow::{Context, Result, ensure};
use std::collections::BTreeMap;

type Counts = BTreeMap<String, Vec<(u32, u32)>>;

struct Catalog {
    counts: Counts,
    lengths: Vec<f64>,
    remaining: usize,
}

impl Catalog {
    fn charge(&mut self, bytes: usize) -> Result<()> {
        self.remaining = self
            .remaining
            .checked_sub(bytes)
            .context("search index exceeds byte budget")?;
        Ok(())
    }

    fn add(&mut self, word: &str, doc: u32, tfidf: bool) -> Result<()> {
        let bytes = size_of::<(u32, f32)>();
        if let Some(list) = self.counts.get_mut(word) {
            if let Some((last, tf)) = list.last_mut()
                && *last == doc
            {
                *tf += 1;
            } else {
                self.remaining = self
                    .remaining
                    .checked_sub(bytes)
                    .context("search index exceeds byte budget")?;
                list.push((doc, 1));
            }
        } else {
            ensure!(
                self.counts.len() < VocabularyLimits::default().max_terms,
                "too many search terms"
            );
            let idf = if tfidf { size_of::<f64>() } else { 0 };
            self.charge(bytes + size_of::<String>() + word.len() + idf + size_of::<usize>())?;
            self.counts.insert(word.to_owned(), vec![(doc, 1)]);
        }
        Ok(())
    }

    // Reuse the document lengths for denominators. Empty documents have
    // no postings; we never divide by their zero norms.
    fn prepare(&mut self, method: SearchMethod) -> Vec<f64> {
        let n = self.lengths.len();
        let mut idfs = Vec::new();
        match method {
            SearchMethod::Bm25 { b, .. } => {
                let mean = self.lengths.iter().sum::<f64>() / n as f64;
                for length in &mut self.lengths {
                    *length = 1. - b + b * *length / mean;
                }
            }
            SearchMethod::Tfidf => {
                self.lengths.fill(0.);
                for list in self.counts.values() {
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
        if let SearchMethod::Bm25 { k1, b } = method {
            ensure!(k1.is_finite() && k1 >= 0., "expected finite k1 >= 0");
            ensure!((0.0..=1.).contains(&b), "expected b in 0..=1");
        }
        let mut data = Catalog {
            counts: Counts::new(),
            lengths: vec![],
            remaining: max_bytes,
        };
        data.charge(size_of::<usize>())?; // initial CSR offset
        let mut lower = String::new();
        for (i, doc) in documents.into_iter().enumerate() {
            let doc = doc.with_context(|| format!("reading catalog row {}", i + 1))?;
            ensure!(
                i < i32::MAX as usize && i < max_bytes / size_of::<f64>(),
                "catalog lengths exceed index budget or CSR width"
            );
            let mut length = 0.;
            visit(doc.as_ref(), &mut lower, |word| {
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
            let df = list.len() as f64;
            let idf = match method {
                SearchMethod::Bm25 { .. } => ((n as f64 - df + 0.5) / (df + 0.5)).ln_1p(),
                SearchMethod::Tfidf => idfs[column],
            };
            postings.push_row(list.into_iter().map(|(doc, count)| {
                let length = data.lengths[doc as usize];
                let tf = f64::from(count);
                let value = match method {
                    // Rescale before multiplication for extreme finite k1.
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
            terms,
            idfs,
            postings: postings.finish()?,
            bytes: max_bytes - data.remaining,
        })
    }
}
