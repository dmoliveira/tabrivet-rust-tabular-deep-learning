//! Binary word and character features with a frozen training vocabulary.
mod lookup;

use crate::matrix::{CsrBuilder, CsrMatrix};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{borrow::Cow, collections::HashMap};

/// Text units to count once per document. Character windows never cross a
/// word boundary. `~` distinguishes triples from ordinary words; `^` and
/// `$` mark the beginning and end of a word.
///
/// ```
/// use tabrivet::features::{TextFeatures, VocabularyLimits};
/// let v = TextFeatures::WordsAndTrigrams.fit(["cat", "cats"], 2, VocabularyLimits::default())?;
/// assert!(v.terms().eq(["~^ca", "~cat"]));
/// let x = v.transform(["catch", "dog"], 128)?;
/// assert!(x.row_lengths().eq([2, 0]));
/// # Ok::<(), anyhow::Error>(())
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TextFeatures {
    /// Unicode alphanumeric runs after lowercasing the entire document.
    #[default]
    Words,
    /// Whole words plus windows of three Unicode scalar values in `^word$`.
    WordsAndTrigrams,
}

/// Inclusive bounds for fitting, restoring and applying a [`BinaryVocabulary`].
#[derive(Clone, Copy, Debug)]
pub struct VocabularyLimits {
    /// Distinct training terms **before** filtering, or restored columns.
    pub max_terms: usize,
    /// UTF-8 bytes per lowercase word or encoded triple, even when unseen.
    pub max_token_bytes: usize,
    /// Raw UTF-8 bytes per document, checked before lowercase allocation.
    pub max_document_bytes: usize,
}

impl Default for VocabularyLimits {
    /// 100,000 terms before filtering, 256 bytes per word and 4 KiB per document.
    fn default() -> Self {
        Self {
            max_terms: 100_000,
            max_token_bytes: 256,
            max_document_bytes: 4096,
        }
    }
}

#[derive(Default)]
struct Tokens {
    lower: String,
    triple: String,
}

// Keep the whole-string behavior of str::to_lowercase. Capital sigma is
// Unicode's only language-independent contextual lowercase mapping. Delegate
// that case to Rust, including combining marks on either side of the sigma.
pub(crate) fn lowercase<'a>(text: &str, buffer: &'a mut String) -> Result<Cow<'a, str>> {
    let ascii = text.is_ascii();
    if !ascii && text.contains('Σ') {
        return Ok(Cow::Owned(text.to_lowercase()));
    }
    buffer.clear();
    buffer.try_reserve(text.len())?;
    if ascii {
        buffer.push_str(text);
        buffer.make_ascii_lowercase();
    } else {
        // A mapping can expand, e.g. İX becomes i + U+0307 + x.
        for c in text.chars().flat_map(char::to_lowercase) {
            buffer.try_reserve(c.len_utf8())?;
            buffer.push(c);
        }
    }
    Ok(Cow::Borrowed(buffer))
}

impl VocabularyLimits {
    fn validate(self) -> Result<()> {
        ensure!(self.max_terms > 0, "max_terms must be positive");
        ensure!(self.max_token_bytes > 0, "max_token_bytes must be positive");
        ensure!(
            self.max_document_bytes > 0,
            "max_document_bytes must be positive"
        );
        Ok(())
    }

    fn check_token(self, word: &str) -> Result<()> {
        ensure!(
            word.len() <= self.max_token_bytes,
            "token exceeds {} bytes",
            self.max_token_bytes
        );
        Ok(())
    }

    fn visit(
        self,
        text: &str,
        features: TextFeatures,
        tokens: &mut Tokens,
        mut accept: impl FnMut(&str) -> Result<()>,
    ) -> Result<()> {
        ensure!(
            text.len() <= self.max_document_bytes,
            "document exceeds {} bytes",
            self.max_document_bytes
        );
        let lower = lowercase(text, &mut tokens.lower)?;
        let triple = &mut tokens.triple;
        if features == TextFeatures::WordsAndTrigrams && triple.capacity() < 13 {
            triple.clear();
            triple.try_reserve_exact(13)?; // ~ and three UTF-8 scalars
        }
        for word in lower
            .split(|c: char| !c.is_alphanumeric())
            .filter(|s| !s.is_empty())
        {
            self.check_token(word)?;
            accept(word)?;
            if features == TextFeatures::WordsAndTrigrams {
                let mut chars = word.chars();
                let (mut a, mut b) = ('^', chars.next().expect("nonempty word"));
                for c in chars.chain(['$']) {
                    triple.clear();
                    triple.extend(['~', a, b, c]);
                    self.check_token(triple)?;
                    accept(triple)?;
                    (a, b) = (b, c);
                }
            }
        }
        Ok(())
    }
}

/// One column per retained term, ordered by Rust string comparison.
/// Lowercase the whole document with Unicode rules, then take maximal
/// alphanumeric runs. No stemming, normalization or stop list.
///
/// ```
/// use tabrivet::features::{BinaryVocabulary, VocabularyLimits};
/// let train = ["Red red fox", "FOX red", "owl"];
/// let vocab = BinaryVocabulary::fit(train, 2, VocabularyLimits::default())?;
/// assert!(vocab.terms().eq(["fox", "red"]));
/// let x = vocab.transform(["RED red owl", "", "new"], 1024)?;
/// assert_eq!(x.row(0)?, [(1, 1.)]);
/// assert!(x.row_lengths().eq([1, 0, 0]));
/// # Ok::<(), anyhow::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct BinaryVocabulary {
    terms: Vec<String>,
    limits: VocabularyLimits,
    features: TextFeatures,
    index: Option<lookup::Index>,
}

/// Reusable binary row, including the temporary hits before deduplication.
/// The frozen vocabulary fits i32, so we need only four bytes per hit.
#[derive(Default)]
pub(crate) struct BinaryRow {
    tokens: Tokens,
    columns: Vec<u32>,
}

impl BinaryRow {
    pub(crate) fn encode(&mut self, vocab: &BinaryVocabulary, text: &str) -> Result<&[u32]> {
        self.columns.clear();
        vocab
            .limits
            .visit(text, vocab.features, &mut self.tokens, |term| {
                if let Some(column) = vocab.column(term) {
                    self.columns.try_reserve(1)?;
                    self.columns.push(column as u32);
                }
                Ok(())
            })?;
        // Accumulation order is observable when weights nearly cancel.
        self.columns.sort_unstable();
        self.columns.dedup();
        Ok(&self.columns)
    }

    pub(crate) fn buffer_bytes(&self) -> usize {
        self.tokens.lower.capacity()
            + self.tokens.triple.capacity()
            + self.columns.capacity() * size_of::<u32>()
    }
}

impl BinaryVocabulary {
    /// Stream training documents once. Count a word at most once per document,
    /// retaining it when its count reaches `min_df` (at least one). Empty
    /// documents are valid. Empty input or no retained columns is an error.
    pub fn fit(
        documents: impl IntoIterator<Item = impl AsRef<str>>,
        min_df: usize,
        limits: VocabularyLimits,
    ) -> Result<Self> {
        Self::try_fit(documents.into_iter().map(Ok), min_df, limits)
    }

    /// Like [`Self::fit`], stopping at the first input error, e.g. from CSV.
    pub fn try_fit(
        documents: impl IntoIterator<Item = Result<impl AsRef<str>>>,
        min_df: usize,
        limits: VocabularyLimits,
    ) -> Result<Self> {
        TextFeatures::Words.try_fit(documents, min_df, limits)
    }
}

impl TextFeatures {
    /// Fit binary columns with a common minimum document frequency. Each
    /// word and each of its triples has its own independent count.
    pub fn fit(
        self,
        documents: impl IntoIterator<Item = impl AsRef<str>>,
        min_df: usize,
        limits: VocabularyLimits,
    ) -> Result<BinaryVocabulary> {
        self.try_fit(documents.into_iter().map(Ok), min_df, limits)
    }

    /// Fallible streaming variant of [`Self::fit`].
    pub fn try_fit(
        self,
        documents: impl IntoIterator<Item = Result<impl AsRef<str>>>,
        min_df: usize,
        limits: VocabularyLimits,
    ) -> Result<BinaryVocabulary> {
        limits.validate()?;
        ensure!(min_df > 0, "min_df must be positive");
        let mut counts = HashMap::<String, (usize, usize)>::new();
        let mut tokens = Tokens::default();
        let mut row = 0usize;
        for doc in documents {
            row = row
                .checked_add(1)
                .context("training document count overflow")?;
            let doc = doc.with_context(|| format!("reading training document {row}"))?;
            limits
                .visit(doc.as_ref(), self, &mut tokens, |word| {
                    if let Some((last, df)) = counts.get_mut(word) {
                        if *last != row {
                            *last = row;
                            *df += 1;
                        }
                    } else {
                        ensure!(
                            counts.len() < limits.max_terms,
                            "training vocabulary exceeds {} distinct terms",
                            limits.max_terms
                        );
                        counts.insert(word.to_owned(), (row, 1));
                    }
                    Ok(())
                })
                .with_context(|| format!("training document {row}"))?;
        }
        ensure!(row > 0, "expected at least one training document");
        let mut terms: Vec<_> = counts
            .into_iter()
            .filter_map(|(word, (_, df))| (df >= min_df).then_some(word))
            .collect();
        ensure!(!terms.is_empty(), "no terms meet min_df={min_df}");
        terms.sort_unstable();
        BinaryVocabulary::from_terms(terms, limits)
    }
}

fn valid_triple(s: &str) -> bool {
    let mut it = s.chars();
    matches!(
        (it.next(), it.next(), it.next(), it.next()),
        (Some(a), Some(b), Some(c), None)
            if (a == '^' || a.is_alphanumeric()) && b.is_alphanumeric()
            && (c == '$' || c.is_alphanumeric())
    )
}

impl BinaryVocabulary {
    /// Restore a nonempty list in its original column order. Reject invalid,
    /// duplicate or out-of-order terms rather than silently remapping columns.
    /// Retained `~` columns enable triple extraction. If no triples survived
    /// filtering, word lookup alone produces the same columns.
    pub fn from_terms(terms: Vec<String>, limits: VocabularyLimits) -> Result<Self> {
        let features = Self::validate_terms(&terms, limits)?;
        Ok(Self {
            index: lookup::Index::build(&terms),
            terms,
            limits,
            features,
        })
    }

    /// Inspecting a saved vocabulary needs the same checks but no search index.
    pub(crate) fn validate_terms(
        terms: &[String],
        limits: VocabularyLimits,
    ) -> Result<TextFeatures> {
        limits.validate()?;
        ensure!(!terms.is_empty(), "expected at least one vocabulary term");
        ensure!(
            terms.len() <= limits.max_terms,
            "vocabulary exceeds {} terms",
            limits.max_terms
        );
        ensure!(
            terms.len() <= i32::MAX as usize,
            "vocabulary exceeds CSR width"
        );
        let mut features = TextFeatures::Words;
        for (column, word) in terms.iter().enumerate() {
            limits
                .check_token(word)
                .with_context(|| format!("column {column}"))?;
            let valid = if let Some(triple) = word.strip_prefix('~') {
                features = TextFeatures::WordsAndTrigrams;
                valid_triple(triple)
            } else {
                !word.is_empty() && word.chars().all(char::is_alphanumeric)
            };
            // Avoid allocating a second string for every ASCII column. For
            // Unicode keep the same whole-string casing rule as extraction.
            let lowercase = if word.is_ascii() {
                !word.bytes().any(|b| b.is_ascii_uppercase())
            } else {
                word.to_lowercase() == *word
            };
            ensure!(valid && lowercase, "invalid text term at column {column}");
            ensure!(
                column == 0 || terms[column - 1] < *word,
                "expected strictly increasing terms at column {column}"
            );
        }
        Ok(features)
    }

    /// Borrow the frozen column names in matrix order.
    pub fn terms(&self) -> impl ExactSizeIterator<Item = &str> {
        self.terms.iter().map(String::as_str)
    }

    /// Consume the encoder, releasing its lookup table and returning the
    /// ordered names without copying them, e.g. for `Classifier::save`.
    pub fn into_terms(self) -> Vec<String> {
        self.terms
    }

    /// Logical bytes for fast column lookup, excluding names and allocator
    /// overhead. Either eight per retained column or zero for binary search.
    /// This table is rebuilt on load and is separate from the CSR budget.
    pub fn lookup_bytes(&self) -> usize {
        self.index.as_ref().map_or(0, lookup::Index::bytes)
    }

    /// Look up a normalized word or an encoded triple without tokenizing it.
    /// Hash matches are always checked against the complete term.
    pub fn column(&self, term: &str) -> Option<usize> {
        match &self.index {
            Some(index) => index.find(&self.terms, term),
            None => self.terms.binary_search_by(|s| s.as_str().cmp(term)).ok(),
        }
    }

    /// Stream one or more documents into CSR. Each known term contributes
    /// one `1.0` per row. Ignore unknown terms; preserve even all-zero rows.
    /// `max_csr_bytes` covers logical entries and offsets (see [`CsrBuilder`]),
    /// excluding spare capacity, vocabulary, input and one-document scratch.
    pub fn transform(
        &self,
        documents: impl IntoIterator<Item = impl AsRef<str>>,
        max_csr_bytes: usize,
    ) -> Result<CsrMatrix> {
        self.try_transform(documents.into_iter().map(Ok), max_csr_bytes)
    }

    /// Like [`Self::transform`], stopping at the first input error.
    pub fn try_transform(
        &self,
        documents: impl IntoIterator<Item = Result<impl AsRef<str>>>,
        max_csr_bytes: usize,
    ) -> Result<CsrMatrix> {
        let mut builder = CsrBuilder::new(self.terms.len(), max_csr_bytes)?;
        let mut encoded = BinaryRow::default();
        for doc in documents {
            let row = builder.rows() + 1;
            let doc = doc.with_context(|| format!("reading document {row}"))?;
            let columns = encoded
                .encode(self, doc.as_ref())
                .with_context(|| format!("encoding document {row}"))?;
            builder
                .push_row(columns.iter().map(|&column| (column as usize, 1.)))
                .with_context(|| {
                    format!("writing document {row} with {max_csr_bytes} CSR bytes")
                })?;
        }
        builder.finish()
    }
}

#[cfg(test)]
mod tests;
