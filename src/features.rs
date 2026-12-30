//! Count ordered events in a [`History`], track strictly earlier observations
//! with [`PriorEvents`], predict the next event with a
//! [`SuffixModel`], learn unordered [`Associations`], summarize a sensor
//! window with [`SignalStats`] or fit text features on a reference collection
//! and reuse them on new rows. Choose [`BinaryVocabulary`] for presence
//! indicators or [`Tfidf`] for length-normalized weighted counts.
//! [`GapWindows`] carries only contiguous valid events across chunk boundaries.
//! [`CsrFrequencyFilter`] fits sparse count columns on training rows only.
//!
//! ```
//! use tabrivet::features::Tfidf;
//! let encoder = Tfidf::fit(["green cup", "blue cup"], 256)?;
//! let x = encoder.transform(["CUP", "brand new"])?;
//! assert_eq!(x.shape(), (2, 3));
//! assert_eq!(x.row(0)?, [(1, 1.)]); // blue, cup, green
//! assert!(x.row(1)?.is_empty()); // no reference words
//! # Ok::<(), anyhow::Error>(())
//! ```

mod associations;
mod bm25;
mod csr_frequency;
mod history;
mod prior;
mod signal;
mod suffix;
mod transitions;
mod vocabulary;
mod windows;
use crate::matrix::CsrMatrix;
use anyhow::{Result, ensure};
pub use associations::{Association, AssociationSummary, Associations};
pub use bm25::Bm25Params;
pub use csr_frequency::{CsrCountWeight, CsrFrequencyFilter};
pub use history::History;
pub use prior::{PriorEvents, PriorSummary};
pub use signal::SignalStats;
use std::collections::BTreeMap;
pub(crate) use suffix::MAX_ORDER;
pub use suffix::{SuffixBuilder, SuffixMatch, SuffixModel, SuffixSource};
pub use transitions::Transitions;
pub(crate) use vocabulary::{BinaryRow, lowercase};
pub use vocabulary::{BinaryVocabulary, TextFeatures, VocabularyLimits};
pub use windows::{GapWindow, GapWindowEnds, GapWindows, gap_window_ends};

/// A bounded, deterministic term frequency × inverse document frequency encoder.
/// Split on non-alphanumeric characters and lowercase each Unicode word.
/// No language-specific stemming, stop lists or Unicode normalization.
#[derive(Clone, Debug)]
pub struct Tfidf {
    terms: BTreeMap<String, (usize, f64)>,
}

pub(crate) fn word_parts(text: &str) -> impl Iterator<Item = &str> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|word| !word.is_empty())
}

fn words(text: &str) -> impl Iterator<Item = String> + '_ {
    word_parts(text).map(str::to_lowercase)
}

pub(crate) fn tfidf_idf(n: usize, frequency: usize) -> f64 {
    1. + ((n as f64 + 1.) / (frequency as f64 + 1.)).ln()
}

impl Tfidf {
    /// Learn columns in lexical order. Fail rather than silently truncate the
    /// vocabulary at `max_terms` or drop a term over 256 UTF-8 bytes.
    pub fn fit(
        documents: impl IntoIterator<Item = impl AsRef<str>>,
        max_terms: usize,
    ) -> Result<Self> {
        let mut counts = BTreeMap::<String, (usize, usize)>::new();
        let mut n = 0;
        for doc in documents {
            n += 1;
            for word in words(doc.as_ref()) {
                ensure!(word.len() <= 256, "term exceeds 256 bytes");
                let (last, frequency) = counts.entry(word).or_default();
                if *last != n {
                    *last = n;
                    *frequency += 1;
                }
                ensure!(
                    counts.len() <= max_terms,
                    "vocabulary exceeds {max_terms} terms"
                );
            }
        }
        ensure!(!counts.is_empty(), "no words in reference collection");
        let terms = counts
            .into_iter()
            .enumerate()
            .map(|(i, (word, (_, frequency)))| {
                let idf = tfidf_idf(n, frequency);
                (word, (i, idf))
            })
            .collect();
        Ok(Self { terms })
    }

    /// Column names in matrix order.
    pub fn terms(&self) -> impl ExactSizeIterator<Item = &str> {
        self.terms.keys().map(String::as_str)
    }

    /// Count occurrences and multiply by `1 + ln((1 + documents)/(1 + document frequency))`.
    /// Normalize each row to unit L2 length. Unknown words are ignored; a
    /// document without known words keeps its position as an all-zero row.
    pub fn transform(
        &self,
        documents: impl IntoIterator<Item = impl AsRef<str>>,
    ) -> Result<CsrMatrix> {
        let rows = documents.into_iter().map(|doc| {
            let mut weights = BTreeMap::<usize, f64>::new();
            for word in words(doc.as_ref()) {
                if let Some(&(column, idf)) = self.terms.get(&word) {
                    *weights.entry(column).or_default() += idf;
                }
            }
            let norm = weights.values().map(|w| w * w).sum::<f64>().sqrt();
            weights
                .into_iter()
                .map(move |(col, weight)| (col, (weight / norm) as f32))
        });
        CsrMatrix::from_sorted_rows(self.terms.len(), rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn history_matches_independent_counts_at_every_cutoff() -> Result<()> {
        assert!(History::from_events(&[]).is_err());
        let mut events = (0..=255).collect::<Vec<u8>>();
        events.extend([0, 63, 63, 64, 191, 255, 255, 255]);
        for len in 1..=events.len() {
            let prefix = &events[..len];
            let h = History::from_events(prefix)?;
            let runs = prefix.chunk_by(|a, b| a == b).collect::<Vec<_>>();
            let last = prefix.last().unwrap();
            assert_eq!(h.distinct, len.min(256));
            assert_eq!(h.switches, runs.len() - 1);
            assert_eq!(h.streak, runs.last().unwrap().len());
            assert_eq!(h.last_count, prefix.iter().filter(|&x| x == last).count());
        }
        Ok(())
    }

    #[test]
    fn text_encoding_freezes_vocabulary_and_counts_each_document_once() -> Result<()> {
        let tf = Tfidf::fit(["Thé tea tea", "THÉ"], 2)?;
        assert_eq!(tf.terms().collect::<Vec<_>>(), ["tea", "thé"]);
        let x = tf.transform(["tea, TEA + thé", "unseen", "", "Thé"])?;
        let ratio = x.get(0, 0)? / x.get(0, 1)?;
        assert!((ratio - 2. * (1. + 1.5_f32.ln())).abs() < 1e-6);
        assert!(x.row(1)?.is_empty() && x.row(2)?.is_empty());
        assert_eq!(x.row(3)?, [(1, 1.)]);
        assert!(Tfidf::fit(["a b c"], 2).is_err());
        assert!(Tfidf::fit(["---"], 2).is_err());
        Ok(())
    }
}
