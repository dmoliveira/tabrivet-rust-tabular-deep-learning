//! V1: optional query IDFs, CSR offsets, document IDs, weights, then
//! UTF-8 terms prefixed by their byte lengths. All numbers little-endian.
use super::{Header, SearchIndex, SearchMethod, VocabularyLimits};
use crate::{features::tfidf_idf, matrix::CsrMatrix};
use anyhow::{Result, ensure};
use std::io::{Read, Write};

pub(super) fn write(index: &SearchIndex, out: &mut impl Write) -> Result<()> {
    for idf in &index.idfs {
        out.write_all(&idf.to_le_bytes())?;
    }
    let (offsets, postings) = index.postings.csr_parts();
    for &offset in offsets {
        out.write_all(&(offset as u32).to_le_bytes())?;
    }
    for (id, _) in postings {
        out.write_all(&id.to_le_bytes())?;
    }
    for (_, value) in postings {
        out.write_all(&value.to_le_bytes())?;
    }
    for term in index.terms() {
        out.write_all(&(term.len() as u16).to_le_bytes())?;
        out.write_all(term.as_bytes())?;
    }
    Ok(())
}

fn next<const N: usize>(input: &mut impl Read) -> std::io::Result<[u8; N]> {
    let mut bytes = [0; N];
    input.read_exact(&mut bytes)?;
    Ok(bytes)
}

fn valid_word(word: &str) -> bool {
    if word.is_ascii() {
        return word
            .bytes()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit());
    }
    // Tokenization precedes lowercasing. U+0130 expands to i + combining
    // dot, so splitting the saved term again would reject valid indexes.
    let mut after_i = false;
    word.chars().all(|c| {
        let valid = c.is_alphanumeric() || (after_i && c == '\u{307}');
        after_i = c == 'i';
        valid
    }) && word.to_lowercase() == word
}

pub(super) fn read(h: Header, bytes: usize, input: &mut impl Read) -> Result<SearchIndex> {
    let tfidf = h.method == SearchMethod::Tfidf;
    let mut idfs = Vec::new();
    if tfidf {
        idfs.try_reserve_exact(h.terms)?;
        for _ in 0..h.terms {
            idfs.push(f64::from_le_bytes(next(input)?));
        }
    }
    let mut offsets = Vec::with_capacity(h.terms + 1);
    for _ in 0..=h.terms {
        offsets.push(u32::from_le_bytes(next(input)?) as usize);
    }
    ensure!(
        offsets[0] == 0 && offsets[h.terms] == h.postings && offsets.is_sorted_by(|a, b| a < b),
        "invalid search posting offsets"
    );
    for (&idf, pair) in idfs.iter().zip(offsets.windows(2)) {
        let expected = tfidf_idf(h.documents, pair[1] - pair[0]);
        // Preserve the stored f64 across platforms with slightly different ln.
        ensure!(
            (idf - expected).abs() <= 4. * f64::EPSILON * expected,
            "invalid query IDF"
        );
    }
    let mut entries = Vec::new();
    entries.try_reserve_exact(h.postings)?;
    for _ in 0..h.postings {
        entries.push((u32::from_le_bytes(next(input)?), 0.));
    }
    for (_, weight) in &mut entries {
        *weight = f32::from_le_bytes(next(input)?);
        ensure!(
            *weight > 0. && (!tfidf || *weight <= 1.),
            "invalid search weight"
        );
    }
    let postings = CsrMatrix::from_csr_parts(h.documents, offsets, entries)?;
    let mut terms = Vec::with_capacity(h.terms);
    let mut remaining = h.term_bytes;
    let max = VocabularyLimits::default().max_token_bytes;
    for _ in 0..h.terms {
        let len = u16::from_le_bytes(next(input)?) as usize;
        ensure!(
            (1..=max.min(remaining)).contains(&len),
            "invalid search term length"
        );
        remaining -= len;
        let mut raw = vec![0; len];
        input.read_exact(&mut raw)?;
        let word = String::from_utf8(raw)?;
        ensure!(
            valid_word(&word) && terms.last().is_none_or(|prev| prev < &word),
            "invalid or unsorted search vocabulary"
        );
        terms.push(word);
    }
    ensure!(remaining == 0, "incomplete search vocabulary");
    Ok(SearchIndex {
        method: h.method,
        source: h.source,
        terms,
        idfs,
        postings,
        bytes,
    })
}
