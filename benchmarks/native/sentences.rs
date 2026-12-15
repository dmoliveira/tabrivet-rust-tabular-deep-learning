//! Encode the same sentences twice. The group key always uses whole words
//! before document-frequency filtering, independent of the representation.
use super::{BUDGET, Task, save_terms, vocabulary, write_matrix};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    fs::{self, File},
    io::Write,
    path::Path,
};
use tabrivet::features::{TextFeatures, VocabularyLimits};

pub fn encode(root: &Path, encoding: &str, split: &str) -> Result<Value> {
    let data = root.join(encoding);
    let path = root.join("sentences").join(format!("{split}.csv"));
    let mut reader = csv::Reader::from_path(&path)?;
    ensure!(reader.headers()?.iter().eq(["domain", "label", "text"]));
    let vocab = if split == "train" {
        fs::create_dir(&data)?;
        let mode = match encoding {
            "words" => TextFeatures::Words,
            "triples" => TextFeatures::WordsAndTrigrams,
            _ => anyhow::bail!("unknown encoding"),
        };
        let docs = reader.records().map(|r| Ok(r?[2].to_owned()));
        let v = mode.try_fit(docs, 2, VocabularyLimits::default())?;
        save_terms(&data, &v)?;
        reader = csv::Reader::from_path(&path)?;
        v
    } else {
        vocabulary(Task::Sentiment, &data)?
    };
    ensure!(vocab.terms().any(|t| t.starts_with('~')) == (encoding == "triples"));
    let mut labels = Vec::new();
    let mut groups = Vec::new();
    let mut bags = HashMap::new();
    let mut tokens = 0usize;
    let mut known = 0usize;
    let mut no_words = 0usize;
    let texts = reader.records().map(|r| -> Result<_> {
        let row = r?;
        let label = Task::Sentiment
            .labels()
            .iter()
            .position(|&name| name == &row[1])
            .context("invalid label")?;
        labels.push(label as u8);
        let lower = row[2].to_lowercase();
        let mut words = lower
            .split(|c: char| !c.is_alphanumeric())
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>();
        let hits = words.iter().filter(|w| vocab.column(w).is_some()).count();
        tokens += words.len();
        known += hits;
        no_words += usize::from(hits == 0);
        words.sort_unstable();
        words.dedup();
        let next = u16::try_from(bags.len())?;
        groups.extend_from_slice(&bags.entry(words.join(" ")).or_insert(next).to_le_bytes());
        Ok(row[2].to_owned())
    });
    let x = vocab.try_transform(texts, BUDGET)?;
    File::create_new(data.join(format!("{split}.labels")))?.write_all(&labels)?;
    File::create_new(data.join(format!("{split}.groups")))?.write_all(&groups)?;
    let active = write_matrix(&data, split, &x)?;
    Ok(
        json!({"matrix":x.summary(), "active_histogram":active, "tokens":tokens,
        "known_tokens":known, "without_words":no_words, "bags":bags.len()}),
    )
}
