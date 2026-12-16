use std::collections::HashMap;

use ::bm25::{EmbedderBuilder, Embedding, Scorer, TokenEmbedder, TokenEmbedding, Tokenizer};
use anyhow::{Result, ensure};

use crate::{Hit, K, terms, words};

struct Words;

impl Tokenizer for Words {
    fn tokenize(&self, text: &str) -> Vec<String> {
        words(text).collect()
    }
}

pub(crate) struct Engine {
    scorer: Scorer<u32, u64>,
}

impl Engine {
    pub(crate) fn build(catalog: &[String]) -> Result<Self> {
        let corpus: Vec<_> = catalog.iter().map(String::as_str).collect();
        let embedder =
            EmbedderBuilder::<u64, Words>::with_tokenizer_and_fit_to_corpus(Words, &corpus)
                .k1(1.2)
                .b(0.75)
                .build();
        let mut scorer = Scorer::new();
        for (id, title) in corpus.into_iter().enumerate() {
            scorer.upsert(&u32::try_from(id)?, embedder.embed(title));
        }
        Ok(Self { scorer })
    }

    pub(crate) fn search(&mut self, query: &str, out: &mut Vec<Hit>) -> Result<()> {
        out.clear();
        let embedding = Embedding(
            terms(query)
                .into_iter()
                .map(|term| TokenEmbedding {
                    index: u64::embed(&term),
                    value: 1.0,
                })
                .collect(),
        );
        let mut matches = self.scorer.matches(&embedding);
        // matches is score-ordered, but ties inherit arbitrary candidate order.
        for run in matches.chunk_by_mut(|a, b| a.score == b.score) {
            let score = run[0].score;
            if !score.is_finite() || score <= 0.0 {
                continue;
            }
            let remaining = K - out.len();
            if run.len() > remaining {
                // Partition the entire cutoff tie before sorting just its winners.
                run.select_nth_unstable_by_key(remaining, |hit| hit.id);
            }
            let count = remaining.min(run.len());
            let winners = &mut run[..count];
            winners.sort_unstable_by_key(|hit| hit.id);
            out.extend(winners.iter().map(|hit| (hit.id, hit.score)));
            if out.len() == K {
                break;
            }
        }
        Ok(())
    }

    pub(crate) fn diagnostics(
        &self,
        catalog: &[String],
        queries: &[String],
    ) -> Result<serde_json::Value> {
        fn check(vocabulary: &mut HashMap<u64, String>, word: String) -> Result<()> {
            let index = u64::embed(&word);
            if let Some(previous) = vocabulary.get(&index) {
                ensure!(
                    previous == &word,
                    "bm25 token collision: {previous:?} and {word:?}"
                );
            } else {
                vocabulary.insert(index, word);
            }
            Ok(())
        }

        let mut vocabulary = HashMap::new();
        let mut tokens = 0usize;
        for title in catalog {
            for word in words(title) {
                check(&mut vocabulary, word)?;
                tokens += 1;
            }
        }
        let document_terms = vocabulary.len();
        for query in queries {
            for term in terms(query) {
                check(&mut vocabulary, term)?;
            }
        }
        Ok(serde_json::json!({
            "terms": document_terms,
            "tokens": tokens,
            "union_terms": vocabulary.len(),
        }))
    }
}
