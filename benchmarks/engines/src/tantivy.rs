use std::collections::HashSet;

use ::tantivy::{
    Executor, Index, IndexSettings, ReloadPolicy, Searcher, TantivyDocument, Term,
    collector::TopDocs,
    directory::RamDirectory,
    fieldnorm::FieldNormReader,
    query::BooleanQuery,
    schema::{Field, IndexRecordOption, Schema, TextFieldIndexing, TextOptions},
    tokenizer::MAX_TOKEN_LEN,
};
use anyhow::{Result, ensure};

use crate::{Hit, K, terms, words};

pub(crate) struct Engine {
    directory: RamDirectory,
    searcher: Searcher,
    title: Field,
}

fn check_word(word: &str) -> Result<()> {
    ensure!(
        word.len() <= MAX_TOKEN_LEN,
        "normalized word exceeds Tantivy's {MAX_TOKEN_LEN}-byte limit: {} bytes",
        word.len()
    );
    Ok(())
}

impl Engine {
    pub(crate) fn build(catalog: &[String]) -> Result<Self> {
        let indexing = TextFieldIndexing::default()
            .set_tokenizer("raw")
            .set_index_option(IndexRecordOption::WithFreqs)
            .set_fieldnorms(true);
        let mut schema = Schema::builder();
        let title = schema.add_text_field(
            "title",
            TextOptions::default().set_indexing_options(indexing),
        );
        let directory = RamDirectory::create();
        let mut writer = Index::builder()
            .schema(schema.build())
            .settings(IndexSettings {
                docstore_compress_dedicated_thread: false,
                ..IndexSettings::default()
            })
            .single_segment_index_writer::<TantivyDocument>(directory.clone(), 64 << 20)?;

        for text in catalog {
            let mut doc = TantivyDocument::default();
            for word in words(text) {
                check_word(&word)?;
                doc.add_text(title, word);
            }
            writer.add_document(doc)?;
        }

        let mut index = writer.finalize()?;
        index.set_executor(Executor::single_thread());
        let reader = index
            .reader_builder()
            .reload_policy(ReloadPolicy::Manual)
            .try_into()?;
        let searcher = reader.searcher();
        ensure!(
            searcher.segment_readers().len() == 1,
            "expected one Tantivy segment"
        );
        let segment = searcher.segment_reader(0);
        ensure!(
            segment.max_doc() as usize == catalog.len()
                && segment.num_docs() as usize == catalog.len(),
            "Tantivy document count differs from catalog"
        );
        Ok(Self {
            directory,
            searcher,
            title,
        })
    }

    pub(crate) fn search(&mut self, query: &str, out: &mut Vec<Hit>) -> Result<()> {
        out.clear();
        let words = terms(query);
        if words.is_empty() {
            return Ok(());
        }
        let mut clauses = Vec::with_capacity(words.len());
        for word in words {
            check_word(&word)?;
            clauses.push(Term::from_field_text(self.title, &word));
        }
        let query = BooleanQuery::new_multiterms_query(clauses);
        // In the sole unsorted segment, TopDocs breaks score ties by catalog ID.
        let collector = TopDocs::with_limit(K).order_by_score();
        for (score, address) in self.searcher.search(&query, &collector)? {
            if score.is_finite() && score > 0.0 {
                out.push((address.doc_id, score));
            }
        }
        Ok(())
    }

    pub(crate) fn diagnostics(
        &self,
        catalog: &[String],
        queries: &[String],
    ) -> Result<serde_json::Value> {
        let segment = self.searcher.segment_reader(0);
        let inverted = segment.inverted_index(self.title)?;
        let norms = segment.get_fieldnorms_reader(self.title)?;
        ensure!(
            norms.num_docs() == segment.max_doc() && norms.num_docs() as usize == catalog.len(),
            "Tantivy fieldnorm count differs from catalog"
        );
        let mut vocabulary = HashSet::new();
        let mut tokens = 0_u64;
        let mut rounded_lengths = 0_usize;
        for (id, text) in (0_u32..).zip(catalog) {
            let mut length = 0_u32;
            for word in words(text) {
                check_word(&word)?;
                vocabulary.insert(word);
                length += 1;
            }
            tokens += u64::from(length);
            ensure!(
                norms.fieldnorm_id(id) == FieldNormReader::fieldnorm_to_id(length),
                "unexpected Tantivy fieldnorm for catalog ID {id}"
            );
            if norms.fieldnorm(id) != length {
                rounded_lengths += 1;
            }
        }
        ensure!(
            inverted.total_num_tokens() == tokens,
            "Tantivy token count differs from catalog"
        );
        ensure!(
            inverted.terms().num_terms() == vocabulary.len(),
            "Tantivy vocabulary size differs from catalog"
        );
        for query in queries {
            for word in words(query) {
                check_word(&word)?;
            }
        }
        Ok(serde_json::json!({
            "terms": vocabulary.len(),
            "tokens": tokens,
            "rounded_lengths": rounded_lengths,
            "directory_bytes": self.directory.total_mem_usage(),
        }))
    }
}
