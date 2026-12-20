//! One-shot and persistent lexical search share settings and CSV semantics.
use crate::{index_limit, print_measured};
use anyhow::{Result, ensure};
use clap::{Args, Subcommand};
use serde_json::to_value;
use std::{path::PathBuf, time::Instant};
use tabrivet::{
    features::Bm25Params,
    text::{SearchIndex, SearchMethod, SearchOptions},
};

#[derive(Args)]
pub(crate) struct Catalog {
    /// Catalog CSV in tie-breaking order.
    #[arg(value_parser = crate::input_path())]
    catalog: PathBuf,
    /// Text column in the catalog and any query CSV.
    #[arg(long, default_value = "text")]
    text: String,
    #[arg(long, default_value = "bm25", value_parser = ["bm25", "tfidf"])]
    method: String,
    /// BM25 term saturation (default: 1.2).
    #[arg(long)]
    k1: Option<f64>,
    /// BM25 length normalization (default: 0.75).
    #[arg(long)]
    b: Option<f64>,
    /// Logical size limit for vocabulary and postings.
    #[arg(long, default_value_t = 64)]
    max_index_mib: usize,
}

impl Catalog {
    fn method(&self) -> Result<SearchMethod> {
        if self.method == "bm25" {
            let defaults = Bm25Params::default();
            Ok(SearchMethod::Bm25 {
                k1: self.k1.unwrap_or(defaults.k1),
                b: self.b.unwrap_or(defaults.b),
            })
        } else {
            ensure!(
                self.k1.is_none() && self.b.is_none(),
                "--k1 and --b require BM25"
            );
            Ok(SearchMethod::Tfidf)
        }
    }
}

#[derive(Args)]
pub(crate) struct Saved {
    /// SafeTensors index created with `text index`.
    index: PathBuf,
    /// Logical vocabulary and postings limit in MiB (hard cap 256).
    #[arg(long, default_value_t = 64)]
    max_index_mib: usize,
}

#[derive(Args)]
pub(crate) struct Results {
    /// Limit matches to a CSV with one column, index (sorted unique zero-based IDs).
    #[arg(long, value_parser = crate::input_path())]
    within: Option<PathBuf>,
    /// Maximum positive matches per query (1–65,536).
    #[arg(long, default_value_t = 10)]
    top_k: usize,
    /// New CSV of zero-based row indices, ranks and scores.
    #[arg(long, short)]
    output: PathBuf,
}

#[derive(Subcommand)]
pub(crate) enum Action {
    /// Search an unlabeled catalog with BM25 or TF-IDF. No model required.
    Search {
        #[command(flatten)]
        input: Catalog,
        /// Query CSV. Omit to find other rows for each catalog entry.
        #[arg(long, value_parser = crate::input_path())]
        query: Option<PathBuf>,
        #[command(flatten)]
        results: Results,
    },
    /// Build a reusable BM25 or TF-IDF index from a catalog CSV.
    Index {
        #[command(flatten)]
        input: Catalog,
        /// New SafeTensors file, including vocabulary and posting weights.
        #[arg(long, short)]
        output: PathBuf,
    },
    /// Verify and search a saved index without reading the catalog again.
    Query {
        #[command(flatten)]
        saved: Saved,
        /// Separate query CSV. Self-matches are eligible.
        #[arg(value_parser = crate::input_path())]
        queries: PathBuf,
        /// Query column. Defaults to the saved catalog column, or `text`.
        #[arg(long)]
        text: Option<String>,
        #[command(flatten)]
        results: Results,
    },
    /// Load and verify a saved index, reporting source, sizes and content SHA-256.
    InspectIndex(Saved),
}

impl Action {
    pub(super) fn run(self, start: Instant) -> Result<()> {
        // Validate output paths for JSON before publishing any files.
        let report = match self {
            Self::Search {
                input,
                query,
                results,
            } => {
                let name = to_value(&results.output)?;
                let options = SearchOptions {
                    method: input.method()?,
                    k: results.top_k,
                    max_index_bytes: index_limit(input.max_index_mib)?,
                };
                let mut report = to_value(options.search_csv_filtered(
                    &input.catalog,
                    query.as_deref(),
                    &input.text,
                    results.within.as_deref(),
                    &results.output,
                )?)?;
                report["output"] = name;
                report
            }
            Self::Index { input, output } => {
                let name = to_value(&output)?;
                let index = SearchIndex::from_csv(
                    &input.catalog,
                    &input.text,
                    input.method()?,
                    index_limit(input.max_index_mib)?,
                )?;
                let mut report = to_value(index.save(&output)?)?;
                report["output"] = name;
                report
            }
            Self::Query {
                saved,
                queries,
                text,
                results,
            } => {
                let name = to_value(&results.output)?;
                let (index, info) =
                    SearchIndex::load_with_info(&saved.index, index_limit(saved.max_index_mib)?)?;
                let text = text
                    .as_deref()
                    .or_else(|| index.source().map(|s| s.text.as_str()))
                    .unwrap_or("text");
                let export = index.search_csv_filtered(
                    &queries,
                    text,
                    results.within.as_deref(),
                    results.top_k,
                    &results.output,
                )?;
                #[derive(serde::Serialize)]
                struct Query<'a> {
                    #[serde(flatten)]
                    index: tabrivet::text::SearchIndexInfo,
                    #[serde(flatten)]
                    export: tabrivet::text::SearchExport,
                    query_text: &'a str,
                    output: serde_json::Value,
                }
                to_value(Query {
                    index: info,
                    export,
                    query_text: text,
                    output: name,
                })?
            }
            Self::InspectIndex(saved) => to_value(
                SearchIndex::load_with_info(&saved.index, index_limit(saved.max_index_mib)?)?.1,
            )?,
        };
        print_measured(report, start)
    }
}
