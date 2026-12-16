//! One process, one title-only catalog and one engine. See ../story-engines-protocol.md.
mod bm25;
mod tantivy;

use anyhow::{Context, Result, ensure};
use clap::{Parser, ValueEnum};
use serde::Serialize;
use serde_json::{Value, json};
use std::{
    fs::File,
    path::{Path, PathBuf},
    time::Instant,
};
use tabrivet::{
    ProcessMemory,
    text::{SearchIndex, SearchMethod},
};

const K: usize = 10;
type Hit = (u32, f32);

#[derive(Clone, Copy, Debug, ValueEnum, Serialize)]
#[serde(rename_all = "lowercase")]
enum Method {
    Tabrivet,
    Tantivy,
    Bm25,
}

#[derive(clap::Args)]
struct Inputs {
    engine: Method,
    catalog: PathBuf,
    queries: PathBuf,
    output: PathBuf,
}

#[derive(Parser)]
enum Job {
    /// Verify tokenization, scoring and ties before touching real titles.
    Check,
    /// Export all answers and check token counts without collecting costs.
    Quality(Inputs),
    /// Build a fresh index and export the fixed 256-query batch.
    Measure(Inputs),
}

fn words(text: &str) -> impl Iterator<Item = String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|word| !word.is_empty())
        .map(str::to_lowercase)
}

fn terms(text: &str) -> Vec<String> {
    let mut result: Vec<_> = words(text).collect();
    result.sort_unstable();
    result.dedup();
    result
}

fn titles(path: &Path) -> Result<Vec<String>> {
    let mut input = csv::Reader::from_path(path)?;
    ensure!(
        input.headers()?.iter().eq(["title"]),
        "expected a title column"
    );
    let rows = input.deserialize().collect::<csv::Result<Vec<String>>>()?;
    ensure!(!rows.is_empty(), "empty title file");
    Ok(rows)
}

type Search<'a> = dyn FnMut(&str, &mut Vec<Hit>) -> Result<()> + 'a;

// Construct a caller once per index. The timing and fixture paths consume
// exactly the same adapter; none of the engines sees relevance labels.
fn with_engine<T>(
    engine: Method,
    catalog: &[String],
    queries: &[String],
    inspect: bool,
    run: impl FnOnce(&mut Search<'_>) -> Result<T>,
) -> Result<(T, Option<Value>)> {
    match engine {
        Method::Tabrivet => {
            let index = SearchIndex::new(catalog, SearchMethod::default(), 64 << 20)?;
            let mut session = index.session();
            let value = run(&mut |text, out| {
                out.clear();
                out.extend_from_slice(session.search(text, K)?);
                Ok(())
            })?;
            let diagnostic = inspect.then(|| {
                json!({
                    "tokens": catalog.iter().map(|s| words(s).count()).sum::<usize>(),
                    "terms": index.terms().len(),
                    "index_bytes": index.storage_bytes(),
                    "postings": index.postings().summary().nonzero,
                })
            });
            Ok((value, diagnostic))
        }
        Method::Tantivy => {
            let mut index = tantivy::Engine::build(catalog)?;
            let value = run(&mut |text, out| index.search(text, out))?;
            let diagnostic = inspect
                .then(|| index.diagnostics(catalog, queries))
                .transpose()?;
            Ok((value, diagnostic))
        }
        Method::Bm25 => {
            let mut index = bm25::Engine::build(catalog)?;
            let value = run(&mut |text, out| index.search(text, out))?;
            let diagnostic = inspect
                .then(|| index.diagnostics(catalog, queries))
                .transpose()?;
            Ok((value, diagnostic))
        }
    }
}

fn export(inputs: Inputs, quality: bool) -> Result<Value> {
    let start = Instant::now();
    let catalog = titles(&inputs.catalog)?;
    let queries = titles(&inputs.queries)?;
    ensure!(quality || queries.len() == 256, "expected the timed subset");
    let (mut report, diagnostic) =
        with_engine(inputs.engine, &catalog, &queries, quality, |search| {
            let mut hits = Vec::with_capacity(K);
            let build = start.elapsed();
            let mut csv = csv::Writer::from_writer(File::create_new(&inputs.output)?);
            csv.write_record(["query_index", "rank", "index", "score"])?;
            let mut matches = 0usize;
            for (q, text) in queries.iter().enumerate() {
                search(text, &mut hits)?;
                for (rank, &(id, score)) in hits.iter().enumerate() {
                    csv.serialize((q, rank + 1, id, score))?;
                }
                matches += hits.len();
            }
            csv.flush()?;
            let operation = start.elapsed();
            let mut report = json!({
                "engine": inputs.engine, "documents": catalog.len(),
                "queries": queries.len(), "matches": matches
            });
            if !quality {
                report["build_ns"] = json!(build.as_nanos());
                report["query_export_ns"] = json!((operation - build).as_nanos());
            }
            Ok(report)
        })?;
    if let Some(details) = diagnostic {
        report["diagnostics"] = details;
    } else {
        report["peak_rss_bytes"] = json!(ProcessMemory::capture().peak_rss_bytes);
    }
    Ok(report)
}

fn check(engine: Method) -> Result<()> {
    let mut catalog = vec![String::new(), "CAFÉ—Café".into(), "café tea".into()];
    catalog.extend((0..13).map(|_| "Straße,東京".to_owned()));
    let queries = [
        "",
        "unknown",
        "CAFÉ",
        "café café!",
        "東京",
        "straße",
        "tea",
        "tea 東京",
        "東京 unknown TEA",
    ];
    let queries = queries.map(String::from);
    let (rows, stats) = with_engine(engine, &catalog, &queries, true, |search| {
        let mut hits = vec![];
        queries
            .iter()
            .map(|q| {
                search(q, &mut hits)?;
                Ok(hits.clone())
            })
            .collect::<Result<Vec<_>>>()
    })?;
    let stats = stats.context("missing token counts")?;
    ensure!(
        stats["tokens"] == 30 && stats["terms"] == 4,
        "different words"
    );
    ensure!(rows[0].is_empty() && rows[1].is_empty(), "unmatched query");
    let ids = |i: usize| rows[i].iter().map(|p| p.0).collect::<Vec<_>>();
    ensure!(
        ids(2) == [1, 2] && rows[2][0].1 > rows[2][1].1,
        "term frequency"
    );
    ensure!(rows[2] == rows[3] && ids(6) == [2], "query terms");
    for i in [4, 5] {
        ensure!(
            ids(i).into_iter().eq(3..13) && rows[i].iter().all(|p| p.1 > 0. && p.1 == rows[i][0].1),
            "incorrect top-ten tie"
        );
    }
    ensure!(
        ids(7).into_iter().eq(2..12) && rows[7] == rows[8],
        "different union, unknown word or cutoff tie"
    );
    Ok(())
}

fn main() -> Result<()> {
    let report = match Job::parse() {
        Job::Check => {
            for engine in Method::value_variants() {
                check(*engine).with_context(|| format!("{engine:?} fixture"))?;
            }
            json!({"checked": Method::value_variants()})
        }
        Job::Quality(inputs) => export(inputs, true)?,
        Job::Measure(inputs) => export(inputs, false)?,
    };
    println!("{report}");
    Ok(())
}

#[test]
fn distinct_terms_add_even_when_one_is_repeated() -> Result<()> {
    let catalog = ["harbor ferry", "harbor market", "winter ferry"].map(String::from);
    let queries = ["Harbor", "Ferry", "ferry HARBOR harbor"].map(String::from);
    for &engine in Method::value_variants() {
        with_engine(engine, &catalog, &queries, false, |search| {
            let mut hits = vec![];
            let mut first = |q: &str| -> Result<f32> {
                search(q, &mut hits)?;
                ensure!(hits.first().map(|p| p.0) == Some(0), "wrong winner");
                Ok(hits[0].1)
            };
            let sum = first(&queries[0])? + first(&queries[1])?;
            assert_eq!(first(&queries[2])?, sum, "{engine:?}");
            Ok(())
        })?;
    }
    Ok(())
}
