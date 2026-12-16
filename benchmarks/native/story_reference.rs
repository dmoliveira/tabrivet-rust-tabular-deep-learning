//! Untimed reference. Use the original matrix path, with no SearchIndex
//! or sparse search session. Emit the same wire format as `text search`.
use anyhow::{Context, Result, ensure};
use serde_json::json;
use std::{env, fs::File, path::Path};
use tabrivet::features::Tfidf;

fn titles(path: &Path) -> Result<Vec<String>> {
    let mut input = csv::Reader::from_path(path)?;
    ensure!(input.headers()?.iter().eq(["title"]));
    Ok(input.deserialize().collect::<csv::Result<_>>()?)
}

fn main() -> Result<()> {
    let path = env::args_os().nth(1).context("expected split directory")?;
    let path = Path::new(&path);
    let catalog = titles(&path.join("catalog.csv"))?;
    let queries = titles(&path.join("queries.csv"))?;
    let tf = Tfidf::fit(&catalog, 100_000)?;
    let index = tf.transform(&catalog)?.transpose()?;
    let results = tf
        .transform(&queries)?
        .mul_sparse_top_k(&index, 10, 64 << 20)?;
    let mut output = csv::Writer::from_writer(File::create_new(path.join("reference.csv"))?);
    output.write_record(["query_index", "rank", "index", "score"])?;
    for (q, ids) in results.ranked_columns().enumerate() {
        for (rank, id) in ids.into_iter().enumerate() {
            output.serialize((q, rank + 1, id, results.get(q, id as usize)?))?;
        }
    }
    output.flush()?;
    println!(
        "{}",
        json!({
            "terms":tf.terms().len(), "term_bytes":tf.terms().map(str::len).sum::<usize>(),
            "postings":index.summary().nonzero, "word_bytes":size_of::<usize>(),
        })
    );
    Ok(())
}
