//! Keep the buyer, exposure and discovery denominators identical across
//! purchase studies. Validation can skip the individual shopper records.
use super::{checksum, purchase_trace::*};
use anyhow::{Result, ensure};
use flate2::{Compression, write::GzEncoder};
use serde::Serialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{BufWriter, Write},
    path::Path,
};
use tabrivet::{
    baskets::Snapshot,
    matrix::CsrMatrix,
    ranking::{report_discovery, report_shortlists_by_query},
};

pub fn ranked_hash(lists: &[Vec<u32>]) -> String {
    let mut hash = Sha256::new();
    for row in lists {
        hash.update((row.len() as u32).to_le_bytes());
        for id in row {
            hash.update(id.to_le_bytes());
        }
    }
    hex::encode(hash.finalize())
}

/// `rows` maps query rows to the complete pre-cutoff snapshot. Labels
/// have already been restricted to the query cohort.
pub fn trace<const N: usize>(
    past: &Snapshot<'_>,
    rows: impl IntoIterator<Item = usize>,
    labels: &CsrMatrix,
) -> Result<Vec<Query<N>>> {
    let ids =
        |x: &CsrMatrix, i| -> Result<_> { Ok(x.row(i)?.iter().map(|e| e.0).collect::<Vec<_>>()) };
    rows.into_iter()
        .enumerate()
        .map(|(i, original)| {
            Ok(Query {
                shopper: past.shoppers()[original],
                gap: past.days_since_last_purchase(original)?,
                history: ids(past.history(), original)?,
                labels: ids(labels, i)?,
                lists: std::array::from_fn(|_| List::default()),
            })
        })
        .collect()
}

pub fn record<const N: usize>(
    history: &CsrMatrix,
    labels: &CsrMatrix,
    lists: Vec<Vec<u32>>,
    scores: Option<&CsrMatrix>,
    trace: Option<&mut [Query<N>]>,
    idx: usize,
) -> Result<Value> {
    let report = report_discovery(history, labels, &lists, &[10, POOL])?;
    let result = json!({
        "ranked_sha256":ranked_hash(&lists),
        "candidates_sha256":scores.map(|m| checksum::digest(m, None)).transpose()?,
        "report":report,
    });
    if let Some(rows) = trace {
        ensure!(
            rows.len() == lists.len() && idx < N,
            "invalid trace dimensions"
        );
        let ranking = report_shortlists_by_query(labels, &lists, &[10, POOL], |i, s| {
            let metrics = rows[i].lists[idx].scores.get_or_insert([0.; 2]);
            if s.k == 10 {
                metrics[0] = s.ndcg;
            } else {
                metrics[1] = s.recall;
            }
        })?;
        ensure!(ranking == report.recommendations.ranking);
        for (row, ids) in rows.iter_mut().zip(lists) {
            row.lists[idx].ids = ids;
        }
    }
    Ok(result)
}

pub fn write(path: &Path, rows: &impl Serialize) -> Result<()> {
    let mut gz = GzEncoder::new(
        BufWriter::new(File::create_new(path)?),
        Compression::default(),
    );
    serde_json::to_writer(&mut gz, rows)?;
    gz.finish()?.flush()?;
    Ok(())
}
