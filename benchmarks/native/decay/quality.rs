//! Fit nothing to future purchases. Score all earlier shoppers before
//! separating buyers for relevance and the full cohort for exposure.
use super::{checksum, design::*};
use anyhow::{Result, ensure};
use flate2::{Compression, write::GzEncoder};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{BufWriter, Write},
    path::Path,
};
use tabrivet::{
    baskets::{PurchaseLog, Snapshot},
    matrix::{CsrBuilder, CsrMatrix},
    ranking::{report_discovery, report_shortlists, report_shortlists_by_query},
};

struct Window<'a> {
    past: Snapshot<'a>,
    graph: CsrMatrix,
    decay: CsrMatrix,
    scale: CsrMatrix,
    labels: CsrMatrix,
    identity: Value,
}

// Match the total decayed mass per shopper while retaining the relative
// frequencies of that shopper's purchases. Sum stored float32 values in f64.
fn rescale(history: &CsrMatrix, decay: &CsrMatrix) -> Result<CsrMatrix> {
    let mut out = CsrBuilder::new(history.shape().1, BUDGET)?;
    let total = |row: &[(u32, f32)]| row.iter().map(|e| f64::from(e.1)).sum::<f64>();
    for i in 0..history.shape().0 {
        let row = history.row(i)?;
        let ratio = total(decay.row(i)?) / total(row);
        out.push_row(
            row.iter()
                .map(|&(id, count)| (id as usize, (f64::from(count) * ratio) as f32)),
        )?;
    }
    out.finish()
}

impl<'a> Window<'a> {
    fn new(log: &'a PurchaseLog, start: u32) -> Result<Self> {
        let (past, decay) = log.before_with_decay(start, HALF_LIFE, BUDGET)?;
        let h = past.history();
        let scale = rescale(h, &decay)?;
        let graph = h.peer_votes(LINKS, BUDGET)?;
        let labels = log.labels_until(&past, start + 61)?;
        let identity = json!({
            "days":[start, start + 61], "history":h.summary(), "graph":graph.summary(),
            "affinity":decay.summary(), "labels":labels.summary(),
            "window_sha256":checksum::digest(h, Some((past.shoppers(), &labels)))?,
            "history_sha256":checksum::digest(h,None)?, "graph_sha256":checksum::digest(&graph,None)?,
            "decay_sha256":checksum::digest(&decay,None)?, "scale_sha256":checksum::digest(&scale,None)?,
        });
        Ok(Self {
            past,
            graph,
            decay,
            scale,
            labels,
            identity,
        })
    }

    fn bonuses(&self) -> [&CsrMatrix; 3] {
        [self.past.history(), &self.decay, &self.scale]
    }

    fn pool(&self, bonus: &CsrMatrix, w: f32) -> Result<CsrMatrix> {
        self.past
            .history()
            .mul_sparse_add_top_k(&self.graph, bonus, w, POOL, BUDGET)
    }
}

fn ranked_hash(lists: &[Vec<u32>]) -> String {
    let mut hash = Sha256::new();
    for row in lists {
        hash.update((row.len() as u32).to_le_bytes());
        for id in row {
            hash.update(id.to_le_bytes());
        }
    }
    hex::encode(hash.finalize())
}

pub(super) fn select(log: &PurchaseLog) -> Result<Value> {
    let mut windows = Vec::new();
    for start in [121, 182] {
        let w = Window::new(log, start)?;
        let mut grid = json!({});
        for (rule, bonus) in RULES.into_iter().zip(w.bonuses()) {
            let mut trials = Vec::new();
            for weight in GRID {
                let pool = w.pool(bonus, weight)?;
                let lists: Vec<_> = pool.ranked_columns().collect();
                let ranking = report_shortlists(&w.labels, &lists, &[10])?;
                trials.push(json!({
                    "weight":weight, "ndcg":ranking.at_k[0].ndcg,
                    "candidates_sha256":checksum::digest(&pool,None)?,
                    "ranked_sha256":ranked_hash(&lists),
                }));
            }
            grid[rule] = json!(trials);
        }
        let mut result = w.identity;
        result["grid"] = grid;
        windows.push(result);
    }
    Ok(json!(windows))
}

fn trace(w: &Window<'_>) -> Result<Vec<Query>> {
    let ids =
        |x: &CsrMatrix, i| -> Result<_> { Ok(x.row(i)?.iter().map(|e| e.0).collect::<Vec<_>>()) };
    w.past
        .shoppers()
        .iter()
        .enumerate()
        .map(|(i, &shopper)| {
            Ok(Query {
                shopper,
                gap: w.past.days_since_last_purchase(i)?,
                history: ids(w.past.history(), i)?,
                labels: ids(&w.labels, i)?,
                lists: std::array::from_fn(|_| List {
                    ids: Vec::new(),
                    scores: None,
                }),
            })
        })
        .collect()
}

pub(super) fn score(log: &PurchaseLog, weights: [f32; 3], output: Option<&Path>) -> Result<Value> {
    ensure!(weights.iter().all(|v| GRID.contains(v)), "unknown weight");
    let w = Window::new(log, if output.is_some() { 304 } else { 243 })?;
    let h = w.past.history();
    let mut rows = output.map(|_| trace(&w)).transpose()?;
    let mut results = json!({});
    let mut record = |idx: usize, lists: Vec<Vec<u32>>, scores: Option<&CsrMatrix>| -> Result<()> {
        let report = report_discovery(h, &w.labels, &lists, &[10, POOL])?;
        results[METHODS[idx]] = json!({
            "ranked_sha256":ranked_hash(&lists),
            "candidates_sha256":scores.map(|m|checksum::digest(m,None)).transpose()?,
            "report":report,
        });
        if let Some(rows) = &mut rows {
            let ranking = report_shortlists_by_query(&w.labels, &lists, &[10, POOL], |i, s| {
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
        Ok(())
    };
    for (i, (bonus, weight)) in w.bonuses().into_iter().zip(weights).enumerate() {
        let pool = w.pool(bonus, weight)?;
        record(i, pool.ranked_columns().collect(), Some(&pool))?;
    }
    let votes = w.pool(h, 0.)?;
    let fixed = w.pool(h, 1.)?;
    let history = h.top_k(POOL, BUDGET)?;
    for (i, pool) in [&votes, &fixed, &history].into_iter().enumerate() {
        record(i + 3, pool.ranked_columns().collect(), Some(pool))?;
    }
    let unseen = h.mul_sparse_top_k_excluding(&w.graph, h, POOL, BUDGET)?;
    record(
        6,
        fixed.interleave_ranked(&unseen, 3, POOL)?.collect(),
        None,
    )?;
    if let (Some(rows), Some(path)) = (rows, output) {
        let mut gz = GzEncoder::new(
            BufWriter::new(File::create_new(path)?),
            Compression::default(),
        );
        serde_json::to_writer(&mut gz, &rows)?;
        gz.finish()?.flush()?;
    }
    let mut result = w.identity;
    result["methods"] = results;
    result["weights"] = json!(weights);
    Ok(result)
}
