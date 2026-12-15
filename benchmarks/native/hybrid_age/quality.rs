//! Validate the fused index against four independently materialized lists:
//! text and shared-buyer results, each using counts and decayed weights.
use super::*;
use anyhow::ensure;
use std::path::Path;

struct Sources {
    text: CsrMatrix,
    buyers: CsrMatrix,
}

impl Sources {
    fn new(
        query: &CsrMatrix,
        text: &CsrMatrix,
        inverted: &CsrMatrix,
        graph: &CsrMatrix,
    ) -> Result<Self> {
        let mut profile = query.mul_sparse(text, BUDGET)?;
        profile.normalize_rows();
        Ok(Self {
            text: profile.mul_sparse_top_k(inverted, POOL, BUDGET)?,
            buyers: query.mul_sparse_top_k(graph, POOL, BUDGET)?,
        })
    }

    fn hashes(&self) -> Result<Value> {
        Ok(json!({
            "text": checksum::digest(&self.text,None)?,
            "buyers": checksum::digest(&self.buyers,None)?,
        }))
    }
}

pub(super) fn score(
    log: &PurchaseLog,
    text: &CsrMatrix,
    cohort: Cohort,
    day: u32,
    output: Option<&Path>,
) -> Result<Value> {
    let (past, affinity) = log.before_with_decay(day, HALF_LIFE, BUDGET)?;
    for i in 0..past.shoppers().len() {
        let ids = |e: &(u32, f32)| e.0;
        ensure!(
            past.history()
                .row(i)?
                .iter()
                .map(ids)
                .eq(affinity.row(i)?.iter().map(ids)),
            "different affinity support in row {i}"
        );
    }
    let p = Partition::new(&past, Some(affinity), cohort)?;
    let a = p.recent.as_ref().context("missing affinity")?;
    let graph = p.reference.presence_neighbors(LINKS, 1, BUDGET)?;
    let mut w = p.identity(text, &graph)?;
    let inverted = text.transpose()?;
    let count = Sources::new(&p.history, text, &inverted, &graph)?;
    let recent = Sources::new(a, text, &inverted, &graph)?;
    w["sources"] = json!({"count":count.hashes()?, "decay":recent.hashes()?});
    w["graph"] = json!(graph.summary());
    let index = HybridIndex::new(text.clone(), graph, BUDGET)?;

    let labels = log.labels_until(&past, day + HORIZON)?;
    w["window_sha256"] = json!(checksum::digest(
        past.history(),
        Some((past.shoppers(), &labels))
    )?);
    let labels = if cohort == Cohort::All {
        labels
    } else {
        labels.select_rows(&p.rows, BUDGET)?
    };
    let ids = p
        .rows
        .iter()
        .map(|&i| past.shoppers()[i])
        .collect::<Vec<_>>();
    w["queries_sha256"] = json!(checksum::digest(&p.history, Some((&ids, &labels)))?);
    w["days"] = json!([day, day + HORIZON]);
    w["cohort"] = json!(cohort.name());
    w["text"] = json!(text.summary());
    w["reference"] = json!(p.reference.summary());
    w["history"] = json!(p.history.summary());
    w["affinity"] = json!(a.summary());
    w["labels"] = json!(labels.summary());
    w["index_bytes"] = json!(index.sparse_bytes());
    let mut rows = output
        .map(|_| purchase_quality::trace::<{ RULES.len() }>(&past, p.rows.iter().copied(), &labels))
        .transpose()?;
    for (i, rule) in RULES.into_iter().enumerate() {
        let pool = index.search_with(p.query(rule)?, POOL, BUDGET)?;
        let (x, z) = match rule {
            Rule::Count => (&count.text, &count.buyers),
            Rule::Both => (&recent.text, &recent.buyers),
            Rule::Text => (&recent.text, &count.buyers),
            Rule::Buyers => (&count.text, &recent.buyers),
        };
        let expected = CsrMatrix::fuse_ranks(&[(x, 1.), (z, 1.)], POOL, CONSTANT, BUDGET)?;
        ensure!(
            pool == expected,
            "changed {} scores or membership",
            rule.name()
        );
        if matches!(rule, Rule::Count | Rule::Both) {
            let shared = if rule == Rule::Count { &p.history } else { a };
            ensure!(
                pool == index.search(shared, POOL, BUDGET)?,
                "single-input mismatch"
            );
        }
        w["methods"][rule.name()] = purchase_quality::record(
            &p.history,
            &labels,
            pool.ranked_columns().collect(),
            Some(&pool),
            rows.as_deref_mut(),
            i,
        )?;
    }
    if let (Some(rows), Some(path)) = (rows, output) {
        purchase_quality::write(path, &rows)?;
    }
    Ok(w)
}
