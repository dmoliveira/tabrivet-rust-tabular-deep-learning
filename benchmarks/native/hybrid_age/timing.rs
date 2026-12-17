//! Separate batch and individual-call workers. The session timer includes
//! copying the answer but excludes row preparation and score verification.
use super::*;
use anyhow::ensure;
use std::time::Instant;

fn sessions(
    index: &HybridIndex,
    query: HybridQuery<&CsrMatrix>,
    (n, width): (usize, usize),
) -> Result<(CsrMatrix, Vec<u64>)> {
    let rows = (0..n).map(|i| query.row(i)).collect::<Result<Vec<_>>>()?;
    let mut session = index.session();
    let mut expected = Vec::with_capacity(n);
    for &row in &rows {
        let hits = session.search_with(row, POOL)?;
        ensure!(
            hits.windows(2)
                .all(|a| a[0].1 > a[1].1 || (a[0].1 == a[1].1 && a[0].0 < a[1].0))
        );
        expected.push(hits.to_vec());
    }
    let mut ns = Vec::with_capacity(n * PASSES);
    let mut answer = Vec::with_capacity(POOL);
    for _ in 0..PASSES {
        for (&row, want) in rows.iter().zip(&expected) {
            let t = Instant::now();
            answer.clear();
            answer.extend_from_slice(session.search_with(row, POOL)?);
            ns.push(t.elapsed().as_nanos().try_into()?);
            ensure!(&answer == want, "session changed IDs or scores");
        }
    }
    // The driver compares the warm pass with the materialized score digest.
    let mut result = tabrivet::matrix::CsrBuilder::new(width, BUDGET)?;
    for mut row in expected {
        row.sort_unstable_by_key(|e| e.0);
        result.push_row(row.into_iter().map(|(id, v)| (id as usize, v)))?;
    }
    Ok((result.finish()?, ns))
}

pub(super) fn run(
    log: &PurchaseLog,
    text: CsrMatrix,
    cohort: Cohort,
    rule: Rule,
    calls: bool,
) -> Result<Value> {
    let t = Instant::now();
    let (past, affinity) = if rule == Rule::Count {
        (log.before(FINAL)?, None)
    } else {
        let (past, a) = log.before_with_decay(FINAL, HALF_LIFE, BUDGET)?;
        (past, Some(a))
    };
    let p = Partition::new(&past, affinity, cohort)?;
    let query = p.query(rule)?;
    let prefix = t.elapsed();
    let t = Instant::now();
    let graph = p.buyers.reference.presence_neighbors(LINKS, 1, BUDGET)?;
    let graph_time = t.elapsed();
    let mut result = p.identity(&text, &graph)?;
    let t = Instant::now();
    let index = HybridIndex::new(text, graph, BUDGET)?;
    let build = graph_time + t.elapsed();
    let pool = if calls {
        let (pool, times) = sessions(&index, query, p.buyers.history.shape())?;
        result["ns"] = json!(times);
        pool
    } else {
        let t = Instant::now();
        let pool = index.search_with(query, POOL, BUDGET)?;
        result["retrieval_seconds"] = json!(t.elapsed().as_secs_f64());
        pool
    };
    result["cohort"] = json!(cohort.name());
    result["rule"] = json!(rule.name());
    result["index_bytes"] = json!(index.sparse_bytes());
    result["prefix_seconds"] = json!(prefix.as_secs_f64());
    result["build_seconds"] = json!(build.as_secs_f64());
    result["candidates_sha256"] = json!(checksum::digest(&pool, None)?);
    Ok(result)
}
