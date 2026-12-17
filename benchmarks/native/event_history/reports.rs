//! Count only evaluation, including rank selection and all report scratch.
#[path = "report_checks.rs"]
mod checks;

use super::{DIGEST, Inputs, checksum, controls, probe, reference, rows::BUDGET};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tabrivet::{
    baskets::{PurchaseHistory, PurchaseWindow},
    features::Bm25Params,
    matrix::CsrMatrix,
    ranking::{
        DiscoveryAtK, DiscoveryReport, report_discovery_by_query, report_recommendations,
        report_shortlists_by_query,
    },
};

const PROTOCOL: &[u8] = include_bytes!("../../sparse-reports-protocol.md");

fn trace(visits: &[(usize, DiscoveryAtK)]) -> String {
    let mut hash = Sha256::new();
    for &(row, v) in visits {
        for n in [
            row as u64,
            v.k as u64,
            v.repeat_hits,
            v.new_hits,
            v.groups_with_repeat_hit,
            v.groups_with_new_hit,
        ] {
            hash.update(n.to_le_bytes());
        }
    }
    hex::encode(hash.finalize())
}

// These independent entry points also exercise the ranking visitor. They
// run outside both probes, after the reports and their drops were measured.
fn verify(
    scores: &CsrMatrix,
    labels: &CsrMatrix,
    cutoffs: &[usize],
    report: &DiscoveryReport,
    visits: &[(usize, DiscoveryAtK)],
) -> Result<()> {
    let mut expected = Vec::new();
    let ranking = report_shortlists_by_query(labels, scores.ranked_columns(), cutoffs, |i, s| {
        expected.push((i, s));
    })?;
    let mut actual = Vec::new();
    let direct = scores.report_shortlists_by_query(labels, cutoffs, |i, s| actual.push((i, s)))?;
    ensure!(
        expected == actual
            && actual.len() == visits.len()
            && actual.iter().zip(visits).all(|((i, r), (j, d))| {
                i == j && r.k == d.k && r.hits == d.repeat_hits + d.new_hits
            })
            && ranking == direct
            && ranking == report.recommendations.ranking
            && scores.report_shortlists(labels, cutoffs)? == ranking
            && scores.report_recommendations(labels, cutoffs)? == report.recommendations
            && report_recommendations(labels, scores.ranked_columns(), cutoffs)?
                == report.recommendations,
        "inconsistent ranking, visits or exposure"
    );
    Ok(())
}

fn pair(
    scores: &CsrMatrix,
    window: &PurchaseWindow,
    mode: &str,
    cutoffs: &[usize],
) -> Result<Value> {
    let (history, labels) = (&window.history, &window.labels);
    let count = labels.row_lengths().filter(|&n| n > 0).count() * cutoffs.len();
    let mut probes = Vec::new();
    let mut baseline = None;
    let mut visits = [Vec::with_capacity(count), Vec::with_capacity(count)];
    for (name, out) in ["lists", "csr"].into_iter().zip(&mut visits) {
        let mut record = probe(
            name,
            0,
            || {
                let save = |i, v| out.push((i, v));
                if name == "lists" {
                    report_discovery_by_query(
                        history,
                        labels,
                        scores.ranked_columns(),
                        cutoffs,
                        save,
                    )
                } else {
                    scores.report_discovery_by_query(history, labels, cutoffs, save)
                }
            },
            |result| {
                if let Some(expected) = &baseline {
                    ensure!(result == expected, "different discovery reports");
                } else {
                    baseline = Some(result.clone());
                }
                let bytes = serde_json::to_vec(&json!(result))?;
                Ok(json!({"report_sha256":hex::encode(Sha256::digest(bytes))}))
            },
        )?;
        ensure!(out.len() == count);
        record["answers"]["visits"] = json!(count);
        record["answers"]["visits_sha256"] = json!(trace(out));
        probes.push(record);
    }
    ensure!(visits[0] == visits[1] && probes[0]["answers"] == probes[1]["answers"]);
    let report = baseline.unwrap();
    verify(scores, labels, cutoffs, &report, &visits[0])?;
    Ok(json!({"mode":mode,"report":report,"probes":probes}))
}

pub(super) fn study(inputs: &Inputs) -> Result<Value> {
    let products = inputs.retail.names.len();
    controls(&inputs.retail.events)?;
    let log = PurchaseHistory::new(products, inputs.retail.events.iter().copied())?;
    let sweep: Vec<_> = (1..=50).collect();
    let mut cases = Vec::new();
    for archive in reference::all(products)? {
        let [start, end]: [u32; 2] = serde_json::from_value(archive["days"].clone())?;
        let window = log.window(start..end, BUDGET)?;
        let h = &window.history;
        let hash = checksum::digest(h, Some((&window.shoppers, &window.labels)))?;
        ensure!(archive["window_sha256"] == hash);
        let mut graphs = Vec::new();
        for (arm, method) in ["cosine", "bm25"].into_iter().enumerate() {
            let graph = if method == "cosine" {
                h.presence_neighbors(10, 1, BUDGET)?
            } else {
                h.bm25_neighbors(10, Bm25Params::default(), BUDGET)?
            };
            let scores = h.mul_sparse_top_k(&graph, 50, BUDGET)?;
            let graph_hash = checksum::digest(&graph, None)?;
            let pool_hash = checksum::digest(&scores, None)?;
            let expected = &archive["methods"][method];
            ensure!(
                archive["graphs"][method]["sha256"] == graph_hash
                    && expected["candidates_sha256"] == pool_hash
            );
            let study = pair(&scores, &window, "study", &[10, 50])?;
            let all = pair(&scores, &window, "sweep", &sweep)?;
            checks::verify(
                &study["report"],
                &all["report"],
                &expected["report"],
                (start == 304).then_some(products),
                arm,
            )?;
            graphs.push(json!({
                "method":method, "graph_sha256":graph_hash, "candidates_sha256":pool_hash,
                "pairs":[study,all]
            }));
        }
        cases.push(json!({"days":[start,end],"window_sha256":hash,"graphs":graphs}));
    }
    Ok(json!({
        "protocol_sha256":hex::encode(Sha256::digest(PROTOCOL)),
        "anchors_sha256":DIGEST, "archives_sha256":reference::ARCHIVES,
        "products":products, "budget_bytes":BUDGET, "cases":cases
    }))
}
