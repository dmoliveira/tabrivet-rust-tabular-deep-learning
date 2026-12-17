//! Cross-check both visitors and the three reports outside the probes.
use anyhow::{Result, ensure};
use sha2::{Digest, Sha256};
use tabrivet::{
    matrix::CsrMatrix,
    ranking::{DiscoveryAtK, DiscoveryReport, report_recommendations, report_shortlists_by_query},
};

pub fn trace(visits: &[(usize, DiscoveryAtK)]) -> String {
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

pub fn verify(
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
