//! Count construction and drop in isolation. Audit the displayed pairs,
//! score distribution and both per-query visitors outside the counters.
mod allocations;
mod heap_probe;
#[path = "prefix_reports/input.rs"]
mod input;
mod report_visits;

use anyhow::{Result, ensure};
use clap::Parser;
use input::{CUTS, Request};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tabrivet::{matrix::CsrMatrix, ranking::report_discovery_by_query};

#[derive(Parser)]
struct Args {
    #[command(flatten)]
    input: input::Input,
}

fn ranked(scores: &CsrMatrix) -> Result<String> {
    let mut hash = Sha256::new();
    let mut rows = 0;
    scores.rank_each(10, |i, hits| {
        let mut all = scores.row(i)?.to_vec();
        ensure!(all.iter().all(|&(_, s)| s > 0.));
        all.sort_by(|a, b| b.1.total_cmp(&a.1));
        ensure!(i == rows && hits.len() == 10 && hits == &all[..10]);
        hash.update((hits.len() as u32).to_le_bytes());
        for &(id, _) in hits {
            hash.update(id.to_le_bytes());
        }
        rows += 1;
        Ok(())
    })?;
    ensure!(rows == scores.shape().0);
    Ok(hex::encode(hash.finalize()))
}

fn verify(r: &Request, answers: &Value) -> Result<Value> {
    let (scores, history, labels) = (&r.scores, &r.window.history, &r.window.labels);
    let mut expected = Vec::new();
    let lists =
        report_discovery_by_query(history, labels, scores.ranked_columns(), CUTS, |i, s| {
            expected.push((i, s));
        })?;
    let mut visits = Vec::new();
    let direct = scores.report_discovery_by_query(history, labels, CUTS, |i, s| {
        visits.push((i, s));
    })?;
    ensure!(
        lists == direct && expected == visits,
        "different discovery visits"
    );
    report_visits::verify(scores, labels, CUTS, &direct, &visits)?;
    let report = if answers["kind"] == "ranking" {
        json!(direct.recommendations.ranking)
    } else {
        json!(direct)
    };
    ensure!(answers["report"] == report);
    let lengths = || scores.row_lengths().zip(labels.row_lengths());
    let over = |limit| lengths().filter(|&(n, _)| n > limit).count();
    let labeled = || lengths().filter(|&(_, n)| n > 0).map(|(n, _)| n);
    Ok(json!({
        "ranked_sha256":ranked(scores)?,"visits_sha256":report_visits::trace(&visits),
        "visits":visits.len(),"scores":scores.summary().nonzero,"labeled_scores":labeled().sum::<usize>(),
        "min":scores.row_lengths().min(),"max":scores.row_lengths().max(),
        "over_10":over(10),"over_20":over(20),
        "labeled_over_10":labeled().filter(|&n| n > 10).count(),
        "labeled_over_20":labeled().filter(|&n| n > 20).count()
    }))
}

fn main() -> Result<()> {
    let request = Args::parse().input.load()?;
    allocations::controls(request.scores.csr_parts().1)?;
    let heap = heap_probe::probe(
        request.method(),
        0,
        || request.evaluate(),
        |answer| request.output(answer),
    )?;
    let audit = verify(&request, &heap["answers"])?;
    println!("{}", json!({"heap":heap,"audit":audit}));
    Ok(())
}
