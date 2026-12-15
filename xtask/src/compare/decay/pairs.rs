//! The unit is a buyer, including buyers for whom both methods missed.
use super::{
    scores::{Buyer, Outcome, shortened},
    *,
};
use crate::compare::resample::paired;

pub(super) const DRAWS: usize = 10_000;
pub(super) const SEED: u64 = 42;

fn compare(pairs: impl Iterator<Item = [Outcome; 2]>) -> Result<Value> {
    let mut sums = [[0.; 2]; 2];
    let mut changes = vec![];
    let mut gained = [0; 2];
    let mut lost = [0; 2];
    let mut repeats = [0; 2];
    let mut new = [0; 2];
    for [a, b] in pairs {
        changes.push([a.metrics[0] - b.metrics[0], a.metrics[1] - b.metrics[1]]);
        for i in 0..2 {
            sums[i][0] += a.metrics[i];
            sums[i][1] += b.metrics[i];
            gained[i] += usize::from(a.new[i] > 0 && b.new[i] == 0);
            lost[i] += usize::from(a.new[i] == 0 && b.new[i] > 0);
            repeats[i] += a.repeats[i] - b.repeats[i];
            new[i] += a.new[i] - b.new[i];
        }
    }
    let n = changes.len();
    ensure!(n > 0, "missing buyers in inactivity slice");
    let intervals = paired(&changes, DRAWS, SEED);
    let metric = |i: usize| {
        let wins = changes.iter().filter(|d| d[i] > 1e-12).count();
        let losses = changes.iter().filter(|d| d[i] < -1e-12).count();
        json!({
            "means":sums[i].map(|v| v/n as f64),
            "mean_delta":changes.iter().map(|d| d[i]).sum::<f64>()/n as f64,
            "ci95":intervals[i], "wins":wins, "ties":n-wins-losses, "losses":losses,
        })
    };
    Ok(json!({
        "buyers":n, "ndcg10":metric(0), "recall50":metric(1),
        "gained_first_new":gained, "lost_all_new":lost,
        "repeat_hits_delta":repeats, "new_hits_delta":new,
    }))
}

fn matched(buyer: &Buyer, indices: [usize; 2]) -> [Outcome; 2] {
    let ids = indices.map(|i| &buyer.query.lists[i].ids);
    let len = ids[0].len().min(ids[1].len());
    indices.map(|i| {
        let list = &buyer.query.lists[i].ids;
        if list.len() == len {
            buyer.scores[i]
        } else {
            shortened(buyer.query, &list[..len])
        }
    })
}

pub(super) fn analyze(buyers: &[Buyer]) -> Result<Value> {
    let mut comparisons = json!({});
    // Count, decay, scale and votes are the first four methods in the trace.
    for [a, b] in [[1, 0], [1, 2], [1, 3], [0, 3], [2, 3]] {
        let key = format!("{}_minus_{}", METHODS[a], METHODS[b]);
        let pair = |bq: &Buyer| [bq.scores[a], bq.scores[b]];
        let all = compare(buyers.iter().map(pair))?;
        let mut study = json!({"all":all});
        if [a, b] == [1, 0] {
            let changed = buyers
                .iter()
                .filter(|q| q.query.lists[a].ids.len() != q.query.lists[b].ids.len())
                .count();
            study["shorter"] = if changed == 0 {
                all
            } else {
                compare(buyers.iter().map(|q| matched(q, [a, b])))?
            };
            for (slice, recent) in [("recent", true), ("older", false)] {
                study[slice] = compare(
                    buyers
                        .iter()
                        .filter(|q| (q.query.gap <= 30) == recent)
                        .map(pair),
                )?;
            }
        }
        comparisons[key] = study;
    }
    Ok(comparisons)
}

pub(super) fn quality(pairs: &Value) -> Result<Value> {
    let contrast = &pairs["decay_minus_count"]["all"];
    let ndcg = &contrast["ndcg10"];
    let conditions = json!({
        "gain_at_least_0_003": ndcg["mean_delta"].as_f64().context("gain")? >= 0.003,
        "positive_lower_bound": ndcg["ci95"][0].as_f64().context("NDCG lower bound")? > 0.,
        "recall_margin": contrast["recall50"]["ci95"][0].as_f64().context("recall lower bound")? >= -0.005,
        "new_hit_buyers": contrast["gained_first_new"][0].as_u64().context("gains")?
            >= contrast["lost_all_new"][0].as_u64().context("losses")?,
        "better_than_scale": pairs["decay_minus_scale"]["all"]["ndcg10"]["mean_delta"]
            .as_f64().context("scale contrast")? > 0.,
    });
    Ok(conditions)
}
