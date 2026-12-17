//! The unit is a buyer, including buyers for whom both methods missed.
use super::{
    scores::{Buyer, Outcome, shortened},
    *,
};
use crate::compare::resample::paired;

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

fn matched<const N: usize>(buyer: &Buyer<N>, indices: [usize; 2]) -> [Outcome; 2] {
    let ids = indices.map(|i| &buyer.query.lists[i].ids);
    let len = ids[0].len().min(ids[1].len());
    indices.map(|i| {
        let list = &buyer.query.lists[i].ids;
        if list.len() == len {
            buyer.scores[i]
        } else {
            let mut result = shortened(buyer.query, &list[..len]);
            // Trimming below rank ten cannot affect the first page. Keep
            // its verified value across platforms with different log2.
            if len >= 10 {
                result.metrics[0] = buyer.scores[i].metrics[0];
            }
            result
        }
    })
}

pub(super) fn analyze<const N: usize>(
    buyers: &[Buyer<N>],
    methods: [&str; N],
    contrasts: &[[usize; 2]],
) -> Result<Value> {
    let mut comparisons = json!({});
    for &[a, b] in contrasts {
        let key = format!("{}_minus_{}", methods[a], methods[b]);
        let pair = |bq: &Buyer<N>| [bq.scores[a], bq.scores[b]];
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
