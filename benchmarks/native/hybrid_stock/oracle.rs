//! Independent full-width products. Only the two fused lists survive each row.
use super::{Hit, K};
use anyhow::{Result, ensure};
use tabrivet::matrix::CsrMatrix;

fn rank(scores: &[f32], within: bool) -> Vec<Hit> {
    let mut list: Vec<_> = scores
        .iter()
        .enumerate()
        .filter(|&(id, &score)| score > 0. && (!within || id % 4 == 0))
        .map(|(id, &score)| (id as u32, score))
        .collect();
    list.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    list.truncate(K);
    list
}

pub(super) fn products(
    history: &CsrMatrix,
    text: &CsrMatrix,
    graph: &CsrMatrix,
) -> Result<Vec<[Vec<Hit>; 2]>> {
    let (rows, items) = history.shape();
    let mut profile = vec![0_f32; text.shape().1];
    let mut content = vec![0_f32; items];
    let mut behavior = vec![0_f32; items];
    let mut votes = vec![0_f32; items];
    let mut answers = Vec::with_capacity(rows);
    for i in 0..rows {
        let h = history.row(i)?;
        profile.fill(0.);
        behavior.fill(0.);
        for &(item, count) in h {
            for &(term, weight) in text.row(item as usize)? {
                profile[term as usize] += count * weight;
            }
            for &(other, weight) in graph.row(item as usize)? {
                behavior[other as usize] += count * weight;
            }
        }
        let norm = profile
            .iter()
            .map(|&x| f64::from(x).powi(2))
            .sum::<f64>()
            .sqrt();
        ensure!(norm.is_finite(), "invalid profile at row {i}");
        if norm > 0. {
            for x in &mut profile {
                *x = (f64::from(*x) / norm) as f32;
            }
        }
        // Dot with each original item directly, in ascending feature order.
        for (item, score) in content.iter_mut().enumerate() {
            *score = 0.;
            for &(term, weight) in text.row(item)? {
                *score += profile[term as usize] * weight;
            }
        }
        ensure!(
            content.iter().chain(&behavior).all(|x| x.is_finite()),
            "invalid score at row {i}"
        );
        for &(id, _) in h {
            content[id as usize] = 0.;
            behavior[id as usize] = 0.;
        }
        answers.push([false, true].map(|within| {
            votes.fill(0.);
            for scores in [&content, &behavior] {
                for (j, (id, _)) in rank(scores, within).into_iter().enumerate() {
                    votes[id as usize] += (1.0_f64 / (60 + j + 1) as f64) as f32;
                }
            }
            rank(&votes, false)
        }));
    }
    Ok(answers)
}
