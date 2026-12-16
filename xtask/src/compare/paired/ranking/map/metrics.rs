//! Independent of the SDK heap: use archived positions and all original grades.
use super::super::trace::{Order, dcg};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

const K: [usize; 4] = [1, 3, 5, 10];

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(in crate::compare) struct AtK {
    pub k: usize,
    pub returned: usize,
    pub hits: usize,
    pub groups_with_hit: usize,
    pub hit_rate: f64,
    pub precision: f64,
    pub recall: f64,
    pub mrr: f64,
    pub map: f64,
    pub ndcg: f64,
}

impl AtK {
    fn include(&mut self, list: &[u8], ideal: &[u8]) {
        let positives = ideal.len();
        let shown = &list[..list.len().min(self.k)];
        let mut hits = 0;
        let mut credit = 0.;
        for (rank, &grade) in shown.iter().enumerate() {
            if grade > 0 {
                hits += 1;
                credit += hits as f64 / (rank + 1) as f64;
            }
        }
        self.returned += shown.len();
        self.hits += hits;
        self.groups_with_hit += usize::from(hits != 0);
        self.precision += hits as f64 / shown.len() as f64;
        self.recall += hits as f64 / positives as f64;
        if let Some(i) = shown.iter().position(|&g| g > 0) {
            self.mrr += 1. / (i + 1) as f64;
        }
        self.map += credit / positives.min(self.k) as f64;
        self.ndcg += (dcg(shown.iter().copied()) / dcg(ideal.iter().copied().take(self.k))).min(1.);
    }

    fn values(&self) -> [f64; 6] {
        [
            self.hit_rate,
            self.precision,
            self.recall,
            self.mrr,
            self.map,
            self.ndcg,
        ]
    }

    fn agrees(&self, other: &Self) -> bool {
        self.k == other.k
            && self.returned == other.returned
            && self.hits == other.hits
            && self.groups_with_hit == other.groups_with_hit
            && self
                .values()
                .into_iter()
                .zip(other.values())
                .all(|(a, b)| (a - b).abs() <= 1e-12)
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
pub(in crate::compare) struct Quality {
    pub rows: usize,
    pub groups: usize,
    pub skipped_zero_gain: usize,
    pub positive_rows: usize,
    pub at_k: [AtK; 4],
}

impl Quality {
    pub(in crate::compare) fn check(&self, cli: &Quality) -> Result<()> {
        ensure!(
            self.rows == cli.rows
                && self.groups == cli.groups
                && self.skipped_zero_gain == cli.skipped_zero_gain
                && self.positive_rows == cli.positive_rows,
            "different query or candidate counts"
        );
        for (expected, actual) in self.at_k.iter().zip(&cli.at_k) {
            ensure!(
                expected.agrees(actual),
                "different scores at k={}: {expected:?} vs {actual:?}",
                expected.k
            );
        }
        Ok(())
    }
}

/// Called only after the trace reader has checked complete queries, valid
/// indices and the entire tie at the tenth position, even for skipped lists.
pub(in crate::compare::paired::ranking) fn score(
    grades: &[Vec<u8>],
    orders: &[Order],
) -> Result<[Quality; 2]> {
    let mut result = [Quality {
        rows: 0,
        groups: grades.len(),
        skipped_zero_gain: 0,
        positive_rows: 0,
        at_k: K.map(|k| AtK {
            k,
            ..AtK::default()
        }),
    }; 2];
    let mut ideal = Vec::new();
    let mut list = Vec::with_capacity(10);
    for (y, blocks) in grades.iter().zip(orders) {
        ideal.clear();
        ideal.extend(y.iter().copied().filter(|&g| g != 0));
        ideal.sort_unstable_by(|a, b| b.cmp(a));
        for (i, scores) in result.iter_mut().enumerate() {
            scores.rows += y.len();
            scores.positive_rows += ideal.len();
            if ideal.is_empty() {
                scores.skipped_zero_gain += 1;
                continue;
            }
            list.clear();
            for block in blocks {
                let n = (10 - list.len()).min(block.len());
                for j in 0..n {
                    let row = block[if i == 0 { j } else { block.len() - 1 - j }];
                    list.push(y[row as usize]);
                }
            }
            for point in &mut scores.at_k {
                point.include(&list, &ideal);
            }
        }
    }
    for scores in &mut result {
        let n = (scores.groups - scores.skipped_zero_gain) as f64;
        ensure!(n > 0.);
        for p in &mut scores.at_k {
            p.hit_rate = p.groups_with_hit as f64 / n;
            p.precision /= n;
            p.recall /= n;
            p.mrr /= n;
            p.map /= n;
            p.ndcg /= n;
            ensure!(p.values().iter().all(|v| (0.0..=1.0).contains(v)));
            ensure!(p.k != 1 || p.map == p.hit_rate);
            ensure!(scores.positive_rows != n as usize || p.map == p.mrr);
        }
    }
    Ok(result)
}

#[derive(Serialize)]
pub(in crate::compare) struct Mean {
    pub k: usize,
    pub hit_rate: f64,
    pub precision: f64,
    pub recall: f64,
    pub mrr: f64,
    pub map: f64,
    pub ndcg: f64,
}

pub(in crate::compare::paired) fn mean(rows: [&Quality; 3]) -> [Mean; 4] {
    std::array::from_fn(|i| {
        let avg = |field: fn(&AtK) -> f64| rows.iter().map(|q| field(&q.at_k[i])).sum::<f64>() / 3.;
        Mean {
            k: K[i],
            hit_rate: avg(|s| s.hit_rate),
            precision: avg(|s| s.precision),
            recall: avg(|s| s.recall),
            mrr: avg(|s| s.mrr),
            map: avg(|s| s.map),
            ndcg: avg(|s| s.ndcg),
        }
    })
}

#[cfg(test)]
#[test]
fn full_boundary_tie_and_an_omitted_hit_affect_the_denominator() -> Result<()> {
    let mut y = vec![0; 12];
    y[0] = 1;
    y[10] = 2;
    y[11] = 1;
    let order = vec![(0..9).collect(), vec![9, 10, 11]];
    let [early, late] = score(&[y], &[order])?;
    assert_eq!(early.at_k[0].map, 1.);
    assert_eq!(early.at_k[3].map, 1. / 3.);
    assert_eq!(late.at_k[0].map, 0.);
    assert_eq!(late.at_k[3].map, (1. / 9. + 2. / 10.) / 3.);
    Ok(())
}
