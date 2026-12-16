//! Coverage uses every shopper; paired quality uses every returning buyer.
use super::{DRAWS, POOL, Row, SEED, STRIDE};
use crate::compare::resample::paired;
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::collections::BTreeSet;

#[derive(Default)]
struct Side {
    matches: usize,
    empty: usize,
    short: usize,
    distinct: BTreeSet<u32>,
    ndcg: f64,
    recall: f64,
    matched_recall: f64,
}

fn discount(index: usize) -> f64 {
    1. / ((index + 2) as f64).log2()
}

fn ndcg(relevant: &[bool], positives: usize, k: usize) -> f64 {
    let ideal = (0..positives.min(k)).map(discount).sum::<f64>();
    relevant
        .iter()
        .take(k)
        .enumerate()
        .filter(|&(_, hit)| *hit)
        .map(|(i, _)| discount(i))
        .sum::<f64>()
        / ideal
}

impl Side {
    fn add(
        &mut self,
        items: usize,
        history: &[u32],
        labels: &[u32],
        list: &[(u32, u32)],
        matched: usize,
    ) -> Result<[f64; 3]> {
        ensure!(list.len() <= POOL, "more than {POOL} results");
        self.matches += list.len();
        self.empty += usize::from(list.is_empty());
        self.short += usize::from(list.len() < POOL);

        let mut top = [false; 10];
        let mut hits = 0usize;
        let mut matched_hits = 0usize;
        for (i, &(id, bits)) in list.iter().enumerate() {
            ensure!(
                (id as usize) < items && (id as usize).is_multiple_of(STRIDE),
                "unavailable ID {id}"
            );
            ensure!(history.binary_search(&id).is_err(), "seen ID {id}");
            ensure!(!list[..i].iter().any(|p| p.0 == id), "duplicate ID {id}");
            let score = f32::from_bits(bits);
            ensure!(score.is_finite() && score > 0., "invalid score for {id}");
            if i > 0 {
                let (prev, prior_bits) = list[i - 1];
                // Positive finite f32s have the same ordering as their bits.
                ensure!(
                    prior_bits > bits || (prior_bits == bits && prev < id),
                    "out of order at ID {id}"
                );
            }
            self.distinct.insert(id);
            if labels.binary_search(&id).is_ok() {
                hits += 1;
                matched_hits += usize::from(i < matched);
                if let Some(hit) = top.get_mut(i) {
                    *hit = true;
                }
            }
        }
        if labels.is_empty() {
            return Ok([0.; 3]);
        }
        let ndcg = ndcg(&top, labels.len(), 10);
        let recall = hits as f64 / labels.len() as f64;
        let matched_recall = matched_hits as f64 / labels.len() as f64;
        self.ndcg += ndcg;
        self.recall += recall;
        self.matched_recall += matched_recall;
        Ok([ndcg, recall, matched_recall])
    }

    fn report(&self, buyers: usize) -> Value {
        json!({
            "ndcg_10":self.ndcg / buyers as f64, "recall_50":self.recall / buyers as f64,
            "matched_recall":self.matched_recall / buyers as f64,
            "matches":self.matches, "empty":self.empty, "short":self.short,
            "distinct":self.distinct.len(),
        })
    }
}

// First buyer in ascending ID order per NDCG@10 outcome. Shorter
// prefixes never change the two original 50-item retrievals.
pub(super) fn examples(rows: &[Row], quality: &Value) -> Result<Value> {
    let mut examples = [Value::Null, Value::Null, Value::Null];
    let mut totals = [[0.; 4]; 2];
    let buyers = quality["buyers"].as_f64().context("missing buyer count")?;
    for (shopper, _, labels, a, w) in rows {
        if labels.is_empty() {
            continue;
        }
        let ids = [a, w].map(|list| list.iter().take(10).map(|p| p.0).collect::<Vec<_>>());
        let hits = ids.each_ref().map(|items| {
            items
                .iter()
                .map(|id| labels.binary_search(id).is_ok())
                .collect::<Vec<_>>()
        });
        let values = hits
            .each_ref()
            .map(|list| [1, 3, 5, 10].map(|k| ndcg(list, labels.len(), k)));
        for (sums, scores) in totals.iter_mut().zip(values) {
            for (sum, score) in sums.iter_mut().zip(scores) {
                *sum += score;
            }
        }
        let delta = values[1][3] - values[0][3];
        let group = if delta > 1e-12 {
            0
        } else if delta < -1e-12 {
            2
        } else {
            1
        };
        if examples[group].is_null() {
            examples[group] = json!({"query_index":shopper,"catalog_ids":ids,"relevant":hits,"positives":labels.len()});
        }
    }
    let scores = totals.map(|s| s.map(|v| json!({"ndcg":v/buyers})));
    for (i, side) in ["after", "within"].into_iter().enumerate() {
        ensure!(
            scores[i][3]["ndcg"] == quality[side]["ndcg_10"],
            "different top ten"
        );
    }
    Ok(json!({"eligible":quality["buyers"],"scores":scores,"examples":examples}))
}

pub(super) fn score(items: usize, rows: &[Row]) -> Result<Value> {
    let (mut after, mut within) = (Side::default(), Side::default());
    let (mut positives, mut available_unseen) = (0usize, 0usize);
    let mut changes = Vec::new();
    let mut previous = 0;
    for (shopper, history, labels, a, w) in rows {
        ensure!(
            *shopper > previous && shopper % 2 == 1,
            "expected ascending odd shopper IDs at {shopper}"
        );
        previous = *shopper;
        ensure!(!history.is_empty(), "empty history for {shopper}");
        for (name, ids) in [("history", history), ("labels", labels)] {
            ensure!(
                ids.is_sorted_by(|a, b| a < b)
                    && ids.last().is_none_or(|&id| (id as usize) < items),
                "invalid {name} for {shopper}"
            );
        }
        // Post-hoc length check: compare equal displayed prefixes without
        // changing either source's top 50, votes or purchase denominator.
        let matched = a.len().min(w.len());
        let left = after
            .add(items, history, labels, a, matched)
            .with_context(|| format!("After for {shopper}"))?;
        let right = within
            .add(items, history, labels, w, matched)
            .with_context(|| format!("Within for {shopper}"))?;
        if !labels.is_empty() {
            positives += labels.len();
            available_unseen += labels
                .iter()
                .filter(|&&id| {
                    (id as usize).is_multiple_of(STRIDE) && history.binary_search(&id).is_err()
                })
                .count();
            changes.push([right[0] - left[0], right[1] - left[1], right[2] - left[2]]);
        }
    }

    let buyers = changes.len();
    ensure!(buyers > 0, "no returning buyers");
    let intervals = paired(&changes, DRAWS, SEED);
    let metric = |i: usize| {
        let wins = changes.iter().filter(|d| d[i] > 1e-12).count();
        let losses = changes.iter().filter(|d| d[i] < -1e-12).count();
        json!({
            "delta":changes.iter().map(|d| d[i]).sum::<f64>() / buyers as f64,
            "wins":wins, "ties":buyers - wins - losses, "losses":losses,
            "interval":intervals[i],
        })
    };
    Ok(json!({
        "shoppers":rows.len(), "buyers":buyers, "positives":positives,
        "available_unseen":available_unseen,
        "after":after.report(buyers), "within":within.report(buyers),
        "ndcg_10":metric(0), "recall_50":metric(1), "matched_recall":metric(2),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ranked(ids: &[u32]) -> Vec<(u32, u32)> {
        ids.iter().map(|&id| (id, 1f32.to_bits())).collect()
    }

    #[test]
    fn unreachable_labels_and_empty_buyers_stay_in_denominators() {
        let rows = [
            (1, vec![0, 3], vec![0, 2, 8], ranked(&[4, 8]), ranked(&[8])),
            (3, vec![1], vec![], ranked(&[4, 12]), ranked(&[0])),
            (5, vec![4], vec![4], vec![], vec![]),
        ];
        let q = score(16, &rows).unwrap();
        let second = 1. / 3f64.log2();
        let ideal = 1. + second + 0.5;
        let delta = 1. / ideal - second / ideal;
        assert_eq!(
            q,
            json!({
                "shoppers":3, "buyers":2, "positives":4, "available_unseen":1,
                "after":{"matches":4,"empty":1,"short":3,"distinct":3,
                          "ndcg_10":second / ideal / 2., "recall_50":1. / 6., "matched_recall":0.},
                "within":{"matches":2,"empty":1,"short":3,"distinct":2,
                          "ndcg_10":1. / ideal / 2., "recall_50":1. / 6., "matched_recall":1. / 6.},
                "ndcg_10":{"delta":delta / 2., "wins":1,"ties":1,"losses":0,"interval":[0.,delta]},
                "recall_50":{"delta":0., "wins":0,"ties":2,"losses":0,"interval":[0.,0.]},
                "matched_recall":{"delta":1. / 6., "wins":1,"ties":1,"losses":0,"interval":[0.,1. / 3.]},
            })
        );
    }

    #[test]
    fn tenth_counts_for_gain_eleventh_and_fiftieth_only_for_recall() {
        let full = ranked(&(0..50).map(|i| i * 4).collect::<Vec<_>>());
        let labels = vec![1, 2, 3, 5, 6, 7, 9, 10, 36, 40, 196];
        let q = score(200, &[(1, vec![1], labels, full, ranked(&[36]))]).unwrap();
        let ideal = (2..=11).map(|i| 1. / (i as f64).log2()).sum::<f64>();
        assert_eq!(q["after"]["short"], 0);
        assert_eq!(q["after"]["ndcg_10"], 1. / 11f64.log2() / ideal);
        assert_eq!(q["after"]["recall_50"], 3. / 11.);
        assert_eq!(q["ndcg_10"]["wins"], 1);
        assert_eq!(q["recall_50"]["losses"], 1);
        assert_eq!(q["recall_50"]["delta"], 1. / 11. - 3. / 11.);
        assert_eq!(q["matched_recall"]["wins"], 1);
        assert_eq!(q["matched_recall"]["delta"], 1. / 11.);
    }

    #[test]
    fn intervals_resample_paired_buyer_changes_in_id_order() {
        let mut rows = Vec::new();
        let mut changes = Vec::new();
        for i in 0..12 {
            let a = i % 3 == 0;
            let w = i % 4 == 0;
            let after = if a { ranked(&[4]) } else { vec![] };
            let within = if w { ranked(&[0, 4]) } else { vec![] };
            rows.push((2 * i + 1, vec![1], vec![4], after, within));
            changes.push([
                f64::from(w) / 3f64.log2() - f64::from(a),
                f64::from(w) - f64::from(a),
            ]);
        }
        let q = score(8, &rows).unwrap();
        let [ndcg, recall] = paired(&changes, 10_000, 42);
        assert_eq!(q["ndcg_10"]["interval"], json!(ndcg));
        assert_eq!(q["recall_50"]["interval"], json!(recall));
    }

    #[test]
    fn rejects_bad_masks_and_shopper_order() {
        let buyer = (3, vec![1], vec![4], vec![], vec![]);
        for ids in [vec![4, 4], vec![4, 0], vec![8]] {
            let mut row = buyer.clone();
            row.1 = ids.clone();
            assert!(score(8, &[row]).is_err());
            let mut row = buyer.clone();
            row.2 = ids;
            assert!(score(8, &[row]).is_err());
        }
        for id in [1, 3, 4] {
            let mut next = buyer.clone();
            next.0 = id;
            assert!(score(8, &[buyer.clone(), next]).is_err());
        }
        assert!(score(8, &[(1, vec![], vec![4], vec![], vec![])]).is_err());
        assert!(score(8, &[(1, vec![1], vec![], vec![], vec![])]).is_err());
    }

    #[test]
    fn validates_both_lists_even_for_nonbuyers() {
        let one = 1f32.to_bits();
        let buyer = (3, vec![1], vec![0], vec![(4, one + 1), (0, one)], vec![]);
        assert!(score(208, std::slice::from_ref(&buyer)).is_ok());
        let mut invalid = vec![
            ranked(&[2]),
            ranked(&[204]),
            ranked(&[208]),
            ranked(&[4, 0]),
            vec![(0, one), (4, one + 1)],
            vec![(0, one + 2), (4, one + 1), (0, one)],
            ranked(&(0..51).map(|i| i * 4).collect::<Vec<_>>()),
        ];
        for score in [0f32, -0., -1., f32::INFINITY, f32::NAN] {
            invalid.push(vec![(0, score.to_bits())]);
        }
        for list in invalid {
            let mut row = (1, vec![204], vec![], list, vec![]);
            assert!(score(208, &[row.clone(), buyer.clone()]).is_err());
            std::mem::swap(&mut row.3, &mut row.4);
            assert!(score(208, &[row, buyer.clone()]).is_err());
        }
    }
}
