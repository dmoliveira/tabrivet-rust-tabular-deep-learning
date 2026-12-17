//! Rebuild both policies from the full and eligible rankings in the trace.
use super::{
    DRAWS, REFERENCES, SEED, json_digest,
    schema::{self, CUTOFFS, ELIGIBLE, ITEMS, K, Pair, Row, WIDTH, Window},
};
use crate::compare::resample;
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;

#[derive(Default)]
struct Side {
    matches: usize,
    zero: usize,
    empty: usize,
    short: usize,
    distinct: BTreeSet<u32>,
    hits: usize,
    buyer_results: usize,
    precision: f64,
    recall: f64,
    positive_recall: f64,
    eligible_recall: f64,
    ndcg: f64,
    answers: Sha256,
}

fn discount(rank: usize) -> f64 {
    1. / ((rank + 2) as f64).log2()
}

impl Side {
    fn add(&mut self, hits: &[Pair], labels: &[u32], eligible: usize) -> (usize, f64, f64) {
        schema::record(&mut self.answers, hits.iter().copied());
        self.matches += hits.len();
        self.empty += usize::from(hits.is_empty());
        self.short += usize::from(hits.len() < K);
        let (mut found, mut positive, mut dcg) = (0, 0, 0.);
        for (rank, &(id, bits)) in hits.iter().enumerate() {
            self.distinct.insert(id);
            self.zero += usize::from(bits == 0);
            if labels.binary_search(&id).is_ok() {
                found += 1;
                positive += usize::from(bits != 0);
                if rank < 10 {
                    dcg += discount(rank);
                }
            }
        }
        if labels.is_empty() {
            return (0, 0., 0.);
        }
        let recall = found as f64 / labels.len() as f64;
        let ndcg = dcg / (0..labels.len().min(10)).map(discount).sum::<f64>();
        self.hits += found;
        self.buyer_results += hits.len();
        if !hits.is_empty() {
            self.precision += found as f64 / hits.len() as f64;
        }
        self.recall += recall;
        self.ndcg += ndcg;
        self.positive_recall += positive as f64 / labels.len() as f64;
        if eligible != 0 {
            self.eligible_recall += found as f64 / eligible as f64;
        }
        (found, recall, ndcg)
    }

    fn report(&self, buyers: usize, eligible_buyers: usize) -> Value {
        json!({
            "matches":self.matches, "zero_scores":self.zero, "short":self.short,
            "empty":self.empty, "distinct":self.distinct.len(), "hits":self.hits,
            "buyer_results":self.buyer_results, "precision_50":self.precision / buyers as f64,
            "recall_50":self.recall / buyers as f64, "ndcg_10":self.ndcg / buyers as f64,
            "positive_recall":self.positive_recall / buyers as f64,
            "eligible_recall":self.eligible_recall / eligible_buyers as f64
        })
    }
}

// The frozen profiles are nonnegative. Positive f64 bits and +0 sort
// in numeric order as u64. Reject NaNs, negative zero and scores over 1.
fn ranked(list: &[Pair]) -> Result<()> {
    ensure!(
        list.len() == K
            && list
                .iter()
                .all(|&(id, bits)| (id as usize) < ITEMS && bits <= 1f64.to_bits())
            && list.is_sorted_by(|a, b| a.1 > b.1 || (a.1 == b.1 && a.0 < b.0))
            && list
                .iter()
                .enumerate()
                .all(|(i, hit)| !list[..i].iter().any(|p| p.0 == hit.0)),
        "invalid ranked IDs, cosine or order"
    );
    Ok(())
}

/// The shortcut must be a bit-identical prefix, even at a zero-score tie.
fn shared_prefix(all: &[Pair], within: &[Pair], mask: &[bool]) -> Result<usize> {
    ranked(all)?;
    ranked(within)?;
    let mut kept = all.iter().filter(|hit| mask[hit.0 as usize]);
    let mut count = 0;
    for hit in within {
        ensure!(mask[hit.0 as usize], "ineligible recommendation");
        if let Some(expected) = kept.next() {
            ensure!(hit == expected, "post-filtered prefix mismatch");
            count += 1;
        }
    }
    Ok(count)
}

// Display prefixes of the *same* search. After stops adding hits at its
// last survivor, but every returning buyer still contributes at every depth.
struct Display {
    extra: [usize; K],
    recall: [[f64; 2]; K],
}

impl Display {
    const EMPTY: Self = Self {
        extra: [0; K],
        recall: [[0.; 2]; K],
    };

    fn add(&mut self, within: &[Pair], shared: usize, labels: &[u32]) {
        if labels.is_empty() {
            return;
        }
        let mut hits = [0usize; 2];
        for (rank, &(id, _)) in within.iter().enumerate() {
            if labels.binary_search(&id).is_ok() {
                if rank < shared {
                    hits[0] += 1;
                } else {
                    self.extra[rank] += 1;
                }
                hits[1] += 1;
            }
            for (sum, count) in self.recall[rank].iter_mut().zip(hits) {
                *sum += count as f64 / labels.len() as f64;
            }
        }
    }
}

// Illustrative October rows chosen after scoring. Keep the ordered IDs and
// hit markers together so the reader can reveal any prefix of the same 50.
fn example(row: &Row, eligible: usize, eligible_labels: usize, lengths: [usize; 2]) -> Value {
    let rankings = [0, 1].map(|p| {
        let items: Vec<_> = row.ranked[p][1]
            .iter()
            .map(|&(id, bits)| {
                (
                    id,
                    row.labels.binary_search(&id).is_ok(),
                    f64::from_bits(bits),
                )
            })
            .collect();
        json!({"shared":lengths[p],"items":items})
    });
    json!({
        "shopper":row.shopper,"seen":row.history.len(),"eligible":eligible,
        "labels":row.labels.len(),"eligible_labels":eligible_labels,"rankings":rankings
    })
}

pub(super) struct Scores {
    pub outputs: [[Value; 2]; 2],
    pub summary: Value,
}

impl Window {
    pub(super) fn check(&self, w: usize, source: &Value) -> Result<Scores> {
        let cutoff = CUTOFFS[w];
        let shoppers = [3138, 3602][w];
        ensure!(
            self.inputs.cutoff == cutoff
                && self.inputs.shoppers == shoppers
                && self.rows.len() == shoppers
                && self.active.len() == [1363, 1551][w]
                && self.active.is_sorted_by(|a, b| a < b)
                && self.active.last().is_some_and(|&id| id < ITEMS)
                && source == &self.window_sha256,
            "wrong purchase window, active list or dimensions"
        );
        let mut history_hash = Sha256::new();
        let mut ids_hash = Sha256::new();
        let mut sides: [[Side; 2]; 2] = Default::default();
        let mut global = [Sha256::new(), Sha256::new()];
        let mut changes = Vec::new();
        let (mut pairs, mut shortest, mut overlap) = (0, ITEMS, 0);
        let (mut positives, mut eligible_buyers, mut eligible_labels) = (0, 0, 0);
        let mut mask = vec![false; ITEMS];
        let mut ids = Vec::with_capacity(self.active.len());
        let mut displays = [Display::EMPTY; 2];
        let mut examples = Vec::new();
        let mut int8_hits = [0usize; 3];
        for (i, row) in self.rows.iter().enumerate() {
            ensure!(
                row.shopper == i as u64
                    && !row.history.is_empty()
                    && row.history.is_sorted_by(|a, b| a.0 < b.0)
                    && row.labels.is_sorted_by(|a, b| a < b)
                    && row.labels.last().is_none_or(|&id| (id as usize) < ITEMS),
                "invalid shopper, history or outcomes at {i}"
            );
            // Reconstruct the earlier studies' window checksum, including
            // every purchase count and every empty outcome row.
            history_hash.update(row.shopper.to_le_bytes());
            history_hash.update((row.history.len() as u32).to_le_bytes());
            for &id in &self.active {
                mask[id] = true;
            }
            for &(id, days) in &row.history {
                ensure!((id as usize) < ITEMS && (1..=cutoff).contains(&days));
                mask[id as usize] = false;
                history_hash.update(id.to_le_bytes());
                history_hash.update((days as f32).to_le_bytes());
            }
            ids.clear();
            ids.extend(self.active.iter().copied().filter(|&id| mask[id]));
            schema::record_ids(&mut ids_hash, row.shopper, &ids);
            pairs += ids.len();
            shortest = shortest.min(ids.len());
            history_hash.update((row.labels.len() as u32).to_le_bytes());
            for &id in &row.labels {
                history_hash.update(id.to_le_bytes());
                history_hash.update(1f32.to_le_bytes());
            }
            let eligible = row.labels.iter().filter(|&&id| mask[id as usize]).count();
            eligible_buyers += usize::from(eligible != 0);
            eligible_labels += eligible;
            positives += row.labels.len();
            let mut delta = [0.; 4];
            let mut lengths = [0; 2];
            let mut found = [0; 2];
            for (p, [all, within]) in row.ranked.iter().enumerate() {
                let count = shared_prefix(all, within, &mask)?;
                lengths[p] = count;
                schema::record(&mut global[p], all.iter().copied());
                let after = &within[..count];
                let (_, recall, ndcg) = sides[p][0].add(after, &row.labels, eligible);
                let (n, next_recall, next_ndcg) = sides[p][1].add(within, &row.labels, eligible);
                found[p] = n;
                delta[p * 2] = next_recall - recall;
                delta[p * 2 + 1] = next_ndcg - ndcg;
                displays[p].add(within, count, &row.labels);
            }
            overlap += row.ranked[0][1]
                .iter()
                .filter(|hit| row.ranked[1][1].iter().any(|other| hit.0 == other.0))
                .count();
            if !row.labels.is_empty() {
                changes.push(delta);
                let outcome = match found[1].cmp(&found[0]) {
                    std::cmp::Ordering::Greater => 0,
                    std::cmp::Ordering::Equal => 1,
                    std::cmp::Ordering::Less => 2,
                };
                int8_hits[outcome] += 1;
                if cutoff == 304 && matches!(i, 0 | 151 | 209 | 340) {
                    examples.push(example(row, ids.len(), eligible, lengths));
                }
            }
        }
        let buyers = changes.len();
        ensure!(
            (
                buyers,
                positives,
                eligible_buyers,
                eligible_labels,
                pairs,
                shortest
            ) == [
                (1290, 33459, 1168, 15140, 4169644, 627),
                (1706, 47453, 1587, 25731, 5447715, 636)
            ][w] && self.window_sha256 == hex::encode(history_hash.finalize())
                && self.inputs.eligible_sha256 == ELIGIBLE[w]
                && self.inputs.eligible_sha256 == hex::encode(ids_hash.finalize()),
            "changed labels, histories or eligibility at {cutoff}"
        );
        ensure!(
            json_digest(self)? == REFERENCES[w],
            "different vectors, IDs or score bits at {cutoff}"
        );
        let intervals = resample::paired(&changes, DRAWS, SEED);
        let effect = |column: usize| {
            let wins = changes.iter().filter(|d| d[column] > 1e-12).count();
            let losses = changes.iter().filter(|d| d[column] < -1e-12).count();
            json!({
                "delta":changes.iter().map(|d| d[column]).sum::<f64>() / buyers as f64,
                "interval":intervals[column],"wins":wins,"ties":buyers-wins-losses,"losses":losses
            })
        };
        let precision = [0, 1].map(|p| {
            let recall = displays[p]
                .recall
                .map(|pair| pair.map(|x| x / buyers as f64));
            json!({
                "precision":schema::PRECISIONS[p],
                "global_sha256":hex::encode(global[p].clone().finalize()),
                "after":sides[p][0].report(buyers, eligible_buyers),
                "within":sides[p][1].report(buyers, eligible_buyers),
                "recall_50":effect(p*2),"ndcg_10":effect(p*2+1),
                "extra_hits_by_rank":displays[p].extra.as_slice(),
                "display_recall":recall.as_slice()
            })
        });
        let outputs = [0, 1].map(|p| {
            [0, 1].map(|side| {
                let bytes = ITEMS * (WIDTH * [4, 1][p] + 8);
                schema::output(&self.inputs, p, side, bytes, sides[p][side].answers.clone())
            })
        });
        let summary = json!({
            "cutoff":cutoff,"shoppers":shoppers,"buyers":buyers,"positives":positives,
            "active":self.active.len(),"eligible_buyers":eligible_buyers,"eligible_labels":eligible_labels,
            "fewest_eligible":shortest,"global_pairs":shoppers*ITEMS,"eligible_pairs":pairs,
            "within_overlap":overlap as f64 / (shoppers*K) as f64,
            "within_int8_more_equal_fewer_hits":int8_hits,"examples":examples,
            "quality":precision,"outputs":outputs
        });
        Ok(Scores { outputs, summary })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_counts_buyers_equally_even_when_after_stops_early() {
        let mut display = Display::EMPTY;
        let items = [(1, 2), (2, 1), (3, 0)];
        display.add(&items, 1, &[1, 3, 4, 5]);
        display.add(&items, 0, &[2]);
        display.add(&items, 3, &[]);
        assert_eq!(display.extra[..3], [0, 1, 1]);
        assert_eq!(
            display.recall[..3],
            [[0.25, 0.25], [0.25, 1.25], [0.25, 1.5]]
        );
    }

    #[test]
    fn unreachable_labels_zero_hits_and_no_return_are_different() {
        let mut side = Side::default();
        let positive = 0.5f64.to_bits();
        side.add(&[(0, positive), (1, 0)], &[0, 1, 2, 3], 2);
        side.add(&[], &[4], 0);
        side.add(&[(2, positive)], &[], 0);
        let q = side.report(2, 1);
        assert_eq!(q["recall_50"], 0.25);
        assert_eq!(q["positive_recall"], 0.125);
        assert_eq!(q["eligible_recall"], 1.);
        assert_eq!(q["hits"], 2);
        assert_eq!(q["matches"], 3);
        assert_eq!(q["buyer_results"], 2);
        assert_eq!(q["precision_50"], 0.5);
        assert_eq!(q["short"], 3);
        assert_eq!(q["empty"], 1);
        let expected = (1. + discount(1)) / (0..4).map(discount).sum::<f64>() / 2.;
        assert_eq!(q["ndcg_10"], expected);
    }

    #[test]
    fn reject_moved_ties_changed_bits_repeat_ids_and_ineligible_refills() -> Result<()> {
        let mut all = vec![(2, 1)];
        all.extend((0..K as u32).filter(|&id| id != 2).map(|id| (id, 0)));
        let mut mask = vec![true; ITEMS];
        mask[0] = false;
        let mut within = all.clone();
        within.remove(1);
        within.push((K as u32, 0));
        assert_eq!(shared_prefix(&all, &within, &mask)?, K - 1);
        for (i, changed) in [
            (0, (2, 2)),
            (0, (1, 1)),
            (1, (3, 0)),
            (K - 1, (K as u32, (-0f64).to_bits())),
            (K - 1, (ITEMS as u32, 0)),
        ] {
            let mut broken = within.clone();
            broken[i] = changed;
            assert!(shared_prefix(&all, &broken, &mask).is_err());
        }
        mask[K] = false;
        assert!(shared_prefix(&all, &within, &mask).is_err());
        Ok(())
    }
}
