//! Rebuild relevance from all catalog rows, including those absent from both
//! shortlists. The only per-query score needed for selection is NDCG@10.
use super::{Answers, METHODS, is_query};
use anyhow::{Result, ensure};
use serde::Serialize;
use serde_json::{Value, json};
use std::{cmp::Ordering, collections::BTreeMap};

const K: [usize; 4] = [1, 3, 5, 10];

#[derive(Default, Serialize)]
struct AtK {
    k: usize,
    hits: usize,
    returned: usize,
    hit_rate: f64,
    precision: f64,
    recall: f64,
    mrr: f64,
    map: f64,
    map_all: f64,
    ndcg: f64,
}

impl AtK {
    fn add(&mut self, relevant: &[bool], positives: usize) -> f64 {
        let shown = &relevant[..self.k.min(relevant.len())];
        let (mut hits, mut credit, mut gain) = (0, 0., 0.);
        let discount = |rank: usize| 1. / ((rank + 1) as f64).log2();
        for (i, &hit) in shown.iter().enumerate() {
            if hit {
                hits += 1;
                let rank = i + 1;
                credit += hits as f64 / rank as f64;
                gain += discount(rank);
                if hits == 1 {
                    self.mrr += 1. / rank as f64;
                }
            }
        }
        let possible = self.k.min(positives);
        let ndcg = gain / (1..=possible).map(discount).sum::<f64>();
        self.hits += hits;
        self.returned += shown.len();
        self.hit_rate += f64::from(hits > 0);
        self.precision += hits as f64 / shown.len().max(1) as f64;
        self.recall += hits as f64 / positives as f64;
        // Report both common conventions. The first matches the SDK.
        self.map += credit / possible as f64;
        self.map_all += credit / positives as f64;
        self.ndcg += ndcg;
        ndcg
    }

    fn finish(&mut self, n: usize) {
        for v in [
            &mut self.hit_rate,
            &mut self.precision,
            &mut self.recall,
            &mut self.mrr,
            &mut self.map,
            &mut self.map_all,
            &mut self.ndcg,
        ] {
            *v /= n as f64;
        }
    }
}

pub(super) fn score(stories: &[u16], answers: &[Answers; 2]) -> Result<Value> {
    let mut catalog = Vec::new();
    let mut queries = Vec::new();
    let mut counts = BTreeMap::new();
    for (i, &story) in stories.iter().enumerate() {
        if is_query(i) {
            queries.push(story);
        } else {
            catalog.push(story);
            *counts.entry(story).or_insert(0usize) += 1;
        }
    }
    let mut eligible = 0;
    let mut per_story = BTreeMap::new();
    let mut metrics = METHODS.map(|_| {
        K.map(|k| AtK {
            k,
            ..AtK::default()
        })
    });
    let mut comparison = [0usize; 3];
    let mut examples = [Value::Null, Value::Null, Value::Null];
    for (q, &story) in queries.iter().enumerate() {
        let Some(&positives) = counts.get(&story) else {
            continue;
        };
        eligible += 1;
        let (n, sums) = per_story.entry(story).or_insert((0usize, [0.; 2]));
        *n += 1;
        let mut scores = [0.; 2];
        let relevant = answers.each_ref().map(|lists| {
            lists[q]
                .iter()
                .map(|&(id, _)| catalog[id as usize] == story)
                .collect::<Vec<_>>()
        });
        for i in 0..2 {
            for cutoff in &mut metrics[i] {
                scores[i] = cutoff.add(&relevant[i], positives);
            }
            sums[i] += scores[i];
        }
        let outcome = match scores[1].total_cmp(&scores[0]) {
            Ordering::Greater => 0,
            Ordering::Equal => 1,
            Ordering::Less => 2,
        };
        comparison[outcome] += 1;
        if examples[outcome].is_null() {
            let ids = answers
                .each_ref()
                .map(|lists| lists[q].iter().map(|e| e.0).collect::<Vec<_>>());
            examples[outcome] = json!({"query_index":q,"positives":positives,
                "catalog_ids":ids,"relevant":relevant,"ndcg_at_10":scores});
        }
    }
    ensure!(eligible > 0, "no query with a catalog match");
    let mut quality = json!({});
    let mut means = [0.; 2];
    for (i, method) in METHODS.into_iter().enumerate() {
        for cutoff in &mut metrics[i] {
            cutoff.finish(eligible);
        }
        let equal = per_story
            .values()
            .map(|(n, sum)| sum[i] / *n as f64)
            .sum::<f64>()
            / per_story.len() as f64;
        means[i] = metrics[i][3].ndcg;
        quality[method] = json!({"at_k":metrics[i],"equal_story_ndcg_at_10":equal});
    }
    Ok(
        json!({"catalog":catalog.len(),"queries":queries.len(),"eligible":eligible,
        "skipped":queries.len()-eligible, "catalog_stories":counts.len(),
        "eligible_stories":per_story.len(), "quality":quality, "examples":examples,
        "bm25_win_tie_loss":comparison, "ndcg_at_10_delta":means[1]-means[0]}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_short_list_still_competes_with_the_full_catalog() -> Result<()> {
        // Three possible matches, two eligible queries (one empty), one
        // unanswerable query with a returned item. Precision uses length one.
        let stories = [1, 1, 1, 2, 1, 2, 2, 2, 2, 1, 2, 2, 2, 2, 3];
        let lists = [
            vec![vec![(0, 0)], vec![], vec![(0, 0)]],
            vec![vec![], vec![], vec![]],
        ];
        let r = score(&stories, &lists)?;
        assert_eq!(r["bm25_win_tie_loss"], json!([0, 1, 1]));
        let at = &r["quality"]["tfidf"]["at_k"];
        assert_eq!(at[0]["map"], 0.5);
        assert_eq!(at[0]["map_all"], 1. / 6.);
        assert_eq!(at[1]["precision"], 0.5);
        assert_eq!(at[1]["recall"], 1. / 6.);
        assert_eq!(at[1]["ndcg"], 0.5 / (1.5 + 1. / 3_f64.log2()));
        Ok(())
    }
}
