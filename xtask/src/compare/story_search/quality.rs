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
    let (mut result, comparisons) = compare(stories, answers.each_ref(), METHODS)?;
    let bm25 = &comparisons[0];
    result["bm25_win_tie_loss"] = json!(bm25.win_tie_loss);
    result["ndcg_at_10_delta"] = json!(bm25.ndcg_at_10_delta);
    result["examples"] = json!(bm25.examples);
    Ok(result)
}

#[derive(Default)]
pub(super) struct Comparison {
    pub win_tie_loss: [usize; 3],
    pub ndcg_at_10_delta: f64,
    pub examples: [Value; 3],
}

// Score all methods together. Compare each subsequent method to the first,
// keeping *all* lists for the first query with each outcome.
pub(super) fn compare<const N: usize>(
    stories: &[u16],
    answers: [&Answers; N],
    methods: [&str; N],
) -> Result<(Value, Vec<Comparison>)> {
    ensure!(N >= 2 && answers.iter().all(|a| a.len() == stories.len() / 5));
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
    let mut metrics = methods.map(|_| {
        K.map(|k| AtK {
            k,
            ..AtK::default()
        })
    });
    let mut comparisons: Vec<_> = (1..N).map(|_| Comparison::default()).collect();
    for (q, &story) in queries.iter().enumerate() {
        let Some(&positives) = counts.get(&story) else {
            continue;
        };
        eligible += 1;
        let (n, sums) = per_story.entry(story).or_insert((0usize, [0.; N]));
        *n += 1;
        let mut scores = [0.; N];
        let relevant = answers.map(|lists| {
            lists[q]
                .iter()
                .map(|&(id, _)| catalog[id as usize] == story)
                .collect::<Vec<_>>()
        });
        for i in 0..N {
            for cutoff in &mut metrics[i] {
                scores[i] = cutoff.add(&relevant[i], positives);
            }
            sums[i] += scores[i];
        }
        for (other, comparison) in scores[1..].iter().zip(&mut comparisons) {
            let outcome = match other.total_cmp(&scores[0]) {
                Ordering::Greater => 0,
                Ordering::Equal => 1,
                Ordering::Less => 2,
            };
            comparison.win_tie_loss[outcome] += 1;
            if comparison.examples[outcome].is_null() {
                let ids = answers.map(|lists| lists[q].iter().map(|e| e.0).collect::<Vec<_>>());
                comparison.examples[outcome] = json!({"query_index":q,"positives":positives,
                    "catalog_ids":ids.as_slice(),"relevant":relevant.as_slice(),
                    "ndcg_at_10":scores.as_slice()});
            }
        }
    }
    ensure!(eligible > 0, "no query with a catalog match");
    let mut quality = json!({});
    for (i, method) in methods.into_iter().enumerate() {
        for cutoff in &mut metrics[i] {
            cutoff.finish(eligible);
        }
        let equal = per_story
            .values()
            .map(|(n, sum)| sum[i] / *n as f64)
            .sum::<f64>()
            / per_story.len() as f64;
        quality[method] = json!({"at_k":metrics[i],"equal_story_ndcg_at_10":equal});
    }
    for (comparison, scores) in comparisons.iter_mut().zip(&metrics[1..]) {
        comparison.ndcg_at_10_delta = scores[3].ndcg - metrics[0][3].ndcg;
    }
    Ok((
        json!({"catalog":catalog.len(),"queries":queries.len(),"eligible":eligible,
        "skipped":queries.len()-eligible, "catalog_stories":counts.len(),
        "eligible_stories":per_story.len(), "quality":quality}),
        comparisons,
    ))
}

// Count every list for coverage. Only skip queries without any available
// same-story article when scoring relevance. Both methods have the same
// ideal ranking, regardless of how many answers each one actually found.
#[derive(Default, Serialize)]
struct Filtered {
    matches: usize,
    empty_lists: usize,
    full_lists: usize,
    at_10: AtK,
}

pub(super) fn filtered(
    stories: &[u16],
    original: &Answers,
    exact: &Answers,
    stride: usize,
) -> Result<Value> {
    ensure!(stride > 0 && original.len() == exact.len() && exact.len() == stories.len() / 5);
    let mut catalog = Vec::new();
    let mut counts = BTreeMap::new();
    for (i, &story) in stories.iter().enumerate() {
        if !is_query(i) {
            if catalog.len().is_multiple_of(stride) {
                *counts.entry(story).or_insert(0usize) += 1;
            }
            catalog.push(story);
        }
    }
    let mut records = [(); 2].map(|_| Filtered {
        at_10: AtK {
            k: 10,
            ..AtK::default()
        },
        ..Filtered::default()
    });
    let mut eligible = 0;
    let mut comparison = [0usize; 3];
    let mut first_recovered = Value::Null;
    for (q, (all, hits)) in original.iter().zip(exact).enumerate() {
        let mut kept = 0;
        for hit in all.iter().filter(|h| (h.0 as usize).is_multiple_of(stride)) {
            ensure!(
                hits.get(kept) == Some(hit),
                "filtered top ten is not a prefix at query {q}"
            );
            kept += 1;
        }
        if let Some(&(id, bits)) = hits.get(kept) {
            ensure!(
                all.len() == 10 && (bits, !id) < (all[9].1, !all[9].0),
                "replacement outranks original cutoff at query {q}"
            );
        }
        let story = stories[5 * q + 4];
        let positives = counts.get(&story);
        let mut scores = [0.; 2];
        for (i, list) in [&hits[..kept], &hits[..]].into_iter().enumerate() {
            let r = &mut records[i];
            r.matches += list.len();
            r.empty_lists += usize::from(list.is_empty());
            r.full_lists += usize::from(list.len() == 10);
            if let Some(&n) = positives {
                let relevant: Vec<_> = list
                    .iter()
                    .map(|p| catalog[p.0 as usize] == story)
                    .collect();
                scores[i] = r.at_10.add(&relevant, n);
            }
        }
        if positives.is_some() {
            eligible += 1;
            // Illustrate the first query in file order that only gets a
            // same-story match when the remaining positions are filled.
            if first_recovered.is_null() && scores[0] == 0. && scores[1] > 0. {
                first_recovered = json!({
                    "query":q, "positives":positives, "kept":kept,
                    "original":all.iter().map(|p|p.0).collect::<Vec<_>>(),
                    "exact":hits.iter().map(|p|p.0).collect::<Vec<_>>(),
                    "relevant":hits.iter().map(|p|catalog[p.0 as usize]==story).collect::<Vec<_>>()
                });
            }
            let outcome = match scores[1].total_cmp(&scores[0]) {
                Ordering::Greater => 0,
                Ordering::Equal => 1,
                Ordering::Less => 2,
            };
            comparison[outcome] += 1;
        }
    }
    ensure!(eligible > 0, "no available same-story titles");
    for r in &mut records {
        r.at_10.finish(eligible);
    }
    Ok(json!({
        "eligible_queries":eligible, "skipped_queries":exact.len()-eligible,
        "shortcut":records[0], "exact":records[1], "exact_win_tie_loss":comparison,
        "first_recovered":first_recovered
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filtering_counts_empty_lists_and_unreturned_available_positives() -> Result<()> {
        // Four available titles (0, 3, 6, 9), two about the first story.
        // The third query has no available positive, but still returns a hit.
        let stories = [1, 2, 2, 2, 1, 2, 2, 1, 2, 1, 2, 2, 2, 2, 3];
        let all = vec![
            [1, 2, 3, 4, 5, 7, 8, 9, 10, 11]
                .into_iter()
                .map(|id| (id, 4))
                .collect(),
            vec![],
            vec![(0, 2)],
        ];
        let mut hits = vec![vec![(3, 4), (9, 4), (6, 3)], vec![], vec![(0, 2)]];
        let r = filtered(&stories, &all, &hits, 3)?;
        assert_eq!(r["exact"]["matches"], 4);
        assert_eq!(r["exact"]["empty_lists"], 1);
        assert_eq!(r["shortcut"]["at_10"]["recall"], 0.);
        assert_eq!(r["exact"]["at_10"]["recall"], 0.25);
        assert_eq!(r["skipped_queries"], 1);
        assert_eq!(r["exact_win_tie_loss"], json!([1, 1, 0]));
        assert_eq!(r["first_recovered"]["query"], 0);
        assert_eq!(r["first_recovered"]["kept"], 2);
        assert_eq!(
            r["first_recovered"]["relevant"],
            json!([false, false, true])
        );
        hits[0][2].1 = 5;
        assert!(filtered(&stories, &all, &hits, 3).is_err());
        hits[0].swap(0, 1);
        assert!(filtered(&stories, &all, &hits, 3).is_err());
        Ok(())
    }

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
