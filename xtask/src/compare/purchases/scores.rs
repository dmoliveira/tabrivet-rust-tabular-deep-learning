//! Reconstruct the two ranked prefixes from ordered IDs and binary labels.
//! This replay deliberately needs neither a TabRivet build nor a fitted graph.
use super::*;

const LIMITS: [usize; 2] = [10, POOL];

#[derive(Clone, Copy, Default)]
pub(super) struct Outcome {
    pub metrics: [f64; 2],
    pub repeats: [i64; 2],
    pub new: [i64; 2],
}

#[derive(Clone, Copy, Default)]
struct Prefix {
    returned: usize,
    repeat: usize,
    new: usize,
    first: usize,
    ndcg: f64,
    average_precision: f64,
}

impl Prefix {
    fn hits(&self) -> usize {
        self.repeat + self.new
    }
}

// A product missing from the list is still part of the ideal ranking.
fn prefixes<const N: usize>(q: &Query<N>, ids: &[u32]) -> [Prefix; 2] {
    let discount = |i: usize| 1. / ((i + 2) as f64).log2();
    let mut out = Prefix::default();
    let mut dcg = 0.;
    let mut precision_sum = 0.;
    LIMITS.map(|k| {
        let returned = ids.len().min(k);
        for (i, id) in ids.iter().enumerate().take(returned).skip(out.returned) {
            if q.labels.binary_search(id).is_err() {
                continue;
            }
            dcg += discount(i);
            if out.first == 0 {
                out.first = i + 1;
            }
            if q.history.binary_search(id).is_ok() {
                out.repeat += 1;
            } else {
                out.new += 1;
            }
            precision_sum += out.hits() as f64 / (i + 1) as f64;
        }
        let ideal: f64 = (0..k.min(q.labels.len())).map(discount).sum();
        out.ndcg = dcg / ideal;
        out.average_precision = precision_sum / k.min(q.labels.len()) as f64;
        out.returned = returned;
        out
    })
}

fn outcome(scores: [Prefix; 2], positives: usize) -> Outcome {
    Outcome {
        metrics: [scores[0].ndcg, scores[1].hits() as f64 / positives as f64],
        repeats: scores.map(|x| x.repeat as i64),
        new: scores.map(|x| x.new as i64),
    }
}

pub(super) fn shortened<const N: usize>(q: &Query<N>, ids: &[u32]) -> Outcome {
    outcome(prefixes(q, ids), q.labels.len())
}

#[derive(Default)]
struct Totals {
    shown: usize,
    short: usize,
    seen: Vec<bool>,
    returned: usize,
    repeat: usize,
    new: usize,
    any: usize,
    any_repeat: usize,
    any_new: usize,
    precision: f64,
    recall: f64,
    ndcg: f64,
    mrr: f64,
    map: f64,
}

fn close(v: &Value, x: f64) -> bool {
    v.as_f64().is_some_and(|y| (x - y).abs() <= 1e-12)
}

impl Totals {
    fn add(&mut self, s: Prefix, positives: usize) {
        self.returned += s.returned;
        self.repeat += s.repeat;
        self.new += s.new;
        self.any += usize::from(s.first > 0);
        self.any_repeat += usize::from(s.repeat > 0);
        self.any_new += usize::from(s.new > 0);
        self.ndcg += s.ndcg;
        self.map += s.average_precision;
        self.precision += s.hits() as f64 / s.returned.max(1) as f64;
        self.recall += s.hits() as f64 / positives as f64;
        if s.first != 0 {
            self.mrr += 1. / s.first as f64;
        }
    }

    fn check(&self, report: &Value, buyers: usize, j: usize) -> Result<()> {
        let k = LIMITS[j];
        let quality = &report["recommendations"];
        let shown = &quality["exposure"][j];
        let r = &quality["ranking"]["at_k"][j];
        let d = &report["at_k"][j];
        let distinct = self.seen.iter().filter(|&&x| x).count();
        let n = buyers as f64;
        ensure!(
            shown["k"] == k
                && r["k"] == k
                && d["k"] == k
                && shown["distinct_items"] == distinct
                && shown["returned"] == self.shown
                && shown["lists_shorter_than_k"] == self.short
                && close(
                    &shown["catalog_coverage"],
                    distinct as f64 / self.seen.len() as f64
                )
                && r["returned"] == self.returned
                && r["hits"] == self.repeat + self.new
                && r["groups_with_hit"] == self.any
                && close(&r["hit_rate"], self.any as f64 / n)
                && close(&r["precision"], self.precision / n)
                && close(&r["recall"], self.recall / n)
                && close(&r["ndcg"], self.ndcg / n)
                && close(&r["mrr"], self.mrr / n)
                // Older purchase reports predate MAP.
                && r.get("map").is_none_or(|v| close(v, self.map / n))
                && d["repeat_hits"] == self.repeat
                && d["new_hits"] == self.new
                && d["groups_with_repeat_hit"] == self.any_repeat
                && d["groups_with_new_hit"] == self.any_new,
            "incorrect exposure, ranking or discovery at {k}"
        );
        Ok(())
    }
}

pub(super) struct Buyer<'a, const N: usize> {
    pub query: &'a Query<N>,
    pub scores: [Outcome; N],
}

pub(super) fn verify<'a, const N: usize>(
    rows: &'a [Query<N>],
    width: usize,
    w: &Value,
    methods: [&'static str; N],
) -> Result<Vec<Buyer<'a, N>>> {
    let mut totals: [[Totals; 2]; N] = std::array::from_fn(|_| {
        LIMITS.map(|_| Totals {
            seen: vec![false; width],
            ..Default::default()
        })
    });
    let mut buyers = vec![];
    let mut positives = 0;
    let mut repeats = 0;
    for q in rows {
        let n = q.labels.len();
        positives += n;
        repeats += q
            .labels
            .iter()
            .filter(|id| q.history.binary_search(id).is_ok())
            .count();
        let mut scores = [Outcome::default(); N];
        for (
            i,
            List {
                ids,
                scores: stored,
            },
        ) in q.lists.iter().enumerate()
        {
            for (a, k) in totals[i].iter_mut().zip(LIMITS) {
                a.shown += ids.len().min(k);
                a.short += usize::from(ids.len() < k);
                for &id in ids.iter().take(k) {
                    a.seen[id as usize] = true;
                }
            }
            if let Some(metrics) = stored {
                let prefixes = prefixes(q, ids);
                let mut found = outcome(prefixes, n);
                ensure!(
                    found
                        .metrics
                        .iter()
                        .zip(metrics)
                        .all(|(x, y)| (x - y).abs() <= 1e-12),
                    "different {} scores for shopper {}",
                    methods[i],
                    q.shopper
                );
                // Use the verified worker values for bit-stable resampling
                // across libm implementations of log2.
                found.metrics = *metrics;
                scores[i] = found;
                for (a, s) in totals[i].iter_mut().zip(prefixes) {
                    a.add(s, n);
                }
            }
        }
        if n > 0 {
            buyers.push(Buyer { query: q, scores });
        }
    }
    for (name, both) in methods.into_iter().zip(totals) {
        let report = &w["methods"][name]["report"];
        let ranking = &report["recommendations"]["ranking"];
        ensure!(
            report["recommendations"]["catalog_size"] == width
                && ranking["kind"] == "ranking"
                && ranking["groups"] == rows.len()
                && ranking["skipped_zero_gain"] == rows.len() - buyers.len()
                && ranking["rows"] == both[1].shown
                && ranking["positive_rows"] == positives
                && ranking["ndcg_at_10"] == ranking["at_k"][0]["ndcg"]
                && ranking["mrr_at_10"] == ranking["at_k"][0]["mrr"]
                && report["repeat_positives"] == repeats
                && report["new_positives"] == positives - repeats,
            "{name}: inconsistent ranking population"
        );
        for (i, a) in both.iter().enumerate() {
            a.check(report, buyers.len(), i).context(name)?;
        }
    }
    Ok(buyers)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matching_lengths_keeps_the_full_ideal_and_a_missed_product() {
        let q = Query::<2> {
            shopper: 17,
            gap: 2,
            history: vec![1],
            labels: vec![1, 4],
            lists: std::array::from_fn(|_| List {
                ids: vec![],
                scores: None,
            }),
        };
        let clipped = shortened(&q, &[4]);
        assert_eq!(clipped.metrics, [1. / (1. + 1. / 3f64.log2()), 0.5]);
        assert_eq!((clipped.repeats, clipped.new), ([0; 2], [1; 2]));
        assert_eq!(shortened(&q, &[]).metrics, [0.; 2]);
        assert_eq!(shortened(&q, &[4, 1]).metrics, [1.; 2]);
    }
}
