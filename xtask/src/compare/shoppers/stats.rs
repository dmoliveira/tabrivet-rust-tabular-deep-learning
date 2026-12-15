//! Paired Online Retail ranking analysis. Predictions are positional: native
//! `predict` writes only `score`, so the caller owns model and input identity.
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use csv::{Reader, StringRecord};
use serde_json::{Value, json};

use super::SEEDS;
const N: usize = 128;
const K: usize = 10;
const HEADER: &str = "query,item,buyers,recent_buyers,days,distinct_items,similarity,co_purchase,days_since,bought,vote10,vote50,vote200";
const METRICS: [&str; 5] = ["ndcg", "mrr", "items", "any", "first"];
type Metrics = [f64; METRICS.len()];
type Pair = [Metrics; 2];

struct Query {
    cutoff: u32,
    id: u64,
    history: u128,
    bought: u128,
    days: [u32; N],
    vote: [f32; N],
    listed: usize,
}

fn read_queries(path: &Path, mut visit: impl FnMut(Query) -> Result<()>) -> Result<()> {
    let mut reader = Reader::from_path(path)?;
    ensure!(
        reader.headers()?.iter().eq(HEADER.split(',')),
        "unexpected header"
    );
    let mut row = StringRecord::new();
    let mut previous = None;
    while reader.read_record(&mut row)? {
        let key = row[0].to_owned();
        let (day, shopper) = key.split_once('-').context("missing cutoff or shopper")?;
        let cutoff = day.parse()?;
        let id = shopper.parse()?;
        ensure!(key == format!("{cutoff:010}-{id:020}"), "invalid key {key}");
        ensure!(
            previous < Some((cutoff, id)),
            "duplicate or unordered query {key}"
        );
        previous = Some((cutoff, id));
        let distinct: u32 = row[5].parse()?;
        let mut q = Query {
            cutoff,
            id,
            history: 0,
            bought: 0,
            days: [0; N],
            vote: [0.; N],
            listed: 0,
        };
        for i in 0..N {
            if i > 0 {
                ensure!(reader.read_record(&mut row)?, "truncated query {key}");
            }
            ensure!(
                row[0] == key && row[1].parse::<usize>()? == i,
                "expected {key} item {i}"
            );
            ensure!(
                row[5].parse::<u32>()? == distinct,
                "inconsistent distinct_items at {key}"
            );
            let days: f64 = row[4].parse()?;
            ensure!(
                (0.0..=cutoff as f64).contains(&days) && days.fract() == 0.,
                "bad days at {key}/{i}"
            );
            q.days[i] = days as u32;
            if days > 0. {
                q.history |= 1 << i;
            }
            match &row[9] {
                "0" => (),
                "1" => q.bought |= 1 << i,
                _ => anyhow::bail!("nonbinary bought at {key}/{i}"),
            }
            q.vote[i] = row[12].parse()?;
            ensure!((0.0..=1.0).contains(&q.vote[i]), "bad vote200 at {key}/{i}");
        }
        ensure!(
            distinct > 0 && q.history.count_ones() == distinct,
            "bad history at {key}"
        );
        visit(q)?;
    }
    ensure!(previous.is_some(), "empty input");
    Ok(())
}

fn queries(train: &Path, labeled: &Path) -> Result<Vec<Query>> {
    let mut prior = BTreeMap::<u64, (usize, u128)>::new();
    let mut last = 0;
    read_queries(train, |q| {
        last = q.cutoff;
        let (count, required) = prior.entry(q.id).or_default();
        ensure!(
            *required & !q.history == 0,
            "inconsistent training history for {}",
            q.id
        );
        *count += 1;
        *required = q.history | q.bought;
        Ok(())
    })
    .with_context(|| train.display().to_string())?;

    let mut out: Vec<Query> = Vec::new();
    read_queries(labeled, |mut q| {
        ensure!(
            q.cutoff > last && out.first().is_none_or(|p| p.cutoff == q.cutoff),
            "expected one evaluation cutoff after {last}"
        );
        if let Some((count, required)) = prior.remove(&q.id) {
            ensure!(
                required & !q.history == 0,
                "inconsistent labeled history for {}",
                q.id
            );
            q.listed = count;
        }
        out.push(q);
        Ok(())
    })
    .with_context(|| labeled.display().to_string())?;
    ensure!(
        prior.is_empty(),
        "{} training shoppers missing from labeled input",
        prior.len()
    );
    Ok(out)
}

struct Ranking {
    score: [f64; N],
    rank: [usize; N],
}

fn rankings(path: &Path, count: usize) -> Result<Vec<Ranking>> {
    let mut reader = Reader::from_path(path)?;
    ensure!(
        reader.headers()?.iter().eq(["score"]),
        "expected score header"
    );
    let mut row = StringRecord::new();
    let mut lists = Vec::with_capacity(count);
    for list in 0..count {
        let mut score = [0.; N];
        for (i, s) in score.iter_mut().enumerate() {
            let line = list * N + i + 2;
            ensure!(
                reader.read_record(&mut row)?,
                "missing score at line {line}"
            );
            *s = row[0]
                .parse::<f64>()
                .with_context(|| format!("line {line}"))?;
            ensure!(s.is_finite(), "nonfinite score at line {line}");
        }
        let mut order: [usize; N] = std::array::from_fn(|i| i);
        // Stable descending, including ties between signed zeros.
        order.sort_by(|&i, &j| score[j].partial_cmp(&score[i]).unwrap());
        let mut rank = [0; N];
        for (pos, i) in order.into_iter().enumerate() {
            rank[i] = pos + 1;
        }
        lists.push(Ranking { score, rank });
    }
    ensure!(
        !reader.read_record(&mut row)?,
        "extra scores after {} rows",
        count * N
    );
    Ok(lists)
}

impl Ranking {
    fn metrics(&self, bought: u128) -> Metrics {
        let mut hits = [false; K];
        let mut first = N;
        for (i, &r) in self.rank.iter().enumerate() {
            if bought & (1 << i) != 0 {
                first = first.min(r);
                if r <= K {
                    hits[r - 1] = true;
                }
            }
        }
        let discount = |i: usize| 1. / ((i + 2) as f64).log2();
        let ideal: f64 = (0..K.min(bought.count_ones() as usize)).map(discount).sum();
        let dcg: f64 = (0..K).filter(|&i| hits[i]).map(discount).sum();
        let items = hits.into_iter().filter(|&h| h).count();
        [
            dcg / ideal,
            if items > 0 { 1. / first as f64 } else { 0. },
            items as f64,
            f64::from(items > 0),
            first as f64,
        ]
    }
}

const REPS: usize = 20_000;
const STATE: u64 = 0x243_304_200;

// SplitMix64 with rejection so every index has the same multiplicity.
fn draw(state: &mut u64, n: u64, limit: u64) -> usize {
    loop {
        *state = state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^= z >> 31;
        if z < limit {
            return (z % n) as usize;
        }
    }
}

// Reset for each group. Every draw carries all metrics of one shopper's
// three-seed mean difference; rows retain ascending shopper order.
fn bootstrap(rows: &[Pair]) -> [[f64; 2]; METRICS.len()] {
    let deltas: Vec<Metrics> = rows
        .iter()
        .map(|[a, b]| std::array::from_fn(|i| b[i] - a[i]))
        .collect();
    let n = rows.len() as u64;
    let limit = u64::MAX - u64::MAX % n;
    let mut state = STATE;
    let mut samples = Vec::with_capacity(REPS);
    for _ in 0..REPS {
        let mut total = [0.; METRICS.len()];
        for _ in 0..n {
            let idx = draw(&mut state, n, limit);
            for (sum, d) in total.iter_mut().zip(deltas[idx]) {
                *sum += d;
            }
        }
        samples.push(total.map(|x| x / n as f64));
    }
    std::array::from_fn(|i| {
        let mut values: Vec<_> = samples.iter().map(|s| s[i]).collect();
        values.sort_unstable_by(f64::total_cmp);
        [0.025, 0.975].map(|p| {
            let x = p * (REPS - 1) as f64;
            let j = x as usize;
            values[j] + x.fract() * (values[j + 1] - values[j])
        })
    })
}

// Indices are better/equal/worse, including the lower-is-better first rank.
fn outcome([a, b]: &Pair, i: usize) -> usize {
    let d = if METRICS[i] == "first" {
        a[i] - b[i]
    } else {
        b[i] - a[i]
    };
    if d.abs() <= 1e-12 {
        1
    } else if d > 0. {
        0
    } else {
        2
    }
}

fn summary(rows: &[Pair], intervals: bool) -> Value {
    let ci = intervals.then(|| bootstrap(rows));
    let mut result = json!({"n":rows.len()});
    for (i, name) in METRICS.iter().enumerate() {
        let mut sums = [0.; 2];
        let mut bew = [0usize; 3];
        for pair in rows {
            for (sum, values) in sums.iter_mut().zip(pair) {
                *sum += values[i];
            }
            bew[outcome(pair, i)] += 1;
        }
        let [base, k200] = sums.map(|v| v / rows.len() as f64);
        let mut metric = json!({"base":base,"k200":k200,"delta":k200-base,"bew":bew});
        if let Some(ci) = &ci {
            metric["ci95"] = json!(ci[i]);
        }
        if !intervals && matches!(*name, "items" | "any") {
            metric["counts"] = json!(sums.map(|s| s as usize));
        }
        if *name == "ndcg" {
            result["score"] = json!([1. - base, 1. - k200]);
        }
        result[*name] = metric;
    }
    result
}

#[derive(Default)]
struct Moves {
    direction: [usize; 3],
    entered: usize,
    exited: usize,
}

#[derive(Default)]
struct Lists {
    rows: Vec<Pair>,
    changed: usize,
    moves: [Moves; 2],
}

impl Lists {
    fn add(&mut self, q: &Query, [a, b]: [&Ranking; 2], metrics: Pair) {
        self.rows.push(metrics);
        let mut changed = false;
        for i in 0..N {
            let (x, y) = (a.rank[i], b.rank[i]);
            changed |= (x <= K) != (y <= K);
            if q.bought & (1 << i) != 0 {
                let m = &mut self.moves[usize::from(q.days[i] > 0)];
                let direction = match y.cmp(&x) {
                    std::cmp::Ordering::Less => 0,
                    std::cmp::Ordering::Equal => 1,
                    std::cmp::Ordering::Greater => 2,
                };
                m.direction[direction] += 1;
                m.entered += usize::from(x > K && y <= K);
                m.exited += usize::from(x <= K && y > K);
            }
        }
        self.changed += usize::from(changed);
    }

    fn report(&self) -> Value {
        let mut result = summary(&self.rows, false);
        result["changed_top10"] = json!(self.changed);
        for (name, m) in ["new", "repeat"].into_iter().zip(&self.moves) {
            result["purchases"][name] = json!({
                "up_same_down":m.direction,"entered":m.entered,"exited":m.exited
            });
        }
        result
    }
}

fn walkthrough(q: &Query, queries: &[Query], ranks: [[&Ranking; 2]; 3]) -> Result<Value> {
    // All prior shoppers, including those without any positive label.
    let mut peers = Vec::new();
    for other in queries {
        let common = (q.history & other.history).count_ones();
        if other.id != q.id && common > 0 {
            peers.push((other, common, other.history.count_ones()));
        }
    }
    // Target history size cancels when comparing squared cosines.
    peers.sort_unstable_by(|&(a, x, m), &(b, y, n)| {
        (y * y * m).cmp(&(x * x * n)).then(a.id.cmp(&b.id))
    });
    let history = q.history.count_ones();
    let mut total = 0.;
    let mut mass = [0.; N];
    let mut buyers = [0usize; N];
    for &(peer, common, size) in peers.iter().take(200) {
        let weight = common as f64 / ((history * size) as f64).sqrt();
        total += weight;
        for i in 0..N {
            if peer.days[i] > 0 {
                mass[i] += weight;
                buyers[i] += 1;
            }
        }
    }
    let mut items = Vec::new();
    for i in 0..N {
        let vote = if total > 0. {
            (mass[i] / total) as f32
        } else {
            0.
        };
        ensure!(
            (vote - q.vote[i]).abs() <= 1e-7,
            "vote200 mismatch at {}/{i}",
            q.id
        );
        let bought = q.bought & (1 << i) != 0;
        if bought || ranks[0].iter().any(|r| r.rank[i] <= 20) {
            items.push(json!({
                "item":i,"bought":bought,"days":q.days[i],"vote200":q.vote[i],
                "peer_buyers":buyers[i],"buyer_mass":mass[i],
                "ranks":ranks.map(|pair| pair.map(|r| r.rank[i])),
                "scores":ranks.map(|pair| pair.map(|r| r.score[i])),
            }));
        }
    }
    Ok(json!({
        "shopper":q.id,"history":history,"train_queries":q.listed,
        "positive_peers":peers.len(),"retained":peers.len().min(200),"total_mass":total,
        "items":items
    }))
}

/// One labeled cutoff, six native score files: [base, k200] for 42, 7, 123.
pub(super) fn analyze(
    train: &Path,
    labeled: &Path,
    predictions: &[[PathBuf; 2]; 3],
) -> Result<Value> {
    let queries = queries(train, labeled)?;
    let read =
        |path: &Path| rankings(path, queries.len()).with_context(|| path.display().to_string());
    let fits = predictions
        .iter()
        .map(|[a, b]| Ok([read(a)?, read(b)?]))
        .collect::<Result<Vec<_>>>()?;
    let mut lists = SEEDS.map(|_| Lists::default());
    let mut pooled = Lists::default();
    let mut shoppers = Vec::new();
    let mut groups = BTreeMap::<String, Vec<Pair>>::new();
    let mut patterns = [[0usize; 4]; 2];
    let mut examples = json!({"gain":null,"loss":null});
    let mut positives = 0;
    for (index, q) in queries.iter().enumerate() {
        if q.bought == 0 {
            continue;
        }
        positives += q.bought.count_ones();
        let ranks = std::array::from_fn(|s| fits[s].each_ref().map(|fit| &fit[index]));
        let pairs = ranks.map(|pair| pair.map(|r| r.metrics(q.bought)));
        for s in 0..SEEDS.len() {
            lists[s].add(q, ranks[s], pairs[s]);
            pooled.add(q, ranks[s], pairs[s]);
        }
        for (i, counts) in patterns.iter_mut().enumerate() {
            let signs = pairs.each_ref().map(|pair| outcome(pair, i));
            if signs[0] == signs[1] && signs[1] == signs[2] {
                counts[signs[0]] += 1;
            } else if signs.contains(&0) && signs.contains(&2) {
                counts[3] += 1;
            }
        }
        if q.bought.count_ones() == 1 {
            let item = q.bought.trailing_zeros() as usize;
            let [a, b] = ranks[0].map(|r| r.rank[item] <= K);
            let key = if b { "gain" } else { "loss" };
            if a != b && examples[key].is_null() {
                examples[key] = walkthrough(q, &queries, ranks)?;
            }
        }
        let mean: Pair = std::array::from_fn(|m| {
            std::array::from_fn(|i| {
                pairs.iter().map(|pair| pair[m][i]).sum::<f64>() / SEEDS.len() as f64
            })
        });
        shoppers.push(mean);
        let listed = if q.listed > 0 { "listed" } else { "unlisted" };
        let history = match q.history.count_ones() {
            1..=5 => "history1-5",
            6..=15 => "history6-15",
            _ => "history16+",
        };
        for name in [
            listed.to_owned(),
            history.to_owned(),
            format!("{listed}_{history}"),
        ] {
            groups.entry(name).or_default().push(mean);
        }
    }
    ensure!(!shoppers.is_empty(), "no labeled shoppers with purchases");
    let mut seeds = Value::Object(Default::default());
    for (seed, data) in SEEDS.into_iter().zip(lists) {
        seeds[seed.to_string()] = data.report();
    }
    let subgroups: BTreeMap<_, _> = groups
        .iter()
        .map(|(name, rows)| (name, summary(rows, true)))
        .collect();
    Ok(json!({
        "cutoff":queries[0].cutoff,"queries":queries.len(),"eligible":shoppers.len(),
        "purchased_items":positives,"seed_order":SEEDS,"model_order":["base","k200"],
        "bootstrap":{"replicates":REPS,"splitmix64_state":STATE},
        "seeds":seeds,"pooled":pooled.report(),"shopper":summary(&shoppers,true),
        "seed_patterns":{"ndcg":patterns[0],"mrr":patterns[1]},
        "subgroups":subgroups,"walkthroughs":examples
    }))
}
