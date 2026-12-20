//! Replay purchase studies from ordered IDs, including queries with no
//! future purchases. Each protocol supplies its own fixed policy order.
#[path = "../../../benchmarks/native/purchase_trace.rs"]
mod format;
mod pairs;
mod scores;
mod trace;

use super::{buyer_design::Cohort, report::median, valid_hash};
use anyhow::{Context, Result, ensure};
pub(super) use format::*;
use serde_json::{Value, json};
pub(super) use trace::{read, read_lists};

pub(super) const DRAWS: usize = 10_000;
pub(super) const SEED: u64 = 42;
pub(super) const INPUTS: [&str; 2] = ["examples/retail", "data/shopping/retail-full"];
// INPUTS is also part of the archived reference. Resolve the local path
// only when opening a file or launching a fresh worker.
pub(super) fn input_dir(catalog: usize) -> Result<std::path::PathBuf> {
    match INPUTS[catalog].strip_prefix("data/") {
        Some(relative) => crate::datasets::directory(None, relative),
        None => Ok(INPUTS[catalog].into()),
    }
}
pub(super) const WIDTHS: [usize; 2] = [128, 2877];
pub(super) const GRAPH_CASES: [(usize, Cohort); 4] = [
    (0, Cohort::All),
    (0, Cohort::Incoming),
    (1, Cohort::All),
    (1, Cohort::Incoming),
];

pub(super) fn hash(v: &Value) -> bool {
    v.as_str().is_some_and(valid_hash)
}

/// The full earlier population is independent of the retrieval method.
/// Incoming refers to odd shopper IDs, not row positions in a snapshot.
pub(super) fn check_cohort<const N: usize, const M: usize>(
    rows: &[Query<N>],
    population: &[Query<M>],
    cohort: Cohort,
) -> Result<()> {
    let expected = population
        .iter()
        .filter(|q| cohort == Cohort::All || q.shopper % 2 == 1);
    ensure!(
        rows.iter()
            .map(|q| (q.shopper, q.gap, &q.history, &q.labels))
            .eq(expected.map(|q| (q.shopper, q.gap, &q.history, &q.labels))),
        "changed shopper IDs, inactivity, history or labels"
    );
    Ok(())
}

/// The primary treatment and control are always at positions 1 and 0.
/// Also report a matched-length comparison and the two inactivity slices.
pub(super) fn analyze<const N: usize>(
    rows: &[Query<N>],
    width: usize,
    w: &Value,
    methods: [&'static str; N],
    contrasts: &[[usize; 2]],
) -> Result<Value> {
    let buyers = scores::verify(rows, width, w, methods)?;
    let pairs = pairs::analyze(&buyers, methods, contrasts)?;
    let different_lengths = rows
        .iter()
        .filter(|q| q.lists[0].ids.len() != q.lists[1].ids.len())
        .count();
    Ok(json!({
        "products":width, "shoppers":rows.len(), "buyers":buyers.len(),
        "different_lengths":different_lengths, "pairs":pairs,
    }))
}

pub(super) fn quality(contrast: &Value) -> Result<Value> {
    let ndcg = &contrast["ndcg10"];
    Ok(json!({
        "gain_at_least_0_003": ndcg["mean_delta"].as_f64().context("gain")? >= 0.003,
        "positive_lower_bound": ndcg["ci95"][0].as_f64().context("NDCG lower bound")? > 0.,
        "recall_margin": contrast["recall50"]["ci95"][0].as_f64().context("recall lower bound")? >= -0.005,
        "new_hit_buyers": contrast["gained_first_new"][0].as_u64().context("gains")?
            >= contrast["lost_all_new"][0].as_u64().context("losses")?,
    }))
}

pub(super) fn passes(checks: &Value) -> bool {
    checks
        .as_object()
        .is_some_and(|m| !m.is_empty() && m.values().all(|v| v == true))
}

fn range(mut v: Vec<f64>) -> Value {
    let mid = median(&mut v);
    json!({"median":mid,"min":v[0],"max":v[v.len()-1]})
}

/// After validating the full schedule, take [count, candidate] in each
/// measured round. Missing peaks stay unavailable, even in a single pair.
pub(super) fn cost_ranges(candidate: &str, pairs: impl Iterator<Item = [Option<f64>; 2]>) -> Value {
    let mut before = vec![];
    let mut after = vec![];
    let mut deltas = vec![];
    let mut changes = vec![];
    for pair in pairs {
        let [Some(a), Some(b)] = pair else {
            return Value::Null;
        };
        before.push(a);
        after.push(b);
        deltas.push(b - a);
        changes.push((b - a) * 100. / a);
    }
    let lower = deltas.iter().filter(|&&x| x < 0.).count();
    json!({
        "count":range(before), (candidate):range(after), "lower":lower,
        "paired":range(deltas), "paired_pct":range(changes),
    })
}

pub(super) fn cost_checks(out: &Value) -> Value {
    let below = |field: &str| {
        out[field]["paired_pct"]["median"]
            .as_f64()
            .map(|x| x <= 10.)
    };
    json!({
        "wall":below("wall_ms"), "p95":below("p95_us"),
        "peak":out["peak_mib"]["paired"]["median"].as_f64().map(|x| x <= 3.),
    })
}
