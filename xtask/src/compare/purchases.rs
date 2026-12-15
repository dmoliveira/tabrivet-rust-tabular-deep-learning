//! Replay purchase studies from ordered IDs, including queries with no
//! future purchases. Each protocol supplies its own fixed policy order.
#[path = "../../../benchmarks/native/purchase_trace.rs"]
mod format;
mod pairs;
mod scores;
mod trace;

use super::valid_hash;
use anyhow::{Context, Result, ensure};
pub(super) use format::*;
use serde_json::{Value, json};
pub(super) use trace::read;

pub(super) const DRAWS: usize = 10_000;
pub(super) const SEED: u64 = 42;
pub(super) const INPUTS: [&str; 2] = ["examples/retail", "data/shopping/retail-full"];
pub(super) const WIDTHS: [usize; 2] = [128, 2877];

pub(super) fn hash(v: &Value) -> bool {
    v.as_str().is_some_and(valid_hash)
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
