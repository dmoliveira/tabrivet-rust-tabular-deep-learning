//! Fresh-process comparisons of two CLI operations, optionally with a
//! historical control. Round zero warms each operation and is not archived.
use super::{orders, report::median};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Serialize, Deserialize)]
pub(super) struct Trial {
    round: usize,
    mode: String,
    wall_seconds: f64,
    peak_at_exit_bytes: Option<u64>,
}

pub(super) fn schedule(
    modes: [&'static str; 3],
    previous: bool,
) -> impl Iterator<Item = (usize, &'static str)> {
    let n = if previous { 3 } else { 2 };
    let warm = modes.into_iter().take(n).map(|mode| (0, mode));
    warm.chain(orders(previous).flat_map(move |(round, order)| {
        order
            .into_iter()
            .take(n)
            .map(move |i| (round + 1, modes[i]))
    }))
}

impl Trial {
    pub(super) fn new(round: usize, mode: &str, job: &Value) -> Result<Self> {
        Ok(Self {
            round,
            mode: mode.into(),
            wall_seconds: job["wall_seconds"]
                .as_f64()
                .context("missing process time")?,
            peak_at_exit_bytes: job["peak_rss_bytes"].as_u64(),
        })
    }
}

pub(super) fn check(trials: &[Trial], modes: [&'static str; 3], previous: bool) -> Result<()> {
    let mut timed = schedule(modes, previous).filter(|(r, _)| *r != 0);
    for t in trials {
        ensure!(
            timed.next() == Some((t.round, t.mode.as_str()))
                && t.wall_seconds.is_finite()
                && t.wall_seconds > 0.
                && t.peak_at_exit_bytes != Some(0),
            "invalid trial for {} in round {}",
            t.mode,
            t.round
        );
    }
    ensure!(timed.next().is_none(), "incomplete timing schedule");
    Ok(())
}

/// Median wall ms and peak MiB. Don't take the median of partial RAM data.
pub(super) fn medians(trials: &[Trial], mode: &str) -> Option<(f64, String)> {
    let matching = trials.iter().filter(|t| t.mode == mode);
    let mut wall: Vec<_> = matching.clone().map(|t| t.wall_seconds * 1e3).collect();
    if wall.is_empty() {
        return None;
    }
    let peak = matching
        .map(|t| t.peak_at_exit_bytes.map(|n| n as f64 / 1_048_576.))
        .collect::<Option<Vec<_>>>()
        .map_or_else(|| "—".into(), |mut v| format!("{:.2}", median(&mut v)));
    Some((median(&mut wall), peak))
}
