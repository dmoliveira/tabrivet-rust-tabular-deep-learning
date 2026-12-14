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
    modes: &'static [&'static str],
) -> impl Iterator<Item = (usize, &'static str)> {
    let n = modes.len();
    assert!(matches!(n, 2 | 3));
    let warm = modes.iter().map(|&mode| (0, mode));
    warm.chain(orders(n == 3).flat_map(move |(round, order)| {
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

pub(super) fn check(
    trials: &[Trial],
    schedule: impl IntoIterator<Item = (usize, &'static str)>,
) -> Result<()> {
    let mut timed = schedule.into_iter().filter(|(r, _)| *r != 0);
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

/// Median of six within-round changes, not a difference of group medians.
pub(super) fn paired_ms(trials: &[Trial], before: &str, after: &str) -> Result<(f64, usize)> {
    let times = |mode: &str| {
        trials
            .iter()
            .filter(|t| t.mode == mode)
            .map(|t| (t.round, t.wall_seconds))
            .collect::<Vec<_>>()
    };
    let a = times(before);
    let b = times(after);
    ensure!(a.len() == 6 && b.len() == 6, "missing paired timings");
    let mut changes = Vec::new();
    for ((round, x), (other, y)) in a.into_iter().zip(b) {
        ensure!(round == other, "unmatched pair");
        changes.push((y - x) * 1e3);
    }
    Ok((
        median(&mut changes),
        changes.iter().filter(|&&d| d < 0.).count(),
    ))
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
