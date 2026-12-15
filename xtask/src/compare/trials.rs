//! Fresh-process comparisons of two CLI operations, optionally with a
//! historical control. Round zero warms each operation and is not archived.
use super::{orders, report::median};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Clone, Serialize, Deserialize)]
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
    pub(super) fn mode(&self) -> &str {
        &self.mode
    }

    pub(super) fn wall_seconds(&self) -> f64 {
        self.wall_seconds
    }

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

fn pairs<'a>(trials: &'a [Trial], before: &str, after: &str) -> Result<Vec<[&'a Trial; 2]>> {
    let select = |mode: &str| trials.iter().filter(|t| t.mode == mode).collect::<Vec<_>>();
    let a = select(before);
    let b = select(after);
    ensure!(a.len() == 6 && b.len() == 6, "missing paired timings");
    a.into_iter()
        .zip(b)
        .enumerate()
        .map(|(i, (x, y))| {
            ensure!(x.round == i + 1 && y.round == x.round, "unmatched pair");
            Ok([x, y])
        })
        .collect()
}

/// Each round in control / candidate order, even when the candidate ran first.
/// Used for charts that require all peak memory readings.
pub(super) fn series(trials: &[Trial], before: &str, after: &str) -> Result<Vec<[f64; 4]>> {
    pairs(trials, before, after)?
        .into_iter()
        .map(|[a, b]| {
            let peak = |t: &Trial| -> Result<f64> {
                Ok(t.peak_at_exit_bytes.context("missing peak RAM")? as f64 / 1_048_576.)
            };
            Ok([
                a.wall_seconds * 1e3,
                b.wall_seconds * 1e3,
                peak(a)?,
                peak(b)?,
            ])
        })
        .collect()
}

/// Median of six within-round changes, not a difference of group medians.
pub(super) fn paired_ms(trials: &[Trial], before: &str, after: &str) -> Result<(f64, usize)> {
    let mut changes: Vec<_> = pairs(trials, before, after)?
        .into_iter()
        .map(|[a, b]| (b.wall_seconds - a.wall_seconds) * 1e3)
        .collect();
    Ok((
        median(&mut changes),
        changes.iter().filter(|&&d| d < 0.).count(),
    ))
}

/// Keep unavailable RSS readings distinct from a measured zero change.
pub(super) fn paired_peak_mib(trials: &[Trial], before: &str, after: &str) -> Result<Option<f64>> {
    let deltas = pairs(trials, before, after)?
        .into_iter()
        .map(|[a, b]| {
            Some((b.peak_at_exit_bytes? as f64 - a.peak_at_exit_bytes? as f64) / 1_048_576.)
        })
        .collect::<Option<Vec<_>>>();
    Ok(deltas.map(|mut values| median(&mut values)))
}

/// Median wall ms and peak MiB. Don't take the median of partial RAM data.
pub(super) fn medians(trials: &[Trial], mode: &str) -> Option<(f64, String)> {
    let (wall, peak) = measurements(trials, mode)?;
    Some((wall, format_mib(peak)))
}

pub(super) fn format_mib(peak: Option<f64>) -> String {
    peak.map_or_else(|| "—".into(), |mib| format!("{mib:.2}"))
}

pub(super) fn measurements(trials: &[Trial], mode: &str) -> Option<(f64, Option<f64>)> {
    let matching = trials.iter().filter(|t| t.mode == mode);
    let mut wall: Vec<_> = matching.clone().map(|t| t.wall_seconds * 1e3).collect();
    if wall.is_empty() {
        return None;
    }
    let peak = matching
        .map(|t| t.peak_at_exit_bytes.map(|n| n as f64 / 1_048_576.))
        .collect::<Option<Vec<_>>>()
        .map(|mut v| median(&mut v));
    Some((median(&mut wall), peak))
}
