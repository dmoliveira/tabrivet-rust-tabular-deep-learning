//! Fresh-process comparisons of two CLI operations, optionally with a
//! historical control. Round zero warms each operation and is never timed
//! in summaries, even when its identity is archived for verification.
pub(super) mod costs;

use super::{orders, report::median};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub(super) const SIDES: [&str; 2] = ["previous", "current"];

#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Trial {
    round: usize,
    mode: String,
    wall_seconds: f64,
    // An unavailable counter is explicit null. A misspelled or omitted
    // field should not silently turn an observation into missing data.
    #[serde(deserialize_with = "Option::deserialize")]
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

    pub(super) fn peak_at_exit_bytes(&self) -> Option<u64> {
        self.peak_at_exit_bytes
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
    check_order(trials, schedule.into_iter().filter(|(r, _)| *r != 0))
}

pub(super) fn check_order(
    trials: &[Trial],
    mut timed: impl Iterator<Item = (usize, &'static str)>,
) -> Result<()> {
    for t in trials {
        ensure!(
            timed.next() == Some((t.round, t.mode.as_str()))
                && std::time::Duration::try_from_secs_f64(t.wall_seconds).is_ok()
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

pub(super) struct Medians {
    pub operation_ms: f64,
    pub wall_ms: f64,
    pub peak_mib: Option<f64>,
}

/// Six paired measurements for the manual, always in control/candidate order.
#[derive(Serialize)]
pub(crate) struct Metric {
    pairs: [[f64; 2]; 6],
    pub previous: f64,
    pub current: f64,
    pub paired_delta: f64,
    pub wins: usize,
}

pub(super) fn metric(pairs: [[f64; 2]; 6], higher: bool) -> Metric {
    let mut changes = pairs.map(|[a, b]| b - a);
    Metric {
        pairs,
        previous: median(&mut pairs.map(|p| p[0])),
        current: median(&mut pairs.map(|p| p[1])),
        paired_delta: median(&mut changes),
        wins: changes
            .iter()
            .filter(|&&d| if higher { d > 0. } else { d < 0. })
            .count(),
    }
}

pub(super) struct Comparison {
    pub previous: Medians,
    pub current: Medians,
    pub paired_ms: f64,
    pub faster: usize,
    pub paired_wall_ms: f64,
    pub wall_faster: usize,
    pub paired_peak_mib: Option<f64>,
    pub lower_peak: Option<usize>,
}

impl Comparison {
    pub fn print(&self, operation: &str) {
        let (scale, unit) = if self.previous.operation_ms.max(self.current.operation_ms) < 0.1 {
            (1000., "µs")
        } else {
            (1., "ms")
        };
        for (side, m) in SIDES.into_iter().zip([&self.previous, &self.current]) {
            println!(
                "  {side}: {operation} {:.2} {unit} · wall {:.2} ms · peak {} MiB",
                m.operation_ms * scale,
                m.wall_ms,
                format_mib(m.peak_mib)
            );
        }
        println!(
            "  paired Δ {operation} {:+.2} {unit} ({}/6 faster) · wall {:+.2} ms ({}/6 faster) · peak {} MiB",
            self.paired_ms * scale,
            self.faster,
            self.paired_wall_ms,
            self.wall_faster,
            self.paired_peak_mib
                .map_or_else(|| "—".into(), |v| format!("{v:+.2}"))
        );
    }
}

/// Retain the two warm-ups for output checks, exclude them from every statistic.
pub(super) fn compare<'a>(
    observations: impl Iterator<Item = (&'a Trial, f64)>,
) -> Result<Comparison> {
    compare_pair(observations, &SIDES, SIDES)
}

/// Validate the complete two- or three-way order, then compare two
/// operations paired within each round, regardless of execution order.
pub(super) fn compare_pair<'a>(
    observations: impl Iterator<Item = (&'a Trial, f64)>,
    modes: &'static [&'static str],
    [a, b]: [&str; 2],
) -> Result<Comparison> {
    ensure!(
        a != b && modes.contains(&a) && modes.contains(&b),
        "invalid pair"
    );
    let mut trials = vec![];
    let mut operations = [vec![], vec![]];
    for (trial, seconds) in observations {
        ensure!(
            seconds > 0. && seconds <= trial.wall_seconds,
            "invalid operation time"
        );
        trials.push(trial.clone());
        if trial.round != 0 && (trial.mode == a || trial.mode == b) {
            operations[usize::from(trial.mode == b)].push(seconds * 1e3);
        }
    }
    check_order(&trials, schedule(modes))?;
    let timed = &trials[modes.len()..];
    let [mut before, mut after] = operations;
    let mut changes: Vec<_> = after.iter().zip(&before).map(|(b, a)| b - a).collect();
    let summary = |side: &str, times: &mut [f64]| -> Result<Medians> {
        let (wall_ms, peak_mib) = measurements(timed, side).context("missing measurements")?;
        Ok(Medians {
            operation_ms: median(times),
            wall_ms,
            peak_mib,
        })
    };
    let (paired_wall_ms, wall_faster) = paired_ms(timed, a, b)?;
    let peaks = peak_changes(timed, a, b)?;
    Ok(Comparison {
        previous: summary(a, &mut before)?,
        current: summary(b, &mut after)?,
        paired_ms: median(&mut changes),
        faster: changes.iter().filter(|&&v| v < 0.).count(),
        paired_wall_ms,
        wall_faster,
        lower_peak: peaks
            .as_ref()
            .map(|v| v.iter().filter(|&&x| x < 0.).count()),
        paired_peak_mib: peaks.map(|mut v| median(&mut v)),
    })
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
    Ok(peak_changes(trials, before, after)?.map(|mut v| median(&mut v)))
}

fn peak_changes(trials: &[Trial], before: &str, after: &str) -> Result<Option<Vec<f64>>> {
    Ok(pairs(trials, before, after)?
        .into_iter()
        .map(|[a, b]| {
            Some((b.peak_at_exit_bytes? as f64 - a.peak_at_exit_bytes? as f64) / 1_048_576.)
        })
        .collect())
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
