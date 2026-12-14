//! Process-level statistics on the original integer nanosecond samples.
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const MEASURES: &[&str] = &[
    "mean_us",
    "p50_us",
    "p90_us",
    "p95_us",
    "p99_us",
    "p999_us",
    "max_us",
    "calls_per_second",
    "rows_per_second",
    "load_us",
    "first_us",
    "model_bytes",
    "peak_rss_bytes",
];

#[derive(Serialize, Deserialize)]
pub struct Samples {
    pub task: String,
    pub seed: u64,
    pub trial: u64,
    pub batch: u64,
    pub model: String,
    pub ns: Vec<u64>,
}

impl Samples {
    /// The raw record is written in request order before the in-place sort.
    pub fn stats(&mut self, wall_ns: u64) -> Result<BTreeMap<&'static str, f64>> {
        summarize(&mut self.ns, self.batch, wall_ns)
    }
}

/// Nearest-rank times and rates over the supplied measurement interval.
pub fn summarize(ns: &mut [u64], batch: u64, wall_ns: u64) -> Result<BTreeMap<&'static str, f64>> {
    let n = ns.len();
    let sum = ns.iter().map(|&v| u128::from(v)).sum::<u128>();
    ensure!(
        (1..=1_000_000).contains(&n)
            && (1..=1024).contains(&batch)
            && wall_ns > 0
            && sum <= u128::from(wall_ns),
        "invalid timing samples or duration"
    );
    ns.sort_unstable();
    let at = |p: usize| ns[(n * p).div_ceil(1000) - 1] as f64 / 1000.;
    let rate = |units: u64| {
        ((n as u64 * units) as f64 * 1e9 / wall_ns as f64 * 100.).round_ties_even() / 100.
    };
    let mut stats = BTreeMap::from([
        ("mean_us", (sum as f64 / n as f64).round_ties_even() / 1000.),
        ("p50_us", at(500)),
        ("p90_us", at(900)),
        ("p95_us", at(950)),
        ("p99_us", at(990)),
        ("max_us", at(1000)),
        ("calls_per_second", rate(1)),
        ("rows_per_second", rate(batch)),
    ]);
    if n >= 10_000 {
        stats.insert("p999_us", at(999));
    }
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearest_rank_and_wall_time_have_different_denominators() -> Result<()> {
        let mut raw = Samples {
            task: "binary".into(),
            model: "TabRivet".into(),
            seed: 7,
            trial: 1,
            batch: 32,
            ns: (1..=100).rev().map(|x| x * 1000).collect(),
        };
        assert!(raw.stats(1).is_err());
        let stats = raw.stats(10_000_000)?;
        assert_eq!(stats["p50_us"], 50.);
        assert_eq!(stats["p99_us"], 99.);
        assert_eq!(stats["mean_us"], 50.5);
        assert!(!stats.contains_key("p999_us"));
        assert_eq!(stats["rows_per_second"], 320000.);
        Ok(())
    }
}
