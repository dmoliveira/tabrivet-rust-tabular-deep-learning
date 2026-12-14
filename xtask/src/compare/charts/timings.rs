//! Same release CLI workload on either side of the latency-buffer change.
use super::{Group, panel};
use anyhow::{Result, ensure};
use serde::Deserialize;
use std::path::Path;

const ORIGINAL: &str = "cb8c851";
const FIXED: &str = "a34ef40";
const ADAPTIVE: &str = "e46329b";

#[derive(Deserialize)]
struct Trial {
    session: u8,
    trial: u8,
    revision: String,
    batch_size: u64,
    passes: u64,
    rows: u64,
    batches: u64,
    p50_us: f64,
    p95_us: f64,
    p99_us: f64,
    seconds: f64,
    rows_per_second: f64,
    wall_seconds: f64,
    peak_rss_bytes: u64,
    peak_rss_mib: f64,
    timing_spill_bytes: Option<u64>,
}

impl Trial {
    fn check(&self) -> Result<()> {
        // In these recordings only the fixed window at batch 32 spilled.
        // It missed every call, including the short final batch on each pass.
        let spill = match self.revision.as_str() {
            ORIGINAL => None,
            FIXED if self.batch_size == 32 => self.batches.checked_mul(8),
            _ => Some(0),
        };
        ensure!(
            (1..=1000).contains(&self.passes)
                && self.batch_size > 0
                && self.rows == 37_276 * self.passes
                && self.batches == 37_276_u64.div_ceil(self.batch_size) * self.passes
                && self.p50_us > 0.
                && self.p50_us <= self.p95_us
                && self.p95_us <= self.p99_us
                && self.p99_us.is_finite()
                && self.seconds > 0.
                && self.wall_seconds.is_finite()
                && self.wall_seconds >= self.seconds
                && (self.rows_per_second * self.seconds - self.rows as f64).abs() < 1e-6
                && self.peak_rss_bytes > 0
                && self.peak_rss_mib
                    == (self.peak_rss_bytes as f64 * 100. / 1_048_576.).round_ties_even() / 100.
                && self.timing_spill_bytes == spill,
            "invalid CSV timing or peak RAM in {} trial {}",
            self.revision,
            self.trial
        );
        Ok(())
    }
}

pub(super) fn figures(dir: &Path) -> Result<Vec<(&'static str, String)>> {
    let trials = csv::Reader::from_path(dir.join("native-timing-ram.csv"))?
        .deserialize::<Trial>()
        .collect::<csv::Result<Vec<_>>>()?;
    ensure!(trials.len() == 91, "incomplete CSV timing study");
    for trial in &trials {
        trial.check()?;
    }
    // Trial zero is a single extended run; it never enters a paired median.
    let runs = |session, revision: &str, batch, passes, repeats: u8| -> Result<Vec<&Trial>> {
        let group = trials
            .iter()
            .filter(|t| {
                t.session == session
                    && t.revision == revision
                    && t.batch_size == batch
                    && t.passes == passes
            })
            .collect::<Vec<_>>();
        let first = u8::from(repeats > 1);
        ensure!(
            group.iter().map(|t| t.trial).eq(first..first + repeats),
            "missing {revision} timing in session {session}, batch {batch}, {passes} passes"
        );
        Ok(group)
    };
    for (session, version) in [(1, FIXED), (2, ADAPTIVE)] {
        for passes in [27, 1000] {
            runs(session, version, 1, passes, 1)?;
        }
    }
    runs(1, FIXED, 32, 1000, 1)?;
    for version in [FIXED, ADAPTIVE] {
        runs(2, version, 32, 1000, 3)?;
    }
    let mut peaks = Vec::new();
    let mut rates = Vec::new();
    for (batch, passes, title) in [
        (1, 1, "37,276 calls · 1 row"),
        (1, 10, "372,760 calls · 1 row"),
        (1, 26, "969,176 calls · 1 row"),
        (256, 10, "1,460 calls · up to 256 rows"),
    ] {
        let mut ram = Group {
            title,
            bars: vec![],
        };
        let mut rate = Group {
            title,
            bars: vec![],
        };
        // Keep the first session for reproducibility. Draw only the second
        // session, where the original and adaptive releases ran in pairs.
        for version in [ORIGINAL, FIXED] {
            runs(1, version, batch, passes, 5)?;
        }
        for (build, label) in [(ORIGINAL, "Before"), (ADAPTIVE, "After")] {
            let group = runs(2, build, batch, passes, 5)?;
            let median = |measure: fn(&Trial) -> f64| {
                let mut values = group.iter().map(|t| measure(t)).collect::<Vec<_>>();
                values.sort_unstable_by(f64::total_cmp);
                values[2]
            };
            ram.bars
                .push((label, median(|t| t.peak_rss_bytes as f64) / 1_048_576.));
            rate.bars.push((label, median(|t| t.rows_per_second) / 1e6));
        }
        peaks.push(ram);
        rates.push(rate);
    }
    Ok(vec![
        (
            "timing-ram",
            panel(
                "Benchmark RAM",
                "MSNBC · peak MiB · median of 5",
                false,
                2,
                &peaks,
            )?,
        ),
        (
            "timing-rate",
            panel(
                "CSV throughput",
                "MSNBC · million rows/s · median of 5",
                true,
                3,
                &rates,
            )?,
        ),
    ])
}
