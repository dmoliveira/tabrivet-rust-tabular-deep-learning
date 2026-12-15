//! Latency, startup and process costs share clocks across inference studies.
use super::generated;
use crate::compare::{
    calls::{Reading, Summary},
    trials::metric,
};
use anyhow::{Context, Result};
use serde_json::{Value, json};
use std::fmt::Write;

/// Preserve paired observations in launch-independent, previous/current order.
pub(super) fn measurements(s: &Summary, rate: &str) -> Value {
    let column = |f: fn(Reading) -> f64| metric(s.rounds.map(|pair| pair.map(f)), false);
    json!({
        "calls": s.calls,
        "warm_ns": metric(s.rounds.map(|pair| pair.map(|r| r.elapsed_ns as f64 / s.calls as f64)), false),
        (rate): metric(s.rounds.map(|pair| pair.map(|r| s.calls as f64 * 1e9 / r.elapsed_ns as f64)), true),
        "p50_ns": column(|r| r.latency_ns[0] as f64),
        "p95_ns": column(|r| r.latency_ns[1] as f64),
        "p99_ns": column(|r| r.latency_ns[2] as f64),
        "wall_ms": column(|r| r.wall_ms),
        "peak_mib": column(|r| r.peak_bytes.expect("all peaks checked by Tables") as f64 / 1_048_576.),
        "load_us": column(|r| r.load_ns as f64 / 1e3),
        "first_ns": column(|r| r.first_ns as f64),
    })
}

pub(super) struct Tables {
    tail: String,
    cold: String,
    process: String,
    session: bool,
}

impl Tables {
    pub fn new() -> Self {
        Self {
            session: true,
            tail: String::from(
                "| Input | p50 ns ↓ | p95 ns ↓ | p99 ns ↓ | Δ p99 ns | Lower p99 |\n| --- | ---: | ---: | ---: | ---: | ---: |\n",
            ),
            cold: String::from(
                "| Input | Load µs ↓ | Set up session ns ↓ | First call ns ↓ |\n| --- | ---: | ---: | ---: |\n",
            ),
            process: String::from(
                "| Input | Wall ms ↓ | Δ ms | Peak MiB ↓ | Δ MiB | Lower peak |\n| --- | ---: | ---: | ---: | ---: | ---: |\n",
            ),
        }
    }

    pub fn without_session() -> Self {
        Self {
            session: false,
            cold: String::from("| Input | Load µs ↓ | First call ns ↓ |\n| --- | ---: | ---: |\n"),
            ..Self::new()
        }
    }

    pub fn add(&mut self, title: &str, s: &Summary) -> Result<[f64; 2]> {
        let [[a50, a95, a99], [b50, b95, b99]] = s.latency_ns;
        writeln!(
            self.tail,
            "| {title} | {a50} → {b50} | {a95} → {b95} | {a99} → {b99} | {:+.1} | {}/6 |",
            s.p99_delta_ns, s.p99_faster
        )?;
        let setup = if self.session {
            format!(" {} |", s.setup())
        } else {
            String::new()
        };
        writeln!(
            self.cold,
            "| {title} | {:.1} → {:.1} |{setup} {} → {} |",
            s.load_us[0], s.load_us[1], s.first_ns[0], s.first_ns[1]
        )?;
        let (old, new) = (&s.time.previous, &s.time.current);
        let peak = |v: Option<f64>| v.context("missing published process peak");
        let (r1, r2) = (peak(old.peak_mib)?, peak(new.peak_mib)?);
        writeln!(
            self.process,
            "| {title} | {:.2} → {:.2} | {:+.2} | {r1:.3} → {r2:.3} | {:+.3} | {}/6 |",
            old.wall_ms,
            new.wall_ms,
            s.time.paired_wall_ms,
            peak(s.time.paired_peak_mib)?,
            s.time.lower_peak.context("missing peak comparison")?
        )?;
        Ok([r1, r2])
    }

    pub fn generate(self, prefix: &str, write: bool) -> Result<()> {
        for (suffix, text) in [
            ("latency", self.tail),
            ("startup", self.cold),
            ("process", self.process),
        ] {
            generated(&format!("design/{prefix}-{suffix}.md"), &text, write)?;
        }
        Ok(())
    }
}
