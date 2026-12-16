//! Validate each process (including warm-ups) before pairing the same
//! rounds. Durations on either side of the build boundary add up exactly.
use super::{BATCH, ENGINES, ORDERS, Observation};
use crate::compare::trials::metric;
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};

pub(super) struct Batch {
    pub(super) documents: usize,
    pub(super) matches: usize,
    pub(super) csv_sha256: String,
}

#[derive(Clone, Copy, Default)]
struct Sample {
    operation: f64,
    build: f64,
    query_export: f64,
    wall: f64,
    peak: Option<f64>,
}

impl Batch {
    fn sample(&self, obs: &Observation, round: usize, engine: usize) -> Result<Sample> {
        let p = &obs.process;
        p.check()?;
        let r = &obs.report;
        let name = ENGINES[engine];
        let operation = r
            .build_ns
            .checked_add(r.query_export_ns)
            .context("operation overflow")?;
        ensure!(
            obs.round == round
                && r.engine == name
                && r.documents == self.documents
                && r.queries == BATCH
                && r.matches == self.matches
                && obs.csv_sha256 == self.csv_sha256,
            "different engine, order or batch export for {name} in round {round}"
        );
        ensure!(
            r.build_ns > 0
                && r.query_export_ns > 0
                && operation as f64 / 1e9 <= p.wall_seconds
                && r.peak_rss_bytes != Some(0)
                && r.peak_rss_bytes
                    .zip(p.peak_rss_bytes)
                    .is_none_or(|(a, b)| a <= b),
            "invalid clocks or RAM for {name} in round {round}"
        );
        Ok(Sample {
            operation: operation as f64 / 1e6,
            build: r.build_ns as f64 / 1e6,
            query_export: r.query_export_ns as f64 / 1e6,
            wall: p.wall_seconds * 1e3,
            peak: p.peak_rss_bytes.map(|v| v as f64),
        })
    }

    pub(super) fn check(&self, obs: &Observation, round: usize, engine: usize) -> Result<()> {
        self.sample(obs, round, engine).map(drop)
    }
}

pub(super) fn summary(obs: &[Observation], batch: &[Batch; 3]) -> Result<Value> {
    ensure!(obs.len() == ORDERS.len() * 3, "incomplete engine schedule");
    let mut samples = [[Sample::default(); 3]; 6];
    for (round, order) in ORDERS.into_iter().enumerate() {
        for (position, engine) in order.into_iter().enumerate() {
            let sample = batch[engine].sample(&obs[round * 3 + position], round, engine)?;
            if round != 0 {
                samples[round - 1][engine] = sample;
            }
        }
    }
    let mut out = json!({});
    for (i, name) in ENGINES.into_iter().enumerate().skip(1) {
        let pairs = samples.map(|s| [s[i], s[0]]);
        let measure = |f: fn(Sample) -> f64| metric(pairs.map(|p| p.map(f)), false);
        let peaks = pairs.iter().flatten().all(|s| s.peak.is_some());
        out[name] = json!({
            "modes":[name, ENGINES[0]],
            "operation_ms":measure(|s| s.operation), "build_ms":measure(|s| s.build),
            "query_export_ms":measure(|s| s.query_export), "wall_ms":measure(|s| s.wall),
            "peak_bytes":peaks.then(|| measure(|s| s.peak.unwrap())),
            "peak_mib":peaks.then(|| measure(|s| s.peak.unwrap() / 1_048_576.)),
        });
    }
    Ok(out)
}
