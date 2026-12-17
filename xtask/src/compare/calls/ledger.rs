//! Reconstruct the first clear two-clock schedule from the guard's JSONL.
use super::{Guard, Sample, Summary, analyze, trials};
use crate::compare::DigestWriter;
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    fs::File,
    io::{BufRead, BufReader, BufWriter, Read, Write},
    path::{Path, PathBuf},
};

// Stream the canonical representation instead of keeping another copy of a
// full ranking trace (up to 21 MB) or latency histogram alongside it.
pub(in crate::compare) fn json_digest(value: &impl Serialize) -> Result<String> {
    let mut sink = DigestWriter::default();
    let mut stream = BufWriter::new(&mut sink);
    serde_json::to_writer(&mut stream, value)?;
    stream.flush()?;
    drop(stream);
    Ok(sink.finish())
}

/// The same binding covers the archived attempts and the original JSONL.
/// Keep field order stable: the archive contains typed records, not Values.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::compare) struct BoundLedger {
    pub attempts: Ledger,
    pub binding: String,
}

impl BoundLedger {
    pub fn capture(
        plan: &Value,
        worker: &str,
        outputs: &[Value; 2],
        path: &Path,
        clocks: &[Vec<Sample>; 2],
    ) -> Result<Self> {
        let attempts = Ledger::read(path)?;
        attempts.check_retained(clocks)?;
        attempts.bind(plan, worker, outputs)
    }

    pub fn check_binding(
        &self,
        plan: &Value,
        worker: &str,
        outputs: &[Value; 2],
        local: Option<PathBuf>,
    ) -> Result<()> {
        ensure!(
            self.binding == json_digest(&(plan, worker, outputs, &self.attempts))?,
            "changed clock, worker or output binding"
        );
        if let Some(path) = local {
            ensure!(
                self.binding == json_digest(&(plan, worker, outputs, Ledger::read(&path)?))?,
                "changed local attempts"
            );
        }
        Ok(())
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Attempt {
    round: usize,
    histogram: bool,
    waits: usize,
    busy: Vec<String>,
    accepted: bool,
    samples: [Option<Sample>; 2],
}

#[derive(Serialize, Deserialize)]
pub(in crate::compare) struct Ledger(Vec<Attempt>);

impl Ledger {
    pub fn bind(self, plan: &Value, worker: &str, outputs: &[Value; 2]) -> Result<BoundLedger> {
        let binding = json_digest(&(plan, worker, outputs, &self))?;
        Ok(BoundLedger {
            attempts: self,
            binding,
        })
    }

    pub fn read(path: &Path) -> Result<Self> {
        const LIMIT: u64 = 32 << 20;
        let file = File::open(path)?;
        ensure!(file.metadata()?.len() <= LIMIT, "oversized attempt ledger");
        let mut reader = BufReader::new(file).take(LIMIT + 1);
        let mut attempts = Vec::new();
        let mut line = Vec::new();
        while reader.read_until(b'\n', &mut line)? != 0 {
            ensure!(reader.limit() != 0, "oversized attempt ledger");
            ensure!(line.ends_with(b"\n"), "incomplete attempt ledger");
            attempts.push(serde_json::from_slice(&line)?);
            line.clear();
        }
        Ok(Self(attempts))
    }

    /// Match what the collector retained before binding the raw attempts.
    pub fn check_retained(&self, clocks: &[Vec<Sample>; 2]) -> Result<()> {
        for (histogram, samples) in [false, true].into_iter().zip(clocks) {
            let logged = self
                .0
                .iter()
                .filter(|a| a.accepted && a.histogram == histogram)
                .flat_map(|a| a.samples.iter().flatten());
            ensure!(
                logged.eq(samples),
                "guard log disagrees with retained measurements"
            );
        }
        Ok(())
    }

    pub fn check_outputs(&self, sides: &[&str; 2], outputs: [&Value; 2]) -> Result<()> {
        for sample in self.0.iter().flat_map(|a| a.samples.iter().flatten()) {
            let side = usize::from(sample.trial.mode() == sides[1]);
            ensure!(
                sample.trial.mode() == sides[side] && sample.output.as_ref() == Some(outputs[side]),
                "timed worker disagrees with verification"
            );
        }
        Ok(())
    }

    pub fn verify(
        &self,
        sides: &'static [&'static str; 2],
        calls: usize,
        capacities: [Option<usize>; 2],
    ) -> Result<(Summary, Value)> {
        let schedule = trials::schedule(sides).collect::<Vec<_>>();
        let pairs = schedule.as_chunks::<2>().0;
        let mut accepted = 0;
        let mut waits = 0usize;
        let mut slot_waits = 0usize;
        let mut rejected_seconds = 0.;
        let mut processes = 0;
        let mut clocks = [vec![], vec![]];
        for attempt in &self.0 {
            let clock = accepted / pairs.len();
            let pair = pairs[accepted % pairs.len()];
            ensure!(
                clock < clocks.len()
                    && attempt.histogram == (clock == 1)
                    && attempt.round == pair[0].0
                    && attempt.accepted == attempt.busy.is_empty()
                    && attempt.busy.iter().all(|name| Guard::detects(name))
                    && attempt.samples[0].is_some()
                    && (!attempt.accepted || attempt.samples[1].is_some()),
                "invalid clock, incomplete pair or unjustified retry"
            );
            slot_waits = slot_waits
                .checked_add(attempt.waits)
                .context("wait overflow")?;
            // The guard checks *before* starting each attempt. A final
            // clear pair can finish beyond the deadline, but every earlier
            // rejected process and every one-second deferral already elapsed.
            ensure!(
                slot_waits as f64 + rejected_seconds < Guard::SLOT_SECONDS as f64,
                "retry exceeded guard timeout"
            );
            for (sample, job) in attempt.samples.iter().flatten().zip(pair) {
                processes += 1;
                if attempt.accepted {
                    // `analyze` checks both complete schedules below.
                    clocks[clock].push(sample.clone());
                } else {
                    trials::check_order(std::slice::from_ref(&sample.trial), std::iter::once(job))?;
                    let side = usize::from(job.1 == sides[1]);
                    sample.check(attempt.histogram, calls, capacities[side])?;
                    rejected_seconds += sample.trial.wall_seconds();
                }
            }
            if attempt.accepted {
                accepted += 1;
                waits += slot_waits;
                slot_waits = 0;
                rejected_seconds = 0.;
            }
        }
        let summary = analyze(&clocks[0], &clocks[1], sides, calls, capacities)?;
        Ok((
            summary,
            json!({
                "waits":waits, "accepted_pairs":accepted, "rejected_attempts":self.0.len()-accepted,
                "processes":processes
            }),
        ))
    }
}
