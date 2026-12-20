//! Fresh-process call measurements, in control then candidate order.
pub(super) mod builds;
mod isolation;
mod ledger;
mod report;
pub(super) use isolation::Guard;
#[cfg(test)]
pub(super) use ledger::Ledger;
pub(super) use ledger::{BoundLedger, json_digest};
pub(super) use report::{
    batch_decision, print_batch, print_costs, print_json, print_report_costs, print_shopper_costs,
};

use super::{
    report::median,
    trials::{self, Comparison, Trial},
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::process::Command;

#[derive(Clone, Copy, Serialize, Deserialize, Default, PartialEq)]
#[serde(deny_unknown_fields)]
pub(in crate::compare) struct Events {
    pub(in crate::compare) allocations: u64,
    pub(in crate::compare) reallocations: u64,
    pub(in crate::compare) frees: u64,
    pub(in crate::compare) allocated_bytes: u64,
    pub(in crate::compare) freed_bytes: u64,
}

/// `heap_probe` counts construction, pauses for verification, then counts drop.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::compare) struct Probe {
    pub method: String,
    pub build: Events,
    pub drop: Events,
    pub retained_bytes: u64,
    pub answers: Value,
}

impl Probe {
    pub fn requests(&self) -> u64 {
        self.build.allocations + self.build.reallocations
    }

    pub fn balanced(&self) -> bool {
        let build = self.build;
        let drop = self.drop;
        drop.allocations == 0
            && drop.reallocations == 0
            && drop.allocated_bytes == 0
            && build.allocations.checked_add(build.reallocations).is_some()
            && Some(build.allocations) == build.frees.checked_add(drop.frees)
            && Some(build.allocated_bytes) == build.freed_bytes.checked_add(drop.freed_bytes)
            && drop.freed_bytes == self.retained_bytes
    }
}

#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::compare) struct Timing {
    pub(in crate::compare) load_ns: u64,
    pub(in crate::compare) setup_ns: Option<u64>,
    pub(in crate::compare) first_ns: u64,
    pub(in crate::compare) buffer_bytes: Option<usize>,
    pub(in crate::compare) calls: usize,
    pub(in crate::compare) elapsed_ns: u64,
    /// Empty for throughput. Otherwise exact [nanoseconds, frequency] pairs.
    pub(in crate::compare) bins: Vec<[u64; 2]>,
}

#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::compare) struct Sample {
    pub(in crate::compare) trial: Trial,
    pub(in crate::compare) timing: Timing,
    // Historical schedules bound a whole ledger to a preflight pair.
    // A recorded worker also retains its own answer identity at each launch.
    #[serde(skip_serializing_if = "Option::is_none")]
    output: Option<Value>,
}

/// Launch a new process for every sample, including the two warm-ups on
/// **each** clock. Verify a full pass in every worker before retaining times.
/// The two sides can be different APIs in one binary, or the same API in
/// different binaries. Store the side name independently of the API.
pub(in crate::compare) fn measure(
    command: impl Fn(usize) -> Command,
    sides: &'static [&'static str; 2],
    apis: [&str; 2],
    passes: usize,
    output: &Value,
) -> Result<[Vec<Sample>; 2]> {
    measure_by_side(command, sides, apis, passes, [output; 2], None)
}

/// Check each side against its own reference. They may have different
/// input fingerprints, or intentionally produce different ranked lists.
pub(in crate::compare) fn measure_by_side(
    command: impl Fn(usize) -> Command,
    sides: &'static [&'static str; 2],
    apis: [&str; 2],
    passes: usize,
    outputs: [&Value; 2],
    guard: Option<Guard>,
) -> Result<[Vec<Sample>; 2]> {
    measure_clocks(command, sides, apis, passes, outputs, guard, false)
}

/// Compare two APIs in a single executable. Keep the worker's actual
/// verification record in every raw sample, including rejected attempts.
pub(in crate::compare) fn measure_recorded(
    command: impl Fn() -> Command,
    sides: &'static [&'static str; 2],
    passes: usize,
    outputs: [&Value; 2],
    guard: Guard,
) -> Result<[Vec<Sample>; 2]> {
    measure_clocks(
        |_| command(),
        sides,
        *sides,
        passes,
        outputs,
        Some(guard),
        true,
    )
}

pub(in crate::compare) fn measure_clocks(
    command: impl Fn(usize) -> Command,
    sides: &'static [&'static str; 2],
    apis: [&str; 2],
    passes: usize,
    outputs: [&Value; 2],
    mut guard: Option<Guard>,
    retain_output: bool,
) -> Result<[Vec<Sample>; 2]> {
    let mut clock = |histogram: bool| -> Result<Vec<Sample>> {
        let mut samples = vec![];
        let measure = |(round, mode): (usize, &str)| -> Result<Sample> {
            let side = usize::from(mode == sides[1]);
            let mut cmd = command(side);
            cmd.arg(apis[side]).arg(passes.to_string());
            if histogram {
                cmd.arg("--histogram");
            }
            let mut job = crate::replay::timed(&cmd, None, 0)?;
            let trial = Trial::new(round, mode, &job)?;
            let mut result = job["result"].take();
            let fields = result.as_object_mut().context("missing worker result")?;
            let output = fields
                .remove("output")
                .context("missing worker verification")?;
            ensure!(
                &output == outputs[side],
                "different inputs or scores: {mode}, round {round}"
            );
            // Use the supervisor's peak through exit where available.
            fields.remove("peak_rss_bytes");
            Ok(Sample {
                trial,
                timing: serde_json::from_value(result)?,
                output: retain_output.then_some(output),
            })
        };
        let schedule = trials::schedule(sides).collect::<Vec<_>>();
        let (pairs, rest) = schedule.as_chunks::<2>();
        ensure!(rest.is_empty(), "incomplete call pair");
        for pair in pairs {
            let trials = if let Some(guard) = &mut guard {
                guard.pair(histogram, pair[0].0, |i| measure(pair[i]))?
            } else {
                [measure(pair[0])?, measure(pair[1])?]
            };
            samples.extend(trials);
        }
        Ok(samples)
    };
    Ok([clock(false)?, clock(true)?])
}

pub(in crate::compare) struct Summary {
    pub time: Comparison,
    pub calls: usize,
    pub calls_per_second: [f64; 2],
    pub range_ns: [f64; 2],
    pub latency_ns: [[f64; 3]; 2],
    pub p99_delta_ns: f64,
    pub p99_faster: usize,
    pub load_us: [f64; 2],
    pub first_ns: [f64; 2],
    setup_ns: [Option<f64>; 2],
    pub buffers: usize,
    /// Calls that finished in the same clock tick, excluding warm-ups.
    pub zero_ticks: [u128; 2],
    /// Measurements in control/candidate order, without retaining histograms.
    pub rounds: [[Reading; 2]; 6],
}

#[derive(Clone, Copy, Default)]
pub(in crate::compare) struct Reading {
    pub elapsed_ns: u64,
    pub wall_ms: f64,
    pub peak_bytes: Option<u64>,
    pub load_ns: u64,
    pub first_ns: u64,
    pub setup_ns: u64,
    /// From the separate latency worker for this round and mode.
    pub latency_ns: [u64; 3],
}

/// Twice the median. Keep half-ticks and the sign of paired differences
/// until after any decision at an inclusive percentage boundary.
pub(in crate::compare) fn middle_sum(mut values: [i128; 6]) -> i128 {
    values.sort_unstable();
    values[2] + values[3]
}

#[derive(Serialize)]
pub(super) struct Criteria {
    pub faster: bool,
    pub regression: bool,
    pub tail_ok: bool,
    pub peak_ok: bool,
}

impl Criteria {
    pub fn met(&self) -> bool {
        self.faster && self.tail_ok && self.peak_ok
    }
}

pub(super) fn peak_delta_twice(rounds: &[[Reading; 2]; 6]) -> Option<i128> {
    let peaks = rounds.map(|[a, b]| Some(i128::from(b.peak_bytes?) - i128::from(a.peak_bytes?)));
    peaks
        .iter()
        .all(Option::is_some)
        .then(|| middle_sum(peaks.map(Option::unwrap)))
}

pub(super) fn criteria(rounds: &[[Reading; 2]; 6], reduction_percent: i128) -> Criteria {
    // Each pair has the same call count. Keep signed integer middle sums
    // through inclusive decisions, including half ticks and half bytes.
    let base = middle_sum(rounds.map(|[a, _]| i128::from(a.elapsed_ns)));
    let warm = rounds.map(|[a, b]| i128::from(b.elapsed_ns) - i128::from(a.elapsed_ns));
    let tail = rounds.map(|[a, b]| i128::from(b.latency_ns[2]) - i128::from(a.latency_ns[2]));
    let change = 100 * middle_sum(warm);
    Criteria {
        faster: warm.iter().filter(|&&d| d < 0).count() >= 5 && change <= -reduction_percent * base,
        regression: change > 2 * base,
        tail_ok: 20 * middle_sum(tail)
            <= middle_sum(rounds.map(|[a, _]| i128::from(a.latency_ns[2]))),
        peak_ok: peak_delta_twice(rounds).is_some_and(|d| d <= 2 * 1_048_576),
    }
}

impl Summary {
    pub fn print(&self, modes: [&str; 2], unit: &str, plural: &str) {
        let [a, b] = self.mean_ns();
        let [lo, hi] = self.range_ns;
        println!(
            "  {a:.1} → {b:.1} ns/{unit} · paired Δ {:+.1} ns ({:+.2}%, {}/6 faster) · range {lo:+.1} to {hi:+.1} ns",
            self.delta_ns(),
            self.change_percent(),
            self.time.faster
        );
        let peak = |mib: Option<f64>| {
            mib.map_or_else(
                || "—".into(),
                |x| format!("{} bytes ({x:.3} MiB)", x * 1_048_576.),
            )
        };
        for (i, mode) in modes.iter().enumerate() {
            let [p50, p95, p99] = self.latency_ns[i];
            let t = [&self.time.previous, &self.time.current][i];
            println!(
                "  {mode}: {:.0} {plural}/s · p50/95/99 {p50}/{p95}/{p99} ns · wall {:.3} ms · peak {}",
                self.calls_per_second[i],
                t.wall_ms,
                peak(t.peak_mib)
            );
        }
        println!(
            "  paired Δ p99 {:+.1} ns ({}/6 faster) · wall {:+.3} ms ({}/6 faster) · peak {}",
            self.p99_delta_ns,
            self.p99_faster,
            self.time.paired_wall_ms,
            self.time.wall_faster,
            peak(self.time.paired_peak_mib)
        );
        let setup = if self.setup_ns == [None, None] && unit != "query" {
            String::new()
        } else {
            format!("session setup {} ns · ", self.setup())
        };
        println!(
            "  load {:.1} → {:.1} µs · {setup}first {} → {} ns",
            self.load_us[0], self.load_us[1], self.first_ns[0], self.first_ns[1]
        );
    }

    pub fn print_resolution(&self) {
        if self.zero_ticks != [0, 0] {
            println!(
                "  calls below clock resolution: {} → {} of {} per side",
                self.zero_ticks[0],
                self.zero_ticks[1],
                self.calls * 6
            );
        }
    }

    /// Either side can have a session. A batch has no setup observation.
    pub fn setup(&self) -> String {
        match self.setup_ns {
            [None, None] => "—".into(),
            [None, Some(ns)] | [Some(ns), None] => ns.to_string(),
            [Some(a), Some(b)] => format!("{a} → {b}"),
        }
    }

    pub fn change_percent(&self) -> f64 {
        100. * self.delta_ns() / self.mean_ns()[0]
    }

    pub fn mean_ns(&self) -> [f64; 2] {
        [0, 1].map(|side| {
            middle_sum(self.rounds.map(|pair| i128::from(pair[side].elapsed_ns))) as f64
                / (2. * self.calls as f64)
        })
    }

    pub fn delta_ns(&self) -> f64 {
        middle_sum(
            self.rounds
                .map(|[a, b]| i128::from(b.elapsed_ns) - i128::from(a.elapsed_ns)),
        ) as f64
            / (2. * self.calls as f64)
    }
}

impl Timing {
    /// Nearest ranks in one process, including every slow call.
    fn quantiles(&self) -> Result<[u64; 3]> {
        let calls = self.calls as u128;
        let ranks = [50, 95, 99].map(|p| (calls * p).div_ceil(100));
        let mut q = [0; 3];
        let mut total = 0u128;
        let mut ns = 0u128;
        let mut previous = None;
        for &[value, frequency] in &self.bins {
            let end = total + u128::from(frequency);
            ensure!(
                previous.replace(value).is_none_or(|v| v < value) && frequency > 0 && end <= calls,
                "invalid latency bin"
            );
            // At most usize::MAX calls of u64::MAX ns each fit in u128.
            ns += u128::from(value) * u128::from(frequency);
            for (i, k) in ranks.iter().enumerate() {
                if total < *k && *k <= end {
                    q[i] = value;
                }
            }
            total = end;
        }
        ensure!(
            total == calls && ns > 0 && ns <= u128::from(self.elapsed_ns),
            "missing samples or durations exceed measurement window"
        );
        Ok(q)
    }
}

impl Sample {
    fn check(
        &self,
        histogram: bool,
        calls: usize,
        capacity: Option<usize>,
    ) -> Result<Option<[u64; 3]>> {
        let t = &self.timing;
        let total = [t.load_ns, t.first_ns, t.setup_ns.unwrap_or(0), t.elapsed_ns]
            .into_iter()
            .map(u128::from)
            .sum::<u128>();
        ensure!(
            t.calls == calls
                && t.load_ns > 0
                && t.first_ns > 0
                && t.elapsed_ns > 0
                && t.setup_ns != Some(0)
                && t.setup_ns.is_some() == capacity.is_some()
                && t.buffer_bytes == capacity
                && total as f64 <= self.trial.wall_seconds() * 1e9 + 1.
                && t.bins.is_empty() != histogram,
            "changed setup, call count, window or buffer capacity"
        );
        histogram.then(|| t.quantiles()).transpose()
    }
}

pub(in crate::compare) fn analyze(
    throughput: &[Sample],
    latency: &[Sample],
    modes: &'static [&'static str; 2],
    calls: usize,
    capacities: [Option<usize>; 2],
) -> Result<Summary> {
    ensure!(calls > 0, "empty call workload");
    let pair = |samples: &[Sample]| {
        trials::compare_pair(
            samples
                .iter()
                .map(|s| (&s.trial, s.timing.elapsed_ns as f64 * 1e-9)),
            modes,
            *modes,
        )
    };
    // Both complete schedules must pass before we exclude any warm-ups.
    let time = pair(throughput)?;
    pair(latency)?;
    let mut rounds = [[Reading::default(); 2]; 6];
    let mut zero_ticks = [0; 2];
    for (histogram, samples) in [(false, throughput), (true, latency)] {
        for (i, s) in samples.iter().enumerate() {
            let t = &s.timing;
            let side = usize::from(s.trial.mode() == modes[1]);
            let quantiles = s.check(histogram, calls, capacities[side])?;
            if i < modes.len() {
                continue;
            }
            // The complete schedules above guarantee one reading per side
            // per round, although launch order alternates.
            let reading = &mut rounds[i / modes.len() - 1][side];
            if let Some(q) = quantiles {
                reading.latency_ns = q;
                // Removing sub-tick calls would shift every subsequent rank.
                if let Some([0, count]) = t.bins.first() {
                    zero_ticks[side] += u128::from(*count);
                }
            } else {
                reading.elapsed_ns = t.elapsed_ns;
                reading.wall_ms = s.trial.wall_seconds() * 1e3;
                reading.peak_bytes = s.trial.peak_at_exit_bytes();
                reading.load_ns = t.load_ns;
                reading.first_ns = t.first_ns;
                reading.setup_ns = t.setup_ns.unwrap_or_default();
            }
        }
    }
    let mut p99_changes =
        rounds.map(|[a, b]| (i128::from(b.latency_ns[2]) - i128::from(a.latency_ns[2])) as f64);
    let mut changes = rounds.map(|[a, b]| i128::from(b.elapsed_ns) - i128::from(a.elapsed_ns));
    changes.sort_unstable();
    let medians = |value: fn(Reading) -> u64| {
        [0, 1].map(|side| middle_sum(rounds.map(|pair| i128::from(value(pair[side])))) as f64 / 2.)
    };
    Ok(Summary {
        time,
        calls,
        calls_per_second: [0, 1].map(|side| {
            median(&mut rounds.map(|pair| calls as f64 * 1e9 / pair[side].elapsed_ns as f64))
        }),
        range_ns: [changes[0], changes[5]].map(|n| n as f64 / calls as f64),
        latency_ns: [0, 1].map(|side| {
            [0, 1, 2].map(|i| median(&mut rounds.map(|pair| pair[side].latency_ns[i] as f64)))
        }),
        p99_delta_ns: median(&mut p99_changes),
        p99_faster: p99_changes.iter().filter(|&&n| n < 0.).count(),
        load_us: medians(|r| r.load_ns).map(|ns| ns / 1e3),
        first_ns: medians(|r| r.first_ns),
        setup_ns: std::array::from_fn(|i| {
            capacities[i].map(|_| median(&mut rounds.map(|pair| pair[i].setup_ns as f64)))
        }),
        buffers: capacities[1].unwrap_or_default(),
        zero_ticks,
        rounds,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const MODES: [&str; 2] = ["batch", "session"];

    fn samples(histogram: bool) -> Result<Vec<Sample>> {
        trials::schedule(&MODES)
            .map(|(round, mode)| {
                let session = mode == MODES[1];
                let ns = if round == 0 {
                    999
                } else if session {
                    20
                } else {
                    30
                };
                Ok(Sample {
                    trial: Trial::new(round, mode, &json!({"wall_seconds": 1.0}))?,
                    output: None,
                    timing: Timing {
                        load_ns: 1000,
                        setup_ns: session.then_some(10),
                        first_ns: 100,
                        buffer_bytes: session.then_some(64),
                        calls: 2,
                        elapsed_ns: ns * 2,
                        bins: if histogram { vec![[ns, 2]] } else { vec![] },
                    },
                })
            })
            .collect()
    }

    #[test]
    fn guard_replay_requires_the_first_complete_pair_in_every_slot() -> Result<()> {
        let mut attempts = Vec::new();
        for histogram in [false, true] {
            for (round, pair) in samples(histogram)?.as_chunks::<2>().0.iter().enumerate() {
                let clear = json!({
                    "round":round,"histogram":histogram,"waits":0,
                    "busy":[],"accepted":true,"samples":pair
                });
                if round == 2 {
                    let mut retry = clear.clone();
                    retry["waits"] = json!(3);
                    retry["busy"] = json!(["dense_filter"]);
                    retry["accepted"] = json!(false);
                    if !histogram {
                        retry["samples"][1] = Value::Null;
                    }
                    attempts.push(retry);
                }
                attempts.push(clear);
            }
        }
        let check = |rows: &[Value]| {
            let ledger: Ledger = serde_json::from_value(json!(rows))?;
            ledger.verify(&MODES, 2, [None, Some(64)])
        };
        let (summary, guard) = check(&attempts)?;
        assert_eq!(summary.range_ns, [-10.; 2]);
        assert_eq!(
            guard,
            json!({"waits":6,"accepted_pairs":14,"rejected_attempts":2,"processes":31})
        );
        let ledger: Ledger = serde_json::from_value(json!(attempts))?;
        let mut retained = [samples(false)?, samples(true)?];
        ledger.check_retained(&retained)?;
        retained[1][1].timing.bins[0][0] -= 1;
        assert!(ledger.check_retained(&retained).is_err());
        assert!(check(&attempts[..attempts.len() - 1]).is_err());
        for (i, path, replacement) in [
            (0, "/samples/0/timing/calls", json!(1)),
            (2, "/busy", json!(["other"])),
            (2, "/busy", json!([])),
            (2, "/samples/0/trial/mode", json!("batch")),
            (2, "/samples/0/trial/wall_seconds", json!(3597.0)),
            (3, "/waits", json!(3596)),
            (3, "/waits", json!(3597)),
            (3, "/samples/1", Value::Null),
            (8, "/histogram", json!(false)),
            (10, "/samples/1/timing/bins/0/1", json!(1)),
        ] {
            let mut broken = attempts.clone();
            *broken[i].pointer_mut(path).unwrap() = replacement;
            assert!(check(&broken).is_err(), "{i}: {path}");
        }
        attempts.insert(10, attempts[11].clone());
        assert!(check(&attempts).is_err());
        Ok(())
    }

    #[test]
    fn validate_both_schedules_and_warmups_before_exclusion() -> Result<()> {
        let mut outer = samples(false)?;
        let mut latency = samples(true)?;
        let check = |a: &[Sample], b: &[Sample]| analyze(a, b, &MODES, 2, [None, Some(64)]);
        let s = check(&outer, &latency)?;
        assert_eq!(s.range_ns, [-10., -10.]);
        assert_eq!(s.latency_ns, [[30.; 3], [20.; 3]]);
        assert_eq!((s.p99_delta_ns, s.p99_faster), (-10., 6));
        assert!(check(&outer[2..], &latency).is_err());
        latency.swap(4, 5);
        assert!(check(&outer, &latency).is_err());
        latency.swap(4, 5);
        outer[0].timing.load_ns = u64::MAX;
        assert!(check(&outer, &latency).is_err());
        outer[0].timing.load_ns = 1000;
        latency[1].timing.bins = vec![[0, 1], [1, 1]];
        latency[2].timing.bins = vec![[0, 1], [2, 1]];
        assert_eq!(check(&outer, &latency)?.zero_ticks, [1, 0]);
        latency[1].timing.bins = vec![[0, 2]];
        assert!(check(&outer, &latency).is_err());
        Ok(())
    }

    #[test]
    fn report_preserves_partial_peak_readings_without_a_paired_estimate() -> Result<()> {
        let mut outer = samples(false)?;
        let latency = samples(true)?;
        for (i, (s, (round, mode))) in outer.iter_mut().zip(trials::schedule(&MODES)).enumerate() {
            // In round two the session runs first. Only its reading is missing.
            if i != 4 {
                s.trial = Trial::new(
                    round,
                    mode,
                    &json!({
                        "wall_seconds": 1., "peak_rss_bytes": 1_048_576 + i
                    }),
                )?;
            }
        }
        let report =
            analyze(&outer, &latency, &MODES, 2, [None, Some(64)])?.report("queries_per_second", 2);
        assert_eq!(report["peak_bytes"][1], json!([1_048_581, null]));
        assert_eq!(report.get("peak_mib"), Some(&Value::Null));
        assert_eq!(report["criteria"]["peak_ok"], false);
        assert_eq!(report["median_setup_ns"], json!([null, 10.]));
        Ok(())
    }

    #[test]
    fn exact_ranks_span_ties_and_preserve_the_slow_tail() -> Result<()> {
        let mut t = samples(true)?.remove(0).timing;
        t.calls = 101;
        t.elapsed_ns = 5000;
        t.bins = vec![[1, 50], [8, 45], [42, 4], [73, 1], [2000, 1]];
        assert_eq!(t.quantiles()?, [8, 42, 73]);
        t.elapsed_ns = 2400;
        assert!(t.quantiles().is_err());
        t.elapsed_ns = 5000;
        t.bins.pop();
        assert!(t.quantiles().is_err());
        t.bins.push([73, 1]);
        assert!(t.quantiles().is_err());
        t.calls = usize::MAX;
        t.elapsed_ns = u64::MAX;
        t.bins = vec![[1, usize::MAX as u64]];
        assert_eq!(t.quantiles()?, [1; 3]);
        t.bins.push([2, u64::MAX]);
        assert!(t.quantiles().is_err());
        Ok(())
    }
}
