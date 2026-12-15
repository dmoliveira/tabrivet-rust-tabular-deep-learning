//! Use the same paired measurements for the CLI and interactive figures.
use super::{Reading, Summary, builds::Decision, criteria, trials::metric};
use anyhow::Result;
use serde_json::{Value, json};

impl Summary {
    /// Preserve round order, with each pair in control/candidate order.
    pub(in crate::compare) fn measurements(&self, rate: &str) -> Value {
        let column = |f: fn(Reading) -> f64| metric(self.rounds.map(|pair| pair.map(f)), false);
        // Never substitute zero or summarize only a subset of RAM readings.
        let peak = self
            .time
            .paired_peak_mib
            .map(|_| column(|r| r.peak_bytes.expect("complete paired peaks") as f64 / 1_048_576.));
        json!({
            "calls": self.calls,
            "warm_ns": metric(self.rounds.map(|pair| pair.map(|r| r.elapsed_ns as f64 / self.calls as f64)), false),
            (rate): metric(self.rounds.map(|pair| pair.map(|r| self.calls as f64 * 1e9 / r.elapsed_ns as f64)), true),
            "p50_ns": column(|r| r.latency_ns[0] as f64),
            "p95_ns": column(|r| r.latency_ns[1] as f64),
            "p99_ns": column(|r| r.latency_ns[2] as f64),
            "wall_ms": column(|r| r.wall_ms),
            "peak_mib": peak,
            "load_us": column(|r| r.load_ns as f64 / 1e3),
            "first_ns": column(|r| r.first_ns as f64),
        })
    }

    pub(in crate::compare) fn report(&self, rate: &str, reduction_percent: i128) -> Value {
        let mut report = self.measurements(rate);
        report["warm_change_percent"] = self.change_percent().into();
        report["warm_delta_range_ns"] = json!(self.range_ns);
        report["peak_bytes"] = json!(self.rounds.map(|pair| pair.map(|r| r.peak_bytes)));
        report["zero_ticks"] = json!(self.zero_ticks);
        report["criteria"] = json!(criteria(&self.rounds, reduction_percent));
        if self.buffers != 0 {
            report["session_buffer_bytes"] = self.buffers.into();
            report["median_setup_ns"] = json!(self.setup_ns);
        }
        report
    }
}

pub(in crate::compare) fn print_json(
    study: &str,
    protocol: &str,
    sides: [&str; 2],
    decision: Option<Decision>,
    workloads: impl Iterator<Item = Value>,
) -> Result<()> {
    let mut value = json!({
        "study": study, "protocol_sha256": protocol, "sides": sides,
        "workloads": workloads.collect::<Vec<_>>(),
    });
    if let Some(d) = decision {
        value["decision"] = json!(d);
        value["decision"]["adopt"] = d.adopt().into();
    }
    println!("{}", serde_json::to_string_pretty(&value)?);
    Ok(())
}
