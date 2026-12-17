//! Use the same paired measurements for the CLI and interactive figures.
use super::{
    Reading, Summary, builds::Decision, criteria, middle_sum, peak_delta_twice, trials::metric,
};
use anyhow::{Context, Result};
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

    /// Flag increases strictly above 5% warm or p99, and above 1 MiB peak.
    /// Keep half-tick and half-byte differences through the thresholds.
    pub(in crate::compare) fn request_costs(&self, rate: &str) -> Value {
        let mut m = self.measurements(rate);
        let rounds = self.rounds;
        m["peak_bytes"] = json!(rounds.map(|r| r.map(|s| s.peak_bytes)));
        m["zero_ticks"] = json!(self.zero_ticks);
        m["warm_change_percent"] = json!(self.change_percent());
        let increase = |f: fn(Reading) -> u64| {
            let delta = middle_sum(rounds.map(|[a, b]| i128::from(f(b)) - i128::from(f(a))));
            let baseline = middle_sum(rounds.map(|[a, _]| i128::from(f(a))));
            delta * 20 > baseline
        };
        m["flags"] = json!({
            "warm":increase(|s| s.elapsed_ns),"p99":increase(|s| s.latency_ns[2]),
            "peak":peak_delta_twice(&rounds).map(|d| d > 2 * 1_048_576)
        });
        m
    }

    pub(in crate::compare) fn shopper_costs(&self, id_bytes: [usize; 2]) -> Value {
        let mut m = self.request_costs("shoppers_per_second");
        m["setup_ns"] = json!(metric(
            self.rounds.map(|r| r.map(|s| s.setup_ns as f64)),
            false
        ));
        m["id_buffer_bytes"] = json!(id_bytes);
        m
    }

    /// One outer sample covers a whole number of file passes. Use actual
    /// rows, not (batch cap × calls), for throughput with a short last batch.
    pub(in crate::compare) fn batch_report(
        &self,
        mut item: Value,
        rows: usize,
        guard: Value,
    ) -> Value {
        let mut stats = self.request_costs("calls_per_second");
        stats["rows_per_second"] = json!(metric(
            self.rounds
                .map(|r| r.map(|s| rows as f64 * 1e9 / s.elapsed_ns as f64)),
            true
        ));
        let p99 = self.latency_ns[0][2];
        stats["p99_change_percent"] = json!((p99 > 0.).then(|| 100. * self.p99_delta_ns / p99));
        if let [None, Some(ns)] = self.setup_ns {
            stats["session_setup_ns"] = json!({
                "samples":self.rounds.map(|r|r[1].setup_ns), "median":ns
            });
        }
        let decision = criteria(&self.rounds, 10);
        item["guard"] = guard;
        item["metrics"] = stats;
        item["warm_passed"] = decision.faster.into();
        item["qualified"] = decision.met().into();
        item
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

pub(in crate::compare) fn batch_decision(workloads: &[Value], primary: usize) -> Value {
    let flagged = |name: &str| {
        workloads
            .iter()
            .filter(|w| w["metrics"]["flags"][name] == true)
            .count()
    };
    json!({
        "primary":primary, "primary_passed":workloads[primary]["qualified"],
        "qualified":workloads.iter().filter(|w|w["qualified"]==true).count(),
        "warm_flags":flagged("warm"), "p99_flags":flagged("p99"), "peak_flags":flagged("peak"),
        "peak_unavailable":workloads.iter().filter(|w|w["metrics"]["peak_mib"].is_null()).count(),
    })
}

pub(in crate::compare) fn print_batch(w: &Value) -> Result<()> {
    let stats = &w["metrics"];
    if let Some(setup) = stats.get("session_setup_ns") {
        println!(
            "    session setup ns ↓ {} · buffer bytes ↓ {}",
            setup["median"], w["buffer_bytes"]
        );
    }
    print_costs(stats, "call", "calls_per_second")?;
    let rate = &stats["rows_per_second"];
    println!(
        "    rows/s ↑ {:.1} → {:.1} · paired Δ {:+.1}",
        rate["previous"].as_f64().context("rate")?,
        rate["current"].as_f64().context("rate")?,
        rate["paired_delta"].as_f64().context("paired rate")?
    );
    Ok(())
}

pub(in crate::compare) fn print_shopper_costs(m: &Value) -> Result<()> {
    print_costs(m, "shopper", "shoppers_per_second")
}

pub(in crate::compare) fn print_costs(m: &Value, unit: &str, rate: &str) -> Result<()> {
    print_measures(m, unit, rate, "ns", 1.)
}

// A single report covers thousands of shoppers, so use the same
// millisecond scale as the chart instead of printing eight-digit timings.
pub(in crate::compare) fn print_report_costs(m: &Value) -> Result<()> {
    print_measures(m, "report", "reports_per_second", "ms", 1e-6)
}

fn print_measures(m: &Value, unit: &str, rate: &str, time: &str, scale: f64) -> Result<()> {
    let number = |v: &Value| v.as_f64().context("missing paired measurement");
    for (key, label, scale) in [
        ("load_us", "prepare ms ↓", 0.001),
        ("setup_ns", "setup ms ↓", 1e-6),
        ("first_ns", &format!("first {time} ↓"), scale),
        ("warm_ns", &format!("warm {time}/{unit} ↓"), scale),
        (rate, &format!("{unit}s/s ↑"), 1.),
        ("p50_ns", &format!("p50 {time} ↓"), scale),
        ("p95_ns", &format!("p95 {time} ↓"), scale),
        ("p99_ns", &format!("p99 {time} ↓"), scale),
        ("wall_ms", "wall ms ↓", 1.),
        ("peak_mib", "peak bytes ↓", 1_048_576.),
        ("peak_mib", "peak MiB ↓", 1.),
    ] {
        let v = &m[key];
        if key == "setup_ns" && m.get(key).is_none() {
            continue;
        } else if key == "peak_mib" && v.is_null() {
            println!("    {label}: unavailable");
        } else {
            println!(
                "    {label}: {:.3} → {:.3} · paired Δ {:+.3} · {}/6 wins",
                number(&v["previous"])? * scale,
                number(&v["current"])? * scale,
                number(&v["paired_delta"])? * scale,
                v["wins"]
            );
        }
    }
    println!(
        "    Paired warm change: {:+.2}% · regression flags: {}",
        number(&m["warm_change_percent"])?,
        m["flags"]
    );
    Ok(())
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
