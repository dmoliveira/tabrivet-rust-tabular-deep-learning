//! Count actual rows on each pass, including the final short request.
use super::{
    Group,
    call_tables::{Tables, measurements},
    generated, grouped, panel,
};
use crate::compare::{
    calls::criteria,
    paired::piecewise::inference::{ENSEMBLE, PROJECTION, Row},
    trials::metric,
};
use anyhow::{Result, ensure};
use serde_json::json;
use std::{fmt::Write, path::Path};

pub(super) fn figures(data: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let rows = PROJECTION.summaries(data)?;
    let decision = PROJECTION.decision(&rows);
    ensure!(
        decision.adopt() && decision.improved == 24 && decision.tail_misses == 6,
        "width-32 measurements disagree with the manual"
    );
    tables(&rows, "row-projection", "Fixed 32", write)?;
    let (mut dense, mut csr, mut tail, mut peaks) = (vec![], vec![], vec![], vec![]);
    for row in rows.iter().filter(|r| r.batch == 1) {
        let s = &row.stats;
        let group = |[x, y]: [f64; 2]| Group {
            title: row.name(),
            bars: vec![("Before", x), ("Fixed 32", y)],
        };
        if row.format == "dense" {
            dense.push(group(s.mean_ns()));
            tail.push(group(s.latency_ns.map(|q| q[2])));
            peaks.push(group(peak(row)));
        } else if row.format == "csr" {
            csr.push(group(s.mean_ns()));
        }
    }
    let scope = "One dense row · median of six processes";
    let mut figures = vec![
        (
            "row-projection-dense",
            panel("Warm request (ns)", scope, false, 1, &dense)?,
        ),
        (
            "row-projection-csr",
            panel(
                "Warm request (ns)",
                "One CSR row · median of six processes",
                false,
                1,
                &csr,
            )?,
        ),
        (
            "row-projection-tail",
            panel("Request p99 (ns)", scope, false, 1, &tail)?,
        ),
        (
            "row-projection-ram",
            panel("Peak RAM (MiB)", scope, false, 3, &peaks)?,
        ),
    ];
    figures.extend(ensemble(data, write)?);
    Ok(figures)
}

fn ensemble(data: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let rows = ENSEMBLE.summaries(data)?;
    let decision = ENSEMBLE.decision(&rows);
    ensure!(
        decision.adopt() && decision.improved == 9 && decision.tail_misses == 1,
        "shared-input measurements disagree with the manual"
    );
    tables(&rows, "ensemble-inputs", "Shared", write)?;
    let (mut singles, mut batches, mut tail, mut peaks) = (vec![], vec![], vec![], vec![]);
    for row in rows.iter().filter(|r| !r.control()) {
        let group = |[x, y]: [f64; 2]| Group {
            title: row.name(),
            bars: vec![("Before", x), ("Shared", y)],
        };
        let s = &row.stats;
        if row.batch == 1 {
            singles.push(group(s.mean_ns()));
        } else {
            batches.push(group(s.mean_ns().map(|n| n / 1000.)));
            tail.push(group(s.latency_ns.map(|q| q[2] / 1000.)));
            peaks.push(group(peak(row)));
        }
    }
    let scope = "Up to 64 raw rows · three resident fits";
    Ok(vec![
        (
            "ensemble-inputs-one",
            panel(
                "Warm request (ns)",
                "One raw row · three resident fits",
                false,
                1,
                &singles,
            )?,
        ),
        (
            "ensemble-inputs-batch",
            panel("Warm request (µs)", scope, false, 2, &batches)?,
        ),
        (
            "ensemble-inputs-tail",
            panel("Request p99 (µs)", scope, false, 2, &tail)?,
        ),
        (
            "ensemble-inputs-ram",
            panel("Peak RAM (MiB)", scope, false, 3, &peaks)?,
        ),
    ])
}

// Tables::add has already required both peaks for every published workload.
fn peak(row: &Row) -> [f64; 2] {
    let t = &row.stats.time;
    [&t.previous, &t.current].map(|m| m.peak_mib.expect("validated process peak"))
}

fn tables(rows: &[Row], prefix: &str, after: &str, write: bool) -> Result<()> {
    let mut tables = Tables::without_session();
    let mut records = vec![];
    let mut times = String::from(
        "| Model · Input · Batch | ns/request ↓ | Paired Δ ns | Change | Faster |\n| --- | ---: | ---: | ---: | ---: |\n",
    );
    let mut controls = times.clone();
    let mut rates = String::from(
        "| Input | Requests/s ↑ | Rows/s ↑ | Range of Δ ns | Requests per process |\n| --- | ---: | ---: | ---: | ---: |\n",
    );
    let mut flags =
        String::from("| Input | p99 ns ↓ | Paired Δ ns | Change |\n| --- | ---: | ---: | ---: |\n");
    let mut heap = format!(
        "| Input | Allocations ↓ | Bytes allocated ↓ | Zero ticks · Before → {after} |\n| --- | ---: | ---: | ---: |\n",
    );
    for row in rows {
        let s = &row.stats;
        let input = match row.format {
            "dense" => "Dense",
            "csr" => "CSR",
            "embeddings" => "Vectors",
            "raw" => "Raw",
            "solo" => "Solo",
            _ => anyhow::bail!("unexpected row input"),
        };
        let batch = if row.batch == 1 { "1 row" } else { "Up to 64" };
        let title = row.name();
        let label = format!("{title} · {input} · {batch}");
        tables.add(&label, s)?;
        let [a, b] = s.mean_ns();
        writeln!(
            if row.control() {
                &mut controls
            } else {
                &mut times
            },
            "| {label} | {a:.1} → {b:.1} | {:+.1} | {:+.2}% | {}/6 |",
            s.delta_ns(),
            s.change_percent(),
            s.time.faster
        )?;
        if !criteria(&s.rounds, 5).tail_ok {
            let [x, y] = s.latency_ns.map(|q| q[2]);
            writeln!(
                flags,
                "| {label} | {x} → {y} | {:+.1} | {:+.2}% |",
                s.p99_delta_ns,
                100. * s.p99_delta_ns / x
            )?;
        }
        let per_second = metric(
            s.rounds
                .map(|pair| pair.map(|r| row.rows_per_process as f64 * 1e9 / r.elapsed_ns as f64)),
            true,
        );
        let rate = |v: f64| grouped(v.round_ties_even() as u64);
        let [lo, hi] = s.range_ns;
        let [x, y] = s.calls_per_second.map(rate);
        writeln!(
            rates,
            "| {label} | {x} → {y} | {} → {} | {lo:+.1} to {hi:+.1} | {} |",
            rate(per_second.previous),
            rate(per_second.current),
            grouped(s.calls as u64)
        )?;
        let [before, current] = &row.events;
        ensure!(
            before.reallocations == 0 && current.reallocations == 0,
            "unexpected buffer resize"
        );
        let counts = |a, b| {
            if a == b {
                grouped(a)
            } else {
                format!("{} → {}", grouped(a), grouped(b))
            }
        };
        let [x, y] = s.zero_ticks.map(|n| grouped(n as u64));
        writeln!(
            heap,
            "| {label} | {} | {} | {x} → {y} |",
            counts(before.allocations, current.allocations),
            counts(before.allocated_bytes, current.allocated_bytes)
        )?;
        let mut record = measurements(s, "requests_per_second");
        record["name"] = title.into();
        record["input"] = input.into();
        record["batch"] = batch.into();
        record["primary"] = row.primary().into();
        record["rows"] = row.rows_per_process.into();
        record["rows_per_second"] = json!(per_second);
        records.push(record);
    }
    tables.generate(prefix, write)?;
    for (suffix, table) in [
        ("time", times),
        ("controls", controls),
        ("rates", rates),
        ("flags", flags),
        ("heap", heap),
    ] {
        generated(&format!("design/{prefix}-{suffix}.md"), &table, write)?;
    }
    generated(
        &format!("design/{prefix}.json"),
        &format!("{}\n", json!(records)),
        write,
    )
}
