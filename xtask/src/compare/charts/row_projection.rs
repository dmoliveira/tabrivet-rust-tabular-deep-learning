//! Count actual rows on each pass, including the final short request.
use super::{
    Group,
    call_tables::{Tables, measurements},
    generated, grouped, panel,
};
use crate::compare::{calls::criteria, paired::piecewise::inference::PROJECTION, trials::metric};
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
    let mut heap = String::from(
        "| Input | Allocations ↓ | Bytes allocated ↓ | Zero ticks · Before → Fixed 32 |\n| --- | ---: | ---: | ---: |\n",
    );
    let (mut dense, mut csr, mut tail, mut peaks) = (vec![], vec![], vec![], vec![]);
    for row in rows {
        let s = &row.stats;
        let input = match row.format {
            "dense" => "Dense",
            "csr" => "CSR",
            "embeddings" => "Vectors",
            _ => anyhow::bail!("unexpected row input"),
        };
        let batch = if row.batch == 1 { "1 row" } else { "Up to 64" };
        let title = row.name();
        let label = format!("{title} · {input} · {batch}");
        let rss = tables.add(&label, s)?;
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
        let events = &row.events[0];
        ensure!(events.reallocations == 0, "unexpected buffer resize");
        let [x, y] = s.zero_ticks.map(|n| grouped(n as u64));
        writeln!(
            heap,
            "| {label} | {} | {} | {x} → {y} |",
            grouped(events.allocations),
            grouped(events.allocated_bytes)
        )?;
        let mut record = measurements(s, "requests_per_second");
        record["name"] = title.into();
        record["input"] = input.into();
        record["batch"] = batch.into();
        record["primary"] = row.primary().into();
        record["rows"] = row.rows_per_process.into();
        record["rows_per_second"] = json!(per_second);
        records.push(record);
        if row.batch == 1 {
            let group = |[x, y]: [f64; 2]| Group {
                title,
                bars: vec![("Before", x), ("Fixed 32", y)],
            };
            if row.format == "dense" {
                dense.push(group([a, b]));
                tail.push(group(s.latency_ns.map(|q| q[2])));
                peaks.push(group(rss));
            } else if row.format == "csr" {
                csr.push(group([a, b]));
            }
        }
    }
    tables.generate("row-projection", write)?;
    for (suffix, table) in [
        ("time", times),
        ("controls", controls),
        ("rates", rates),
        ("flags", flags),
        ("heap", heap),
    ] {
        generated(&format!("design/row-projection-{suffix}.md"), &table, write)?;
    }
    generated(
        "design/row-projection.json",
        &format!("{}\n", json!(records)),
        write,
    )?;
    let scope = "One dense row · median of six processes";
    Ok(vec![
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
    ])
}
