//! Paired query clocks shared by the SDK and projection comparisons.
use super::{Group, call_tables::Tables, generated, grouped, panel};
use crate::compare::{calls::Summary, paired::ranking::Dataset, rank_session};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::{fmt::Write, path::Path};

pub(super) fn name(dataset: Dataset, format: &str) -> Result<String> {
    let input = match format {
        "dense" => "Dense",
        "rows" => "Rows",
        "csr" => "CSR",
        "embeddings" => "Vectors",
        _ => anyhow::bail!("unknown ranking input"),
    };
    Ok(format!("{} · {input}", dataset.title()))
}

pub(super) fn time_table() -> String {
    String::from(
        "| Input · API | ns/query ↓ | Paired Δ ns | Change | Faster |\n| --- | ---: | ---: | ---: | ---: |\n",
    )
}

pub(super) fn time(table: &mut String, name: &str, api: &str, stats: &Summary) -> Result<()> {
    let [a, b] = stats.mean_ns();
    writeln!(
        table,
        "| {name} · {api} | {a:.1} → {b:.1} | {:+.1} | {:+.2}% | {}/6 |",
        stats.delta_ns(),
        stats.change_percent(),
        stats.time.faster
    )?;
    Ok(())
}

pub(super) struct Queries {
    tables: Tables,
    rates: String,
    records: Vec<Value>,
}

impl Queries {
    pub fn new() -> Self {
        Self {
            tables: Tables::new(),
            rates: String::from(
                "| Input | Queries/s ↑ | Range of Δ ns | Calls per process |\n| --- | ---: | ---: | ---: |\n",
            ),
            records: vec![],
        }
    }

    pub fn add(
        &mut self,
        name: &str,
        api: Option<&str>,
        primary: bool,
        s: &Summary,
        buffers: Option<[usize; 2]>,
    ) -> Result<[f64; 2]> {
        let label = api.map_or_else(|| name.to_owned(), |a| format!("{name} · {a}"));
        let rss = self.tables.add(&label, s)?;
        let [lo, hi] = s.range_ns;
        let [x, y] = s
            .calls_per_second
            .map(|v| grouped(v.round_ties_even() as u64));
        writeln!(
            self.rates,
            "| {label} | {x} → {y} | {lo:+.1} to {hi:+.1} | {} |",
            grouped(s.calls as u64)
        )?;
        let mut record = s.measurements("queries_per_second");
        record["name"] = name.into();
        record["primary"] = primary.into();
        if let Some(api) = api {
            record["api"] = api.into();
        }
        if let Some(bytes) = buffers {
            record["session_buffer_bytes"] = json!(bytes);
        }
        self.records.push(record);
        Ok(rss)
    }

    pub fn generate(self, prefix: &str, write: bool) -> Result<()> {
        self.tables.generate(prefix, write)?;
        generated(&format!("design/{prefix}-rates.md"), &self.rates, write)?;
        generated(
            &format!("design/{prefix}.json"),
            &format!("{}\n", json!(self.records)),
            write,
        )
    }
}

pub(super) fn figures(data: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let mut queries = Queries::new();
    let mut times = String::from(
        "| Input | ns/query ↓ | Paired Δ ns | Change | Faster | Speed criteria met? |\n| --- | ---: | ---: | ---: | ---: | --- |\n",
    );
    let mut memory = String::from(
        "| Input | Queries | Allocations ↓ | Resizes ↓ | Frees ↓ | Bytes allocated ↓ | Session buffers (bytes) |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let (mut dense, mut vectors, mut tail, mut peaks) = (vec![], vec![], vec![], vec![]);
    for row in rank_session::summaries(data)? {
        let s = &row.stats;
        let title = row.dataset.title();
        let name = name(row.dataset, row.format)?;
        let primary = row.dataset == Dataset::Retail && row.format == "dense";
        let rss = queries.add(&name, None, primary, s, None)?;
        let [a, b] = s.mean_ns();
        writeln!(
            times,
            "| {name} | {a:.1} → {b:.1} | {:+.1} | {:+.2}% | {}/6 | {} |",
            s.delta_ns(),
            s.change_percent(),
            s.time.faster,
            if row.recommended() { "Yes" } else { "No" }
        )?;
        let e = &row.batch;
        writeln!(
            memory,
            "| {name} | {} | {} → 0 | {} → 0 | {} → 0 | {} → 0 | {} |",
            row.queries,
            grouped(e.allocations),
            grouped(e.reallocations),
            grouped(e.frees),
            grouped(e.allocated_bytes),
            s.buffers
        )?;
        let group = |[x, y]: [f64; 2]| Group {
            title,
            bars: vec![("Batch", x), ("Session", y)],
        };
        if row.format == "dense" {
            dense.push(group([a, b]));
            tail.push(group(s.latency_ns.map(|q| q[2])));
            peaks.push(group(rss));
        } else if row.format == "embeddings" {
            vectors.push(group([a, b]));
        }
    }
    ensure!(queries.records.len() == 12 && dense.len() == 3 && vectors.len() == 3);
    queries.generate("rank-session", write)?;
    generated("design/rank-session-time.md", &times, write)?;
    generated("design/rank-session-allocations.md", &memory, write)?;
    let rows = "Dense inputs · median of six processes";
    let cached = "Cached vectors · median of six processes";
    Ok(vec![
        (
            "rank-session-dense",
            panel("Warm query (ns)", rows, false, 1, &dense)?,
        ),
        (
            "rank-session-vectors",
            panel("Warm query (ns)", cached, false, 1, &vectors)?,
        ),
        (
            "rank-session-tail",
            panel("Query p99 (ns)", rows, false, 1, &tail)?,
        ),
        (
            "rank-session-ram",
            panel("Peak RAM (MiB)", rows, false, 3, &peaks)?,
        ),
    ])
}
