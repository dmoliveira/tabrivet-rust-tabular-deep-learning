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
        buffers: Option<Value>,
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
            record["session_buffer_bytes"] = bytes;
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
    let mut charts = session_figures(rank_session::summaries(data)?, false, write)?;
    charts.extend(session_figures(
        rank_session::ensemble::summaries(data)?,
        true,
        write,
    )?);
    Ok(charts)
}

fn session_figures(
    summaries: Vec<rank_session::Summary>,
    ensemble: bool,
    write: bool,
) -> Result<Vec<(&'static str, String)>> {
    let (prefix, primary_format, other_format) = if ensemble {
        ("ensemble-session", "rows", "csr")
    } else {
        ("rank-session", "dense", "embeddings")
    };
    let mut queries = Queries::new();
    let mut times = String::from(
        "| Input | ns/query ↓ | Paired Δ ns | Change | Faster | Speed criteria met? |\n| --- | ---: | ---: | ---: | ---: | --- |\n",
    );
    let mut memory = String::from(
        "| Input | Queries | Allocations ↓ | Resizes ↓ | Frees ↓ | Bytes allocated ↓ | Session buffers (bytes) |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let (mut warm, mut other, mut tail, mut peaks) = (vec![], vec![], vec![], vec![]);
    for row in summaries {
        let s = &row.stats;
        let title = row.dataset.title();
        let name = name(row.dataset, row.format)?;
        let primary = row.dataset == Dataset::Retail && row.format == primary_format;
        let rss = queries.add(&name, None, primary, s, ensemble.then(|| s.buffers.into()))?;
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
        // For three models, use µs on the small plots so the longest
        // labels fit. Keep the full ns readings in tables and the viewer.
        let scale = |ns| if ensemble { ns / 1e3 } else { ns };
        if row.format == primary_format {
            warm.push(group([a, b].map(scale)));
            tail.push(group(s.latency_ns.map(|q| scale(q[2]))));
            peaks.push(group(rss));
        } else if row.format == other_format {
            other.push(group([a, b].map(scale)));
        }
    }
    ensure!(queries.records.len() == if ensemble { 9 } else { 12 });
    ensure!(warm.len() == 3 && other.len() == 3);
    queries.generate(prefix, write)?;
    generated(&format!("design/{prefix}-time.md"), &times, write)?;
    generated(&format!("design/{prefix}-allocations.md"), &memory, write)?;
    if ensemble {
        let rows = "Raw rows · median of six processes";
        let csr = "Sparse rows · median of six processes";
        return Ok(vec![
            (
                "ensemble-session-rows",
                panel("Warm query (µs)", rows, false, 2, &warm)?,
            ),
            (
                "ensemble-session-csr",
                panel("Warm query (µs)", csr, false, 2, &other)?,
            ),
            (
                "ensemble-session-tail",
                panel("Query p99 (µs)", rows, false, 2, &tail)?,
            ),
            (
                "ensemble-session-ram",
                panel("Peak RAM (MiB)", rows, false, 3, &peaks)?,
            ),
        ]);
    }
    let rows = "Dense inputs · median of six processes";
    let cached = "Cached vectors · median of six processes";
    Ok(vec![
        (
            "rank-session-dense",
            panel("Warm query (ns)", rows, false, 1, &warm)?,
        ),
        (
            "rank-session-vectors",
            panel("Warm query (ns)", cached, false, 1, &other)?,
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
