//! Check the replay benchmark against the frozen command and process order.
use super::generated;
use crate::compare::{digest, trials::metric, valid_hash};
use anyhow::{Result, ensure};
use serde::Deserialize;
use std::{fmt::Write, path::Path};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Row {
    job: String,
    round: usize,
    order: usize,
    version: String,
    wall_ns: u64,
    peak_rss_bytes: u64,
    stdout_sha256: String,
    exe_sha256: String,
}

pub(super) fn table(data: &Path, write: bool) -> Result<()> {
    let path = data.join("native-archive-reads.csv");
    ensure!(
        digest(&path)? == "51d4caa163c8c47afc38518ea1f5889a46450d86d207297b9976a4fea34df1ba",
        "changed archive replay measurements"
    );
    let rows = csv::Reader::from_path(path)?
        .deserialize()
        .collect::<csv::Result<Vec<Row>>>()?;
    let binaries = [
        "e9d30ec3064ab163710a4d819a9dbd3c44b3104cf37680c7e47f32aca6134461",
        "0103b72c816fadc42cd8b1b3e7fd4561195d7e9d95543e7452dee27e7f9f8523",
    ];
    let jobs = ["charts", "history-speed", "hash-buckets"];
    ensure!(rows.len() == jobs.len() * 14, "missing replay processes");
    let mut table = String::from(
        "| Command | Wall ms ↓ | Paired Δ ms | Faster | Peak MiB ↓ | Paired Δ MiB |\n| --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    for (job, rows) in jobs.into_iter().zip(rows.as_chunks::<14>().0) {
        let mut wall = [[0.; 2]; 6];
        let mut peak = [[0.; 2]; 6];
        for (round, pair) in rows.as_chunks::<2>().0.iter().enumerate() {
            for (order, row) in pair.iter().enumerate() {
                let side = if matches!(round, 2 | 4 | 6) {
                    1 - order
                } else {
                    order
                };
                ensure!(
                    row.job == job
                        && row.round == round
                        && row.order == order + 1
                        && row.version == ["before", "after"][side]
                        && row.exe_sha256 == binaries[side]
                        && valid_hash(&row.stdout_sha256)
                        && row.stdout_sha256 == rows[0].stdout_sha256
                        && row.wall_ns > 0
                        && row.peak_rss_bytes > 0,
                    "mismatched {job} replay in round {round}"
                );
                if round != 0 {
                    wall[round - 1][side] = row.wall_ns as f64 / 1e6;
                    peak[round - 1][side] = row.peak_rss_bytes as f64 / 1_048_576.;
                }
            }
        }
        let (w, p) = (metric(wall, false), metric(peak, false));
        let flag = if job == "charts" { "" } else { " --archive" };
        writeln!(
            table,
            "| `{job}{flag}` | {:.2} → {:.2} | {:+.2} | {}/6 | {:.3} → {:.3} | {:+.3} |",
            w.previous, w.current, w.paired_delta, w.wins, p.previous, p.current, p.paired_delta
        )?;
    }
    generated("design/archive-reads.md", &table, write)
}
