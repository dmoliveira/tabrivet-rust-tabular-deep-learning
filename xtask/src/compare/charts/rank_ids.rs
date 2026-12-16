//! The SDK operation excludes decoding. Keep its clocks and peaks separate
//! from streaming CSV, including for the all-singleton negative control.
use super::{Group, generated, grouped, list, number, panel};
use crate::compare::paired::ranking::ids;
use anyhow::{Context, Result, bail};
use std::{fmt::Write, path::Path};

pub(super) fn figures(data: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let study = ids::verified(data)?;
    let mut plots = std::array::from_fn::<_, 4, _>(|_| vec![]);
    let mut clocks = String::from(
        "| Input · passes | Mode | Score ms ↓ | Paired Δ ms · wins | M rows/s ↑ | Wall ms ↓ | Paired Δ ms · wins |\n| --- | --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut peaks = String::from(
        "| Input | Mode | Peak bytes ↓ | Peak MiB ↓ | Paired Δ bytes · wins |\n| --- | --- | ---: | ---: | ---: |\n",
    );
    for result in list(&study["results"])? {
        let request = &result["request"];
        let title = match request["dataset"].as_str() {
            Some("retail") => "Retail",
            Some("msweb") => "Microsoft Web",
            Some("restaurants") => "Restaurants",
            Some("singletons") => "Singletons",
            _ => bail!("unknown ranking input"),
        };
        let mode = match request["layout"].as_str() {
            Some("separate") => "Two files",
            Some("combined") => "One file",
            Some("sdk") => "SDK",
            _ => bail!("unknown ranking mode"),
        };
        let pair = |field: &str| -> Result<_> {
            Ok([
                number(&result[field]["previous"])?,
                number(&result[field]["current"])?,
            ])
        };
        let delta = |field: &str, digits: usize| -> Result<_> {
            let diff = number(&result[field]["paired_delta"])?;
            let wins = result[field]["wins"].as_u64().context("paired wins")?;
            Ok(format!("{diff:+.digits$} · {wins}/6"))
        };
        let [a, b] = pair("operation_ms")?;
        let [x, y] = pair("wall_ms")?;
        let [p, q] = pair("peak_mib")?;
        let [c, d] = pair("peak_bytes")?.map(|v| grouped(v as u64));
        let rate = &result["rows_per_second_at_median"];
        let (u, v) = (number(&rate[0])? / 1e6, number(&rate[1])? / 1e6);
        writeln!(
            clocks,
            "| {title} ×{} | {mode} | {a:.3} → {b:.3} | {} | {u:.2} → {v:.2} | {x:.3} → {y:.3} | {} |",
            grouped(request["passes"].as_u64().context("passes")?),
            delta("operation_ms", 3)?,
            delta("wall_ms", 3)?
        )?;
        writeln!(
            peaks,
            "| {title} | {mode} | {c} → {d} | {p:.3} → {q:.3} | {} |",
            delta("peak_bytes", 0)?
        )?;
        let bars = |before, after| Group {
            title,
            bars: vec![("Before", before), ("Reuse", after)],
        };
        if mode == "Two files" {
            plots[0].push(bars(x, y));
            plots[1].push(bars(p, q));
        } else if mode == "SDK" {
            plots[2].push(bars(u, v));
            plots[3].push(bars(p, q));
        }
    }
    generated("design/rank-ids-time.md", &clocks, write)?;
    generated("design/rank-ids-ram.md", &peaks, write)?;
    let [wall, peak, rate, loaded] = plots;
    let csv = "Two CSVs · six process pairs · one pass";
    let sdk = "Rust SDK · six pairs · preloaded rows";
    Ok(vec![
        (
            "rank-ids-wall",
            panel("Wall time (ms)", csv, false, 3, &wall)?,
        ),
        (
            "rank-ids-ram",
            panel("Peak RAM (MiB)", csv, false, 3, &peak)?,
        ),
        (
            "rank-ids-rate",
            panel("Million rows/s", sdk, true, 2, &rate)?,
        ),
        (
            "rank-ids-sdk-ram",
            panel("Peak RAM (MiB)", sdk, false, 3, &loaded)?,
        ),
    ])
}
