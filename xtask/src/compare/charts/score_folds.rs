//! Follow a real prediction into the source CSV. Show one record per fold
//! (in order of appearance, not fold ID order) and the final record.
use super::{Group, generated, grouped, number, panel};
use crate::compare::paired::{
    folds::cv::out_of_fold::Published,
    score_folds::{Input, published},
    time_folds::backtest::Study,
};
use anyhow::{Context, Result, ensure};
use csv::StringRecord;
use serde_json::{Value, json};
use std::fmt::Write;

fn title(case: &str) -> &'static str {
    match case {
        "cars" => "Cars",
        "restaurants" => "Restaurants",
        "motion" => "Motion",
        "Expanding" => "Energy · Expanding",
        "Rolling" => "Energy · Rolling",
        _ => unreachable!("fixed scoring cases"),
    }
}

fn examples(input: &Input<'_>, score: &Value) -> Result<Value> {
    let first = score["first_source_row"].as_u64().context("first record")?;
    let mut source = csv::Reader::from_path(&input.source)?;
    let label = source
        .headers()?
        .iter()
        .position(|s| s == input.target)
        .context("target")?;
    let mut predictions = csv::Reader::from_reader(input.csv);
    let mut row = StringRecord::new();
    let mut output = StringRecord::new();
    let mut seen = [false; 5];
    let mut records = vec![];
    for id in 1..first + input.rows {
        ensure!(source.read_record(&mut row)?);
        if id < first {
            continue;
        }
        ensure!(predictions.read_record(&mut output)? && output[0].parse::<u64>()? == id);
        let fold = output[1].parse::<usize>()?;
        let export = id - first + 1;
        let visited = seen.get_mut(fold).context("unexpected fold")?;
        if *visited && export != input.rows {
            continue;
        }
        *visited = true;
        let actual = row[label].parse::<usize>()?;
        let mut pair = json!({
            "source":id, "export":export, "fold":fold,
            "actual":actual, "output":output[2].parse::<f64>()?,
            "id":&row[0],
        });
        match input.case {
            "motion" => pair["probability"] = output[3 + actual].parse::<f64>()?.into(),
            "cars" | "restaurants" => pair["option"] = (&row[1]).into(),
            _ => (),
        }
        records.push(pair);
    }
    ensure!(
        records.len() == 6
            && !source.read_record(&mut row)?
            && !predictions.read_record(&mut output)?
    );
    Ok(json!(records))
}

fn result(report: &Value) -> Result<String> {
    Ok(match report["kind"].as_str() {
        Some("ranking") => {
            let at = &report["at_k"][1];
            ensure!(at["k"] == 3);
            format!(
                "MAP@3 ↑ {:.6} · recall@3 ↑ {:.6}",
                number(&at["map"])?,
                number(&at["recall"])?
            )
        }
        Some("classification") => format!(
            "Log loss ↓ {:.6} · accuracy ↑ {:.2}%",
            number(&report["log_loss"])?,
            number(&report["accuracy"])? * 100.
        ),
        Some("regression") => format!(
            "RMSE ↓ {:.4} Wh · MAE ↓ {:.4} Wh",
            number(&report["rmse"])?,
            number(&report["mae"])?
        ),
        _ => anyhow::bail!("unknown scoring task"),
    })
}

pub(super) fn figures(
    grouped_runs: &Published,
    weekly_runs: &Study,
    write: bool,
) -> Result<[(&'static str, String); 2]> {
    let mut seeds = String::from(
        "| Case | Seed | Report (bytes) | Export (bytes) | Pooled score |\n| --- | ---: | ---: | ---: | --- |\n",
    );
    let mut views = vec![];
    let cases = published(grouped_runs, weekly_runs, |input, score| {
        views.push(json!({
            "case":input.case, "title":title(input.case), "seed":input.seed,
            "source":score["last_source_row"], "rows":input.rows,
            "records":examples(input,score)?, "score":result(score)?,
        }));
        Ok(())
    })?;
    let mut costs = String::from(
        "| Case | Wall ↓ (ms) | Timer ↓ (ms) | Exit peak ↓ bytes (MiB) | Pre-report peak ↓ bytes (MiB) |\n| --- | ---: | ---: | ---: | ---: |\n",
    );
    let mut sizes = String::from(
        "| Case | Scored rows | Source (bytes) | Former write ↓ | Former reread ↓ | New write + reread ↓ |\n| --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let (mut time, mut ram) = (vec![], vec![]);
    for (case, runs) in cases.iter().zip(views.as_chunks::<3>().0) {
        let title = title(case.case);
        for (i, run) in runs.iter().enumerate() {
            ensure!(run["case"] == case.case);
            writeln!(
                seeds,
                "| {title} | {} | {} | {} | {} |",
                run["seed"],
                grouped(case.report_bytes[i] as u64),
                grouped(case.export_bytes[i] as u64),
                run["score"].as_str().context("score")?
            )?;
        }
        writeln!(
            sizes,
            "| {title} | {} | {} | {} | {} | {} |",
            grouped(case.rows),
            grouped(case.source_bytes),
            grouped(case.former_label_write_bytes as u64),
            grouped(case.former_label_read_bytes as u64),
            grouped(case.temporary_label_bytes as u64)
        )?;
        let c = &case.cost;
        let wall = c.wall_seconds * 1e3;
        let timer = c.elapsed_seconds * 1e3;
        let exit = c.peak_rss_mib.context("published exit peak")?;
        let before = c.pre_report_peak_mib.context("published internal peak")?;
        writeln!(
            costs,
            "| {title} | {wall:.6} | {timer:.6} | {} ({exit:.6}) | {} ({before:.6}) |",
            grouped(c.peak_rss_bytes.context("exit bytes")?),
            grouped(c.pre_report_peak_bytes.context("internal bytes")?)
        )?;
        time.push(Group {
            title,
            bars: vec![("Wall", wall), ("Timer", timer)],
        });
        ram.push(Group {
            title,
            bars: vec![("Exit", exit), ("Pre-report", before)],
        });
    }
    generated("design/score-folds-costs.md", &costs, write)?;
    generated("design/score-folds-bytes.md", &sizes, write)?;
    generated("design/score-folds-seeds.md", &seeds, write)?;
    let data = serde_json::to_string(&views)?;
    ensure!(!data.contains("--") && !data.contains('<'));
    generated("design/score-folds.json", &format!("{data}\n"), write)?;
    let note = "Rescore · median of three fresh processes";
    Ok([
        (
            "score-folds-time",
            panel("Time (ms)", note, false, 4, &time)?,
        ),
        (
            "score-folds-ram",
            panel("Peak RSS (MiB)", note, false, 4, &ram)?,
        ),
    ])
}
