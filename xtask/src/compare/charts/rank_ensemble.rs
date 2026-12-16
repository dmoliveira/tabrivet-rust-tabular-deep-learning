//! Compare complete orders with the validation rule fixed before testing.
use super::{Group, generated, grouped, number, panel, rank_weighting::label, scaled_panel};
use crate::compare::paired::ranking::{Dataset, Method, ensemble};
use anyhow::{Context, Result, ensure};
use serde_json::json;
use std::{collections::BTreeMap, fmt::Write, path::Path};

// The score triples are verified against all three complete score exports.
// IDs and grades come from the same bundled CSV in its original row order.
fn example(scores: &[[f64; 3]], write: bool) -> Result<()> {
    let mut rows = csv::Reader::from_path("examples/restaurants/validation.csv")?;
    let mut diners = BTreeMap::<String, Vec<_>>::new();
    for (i, record) in rows.records().enumerate() {
        let row = record?;
        let triple = scores.get(i).context("missing validation scores")?;
        diners.entry(row[0].to_owned()).or_default().push(json!([
            &row[1],
            row[2].parse::<u8>()?,
            triple
        ]));
    }
    ensure!(diners.len() == 28 && diners.values().map(Vec::len).sum::<usize>() == scores.len());
    let view = json!({"diners":diners, "seeds":crate::compare::paired::SEEDS});
    generated(
        "design/rank-ensemble-view.json",
        &format!("{view}\n"),
        write,
    )
}

pub(super) fn figures(data: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let study = ensemble::verified(data)?;
    example(&study.example, write)?;
    let mut quality = String::from(
        "| Dataset | Split | Model | Seed 42 | Mean | Δ NDCG@10 ↑ | Δ with reversed ties ↑ |\n| --- | --- | --- | ---: | ---: | ---: | ---: |\n",
    );
    let mut matches = String::from(
        "| Test | MAP@10 ↑ · one | Mean | Hit@1 ↑ · one | Mean | Model bytes ↓ · one | Three |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut costs = String::from(
        "| Validation | Models | Load ms ↓ | Evaluate ms ↓ | Wall ms ↓ | Exit peak bytes ↓ | MiB ↓ |\n| --- | --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut pairs = String::from(
        "| Validation | Comparison | Δ load ms | Δ evaluate ms | Δ wall ms | Δ peak bytes | Δ peak MiB |\n| --- | --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let [mut validation, mut test, mut time, mut ram] = std::array::from_fn(|_| vec![]);
    for group in study.quality.as_chunks::<2>().0 {
        let [q, xgb] = group;
        let name = q.dataset.title();
        ensure!(q.dataset == xgb.dataset && q.split == xgb.split && xgb.method == Method::XGBoost);
        // XGBoost's frozen deterministic outputs coincide for all three seeds.
        xgb.single.check(&xgb.mean)?;
        xgb.single_reversed.check(&xgb.mean_reversed)?;
        let tree = xgb.single.at_k[3].ndcg;
        let single = q.single.at_k[3].ndcg;
        let mean = q.mean.at_k[3].ndcg;
        let chart = Group {
            title: name,
            bars: vec![("Seed 42", single), ("Mean", mean), ("XGBoost", tree)],
        };
        if q.split == "test" {
            test.push(chart);
        } else {
            validation.push(chart);
        }
        for r in group {
            let a = r.single.at_k[3].ndcg;
            let b = r.mean.at_k[3].ndcg;
            let reversed = r.mean_reversed.at_k[3].ndcg - r.single_reversed.at_k[3].ndcg;
            writeln!(
                quality,
                "| {name} | {} | {} | {a:.6} | {b:.6} | {:+.6} | {reversed:+.6} |",
                r.split,
                label(r.method),
                b - a
            )?;
            if r.split == "test" {
                writeln!(
                    matches,
                    "| {name} · {} | {:.6} | {:.6} | {:.6} | {:.6} | {} | {} |",
                    label(r.method),
                    r.single.at_k[3].map,
                    r.mean.at_k[3].map,
                    r.single.at_k[0].hit_rate,
                    r.mean.at_k[0].hit_rate,
                    grouped(r.model_bytes[0]),
                    grouped(r.model_bytes.iter().sum())
                )?;
            }
        }
    }
    for cost in study.costs {
        let name = serde_json::from_value::<Dataset>(cost["dataset"].clone())?.title();
        let before = &cost["resident_vs_single"];
        let after = &cost["stream_vs_resident"];
        let mut wall = Group {
            title: name,
            bars: vec![],
        };
        let mut peak = Group {
            title: name,
            bars: vec![],
        };
        for (mode, row, key) in [
            ("Single", before, "previous"),
            ("Resident", before, "current"),
            ("Stream", after, "current"),
        ] {
            let metric = |m: &str| number(&row[m][key]);
            let ms = metric("wall_ms")?;
            let mib = metric("peak_mib")?;
            wall.bars.push((mode, ms));
            peak.bars.push((mode, mib));
            writeln!(
                costs,
                "| {name} | {mode} | {:.3} | {:.3} | {ms:.3} | {} | {mib:.3} |",
                metric("load_ms")?,
                metric("evaluate_ms")?,
                grouped(metric("peak_bytes")? as u64)
            )?;
        }
        time.push(wall);
        ram.push(peak);
        for (comparison, row) in [("Resident − single", before), ("Stream − resident", after)] {
            write!(pairs, "| {name} | {comparison} |")?;
            for key in [
                "load_ms",
                "evaluate_ms",
                "wall_ms",
                "peak_bytes",
                "peak_mib",
            ] {
                let digits = if key == "peak_bytes" { 0 } else { 3 };
                write!(
                    pairs,
                    " {:+.digits$} ({}/6) |",
                    number(&row[key]["paired_delta"])?,
                    row[key]["wins"]
                )?;
            }
            pairs.push('\n');
        }
    }
    generated("design/rank-ensemble-quality.md", &quality, write)?;
    generated("design/rank-ensemble-matches.md", &matches, write)?;
    generated("design/rank-ensemble-costs.md", &costs, write)?;
    generated("design/rank-ensemble-pairs.md", &pairs, write)?;
    let subtitle = "Validation · median of six processes";
    Ok(vec![
        (
            "rank-ensemble-validation",
            scaled_panel(
                "Validation NDCG@10",
                "RankNet and XGBoost · scale 0–1",
                true,
                5,
                &validation,
                1.,
            )?,
        ),
        (
            "rank-ensemble-test",
            scaled_panel(
                "Test NDCG@10",
                "RankNet and XGBoost · scale 0–1",
                true,
                5,
                &test,
                1.,
            )?,
        ),
        (
            "rank-ensemble-time",
            panel("Wall time (ms)", subtitle, false, 2, &time)?,
        ),
        (
            "rank-ensemble-ram",
            panel("Peak RAM (MiB)", subtitle, false, 3, &ram)?,
        ),
    ])
}
