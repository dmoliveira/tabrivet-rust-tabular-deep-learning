//! Keep the timed four-trial searches distinct from the retrospective
//! exercise: which winner would each subset of the full grid have picked?
use super::{Group, generated, list, number, paired_costs, panel, scaled_panel};
use crate::compare::search_budget::draw_order;
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::fmt::Write;

fn trials(study: &Value, write: bool) -> Result<Vec<Value>> {
    let mut table = String::from(
        "| Trial | Width | Rate | Patience | Seed 42 | Seed 7 | Seed 123 | Mean ↑ | Epochs ↓ |\n| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut ranked = vec![];
    let trials = list(&study["archive"]["trials"])?;
    let winner = study["summaries"][0]["winner"].as_u64().context("winner")? as usize;
    let deployed = &trials[winner - 1]["runs"][0]["content_sha256"];
    for id in list(&study["summaries"][0]["order"])? {
        let t = &trials[id.as_u64().context("trial")? as usize - 1];
        let settings = &t["training"];
        let fits = list(&t["runs"])?;
        write!(
            table,
            "| {id} | {} | {} | {} |",
            t["model"]["width"], settings["learning_rate"], settings["patience"]
        )?;
        let mut epochs = 0;
        for f in fits {
            write!(table, " {:.6} |", number(&f["metrics"]["ndcg_at_10"])?)?;
            epochs += f["completed_epochs"].as_u64().context("epochs")?;
        }
        let mean = 1. - number(&t["mean_score"])?;
        writeln!(table, " {mean:.6} | {epochs} |")?;
        ranked.push(json!({
            "id":id, "mean":mean, "epochs":epochs, "first":fits[0]["metrics"]["ndcg_at_10"],
            "same_model":fits[0]["content_sha256"] == *deployed,
            "width":t["model"]["width"], "rate":settings["learning_rate"], "patience":settings["patience"]
        }));
    }
    generated("design/search-budget-trials.md", &table, write)?;
    Ok(ranked)
}

// The low bit represents the first trial on the stable leaderboard. The
// lowest set bit therefore identifies the winner, including exact ties.
fn subsets(ranked: &[Value]) -> Value {
    let mut counts = [[0; 3]; 12];
    for mask in 1u16..1 << 12 {
        let row = &mut counts[mask.count_ones() as usize - 1];
        let pick = mask.trailing_zeros() as usize;
        row[0] += 1;
        row[1] += i32::from(pick == 0);
        row[2] += i32::from(ranked[pick]["same_model"] == true);
    }
    json!(counts.map(|[total, winner, model]| json!({"total":total,"winner":winner,"model":model})))
}

pub(super) fn figures(study: &Value, write: bool) -> Result<Vec<(&'static str, String)>> {
    let mut scores = String::from(
        "| Search seed | Trials | Fits | Epochs kept / run | Winner | NDCG@10 ↑ | Gap ↓ |\n| --- | --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let ranked = trials(study, write)?;
    let mut samples = vec![];
    let mut quality = vec![];
    let mut epochs = vec![];
    for (s, label) in list(&study["summaries"])?
        .iter()
        .zip(["Full", "2026", "7", "123"])
    {
        let ids = if let Some(seed) = s["search_seed"].as_u64() {
            let order = draw_order(seed);
            let mut first = order[..4].to_vec();
            first.sort_unstable();
            ensure!(s["numbers"] == json!(first) && seed.to_string() == label);
            samples.push(json!({"seed":seed,"order":order}));
            first
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        } else {
            "1–12".into()
        };
        let ndcg = number(&s["ndcg"])?;
        writeln!(
            scores,
            "| {label} | {ids} | {} | {} / {} | {} | {ndcg:.6} | {:.6} |",
            s["fits"],
            s["selected_epochs"],
            s["epochs"],
            s["winner"],
            number(&s["gap"])?
        )?;
        quality.push((label, ndcg));
        epochs.push((label, number(&s["epochs"])?));
    }
    generated("design/search-budget-scores.md", &scores, write)?;
    let view = json!({"ranked":ranked, "samples":samples, "subsets":subsets(&ranked)});
    generated(
        "design/search-budget-view.json",
        &format!("{view}\n"),
        write,
    )?;

    let cost = &study["cost"];
    let mut table = String::from(
        "| Per search | Full | Sample | Paired Δ | Sample lower |\n| --- | ---: | ---: | ---: | ---: |\n",
    );
    paired_costs(&mut table, cost, "", "Sum of fit times (ms) ↓")?;
    generated("design/search-budget-costs.md", &table, write)?;
    let pair = |k: &str| -> Result<_> {
        Ok([Group {
            title: "Full grid vs. four sampled trials",
            bars: vec![
                ("Full", number(&cost[k]["previous"])?),
                ("Sample", number(&cost[k]["current"])?),
            ],
        }])
    };
    let title = "Full grid vs. samples by search seed";
    let pairs = "Restaurants · median of six commands";
    Ok(vec![
        (
            "search-budget-quality",
            scaled_panel(
                "NDCG@10",
                "Validation · mean over three model seeds",
                true,
                5,
                &[Group {
                    title,
                    bars: quality,
                }],
                1.,
            )?,
        ),
        (
            "search-budget-epochs",
            panel(
                "Training passes",
                "Completed epochs across all fits",
                false,
                0,
                &[Group {
                    title,
                    bars: epochs,
                }],
            )?,
        ),
        (
            "search-budget-time",
            panel("Wall time (ms)", pairs, false, 2, &pair("wall_ms")?)?,
        ),
        (
            "search-budget-ram",
            panel("Peak RAM (MiB)", pairs, false, 3, &pair("peak_mib")?)?,
        ),
    ])
}

pub(super) fn recovery(study: &Value, write: bool) -> Result<Vec<(&'static str, String)>> {
    let mut costs = String::from(
        "| Work counted | Restart | Resume | Paired Δ | Resume lower |\n| --- | ---: | ---: | ---: | ---: |\n",
    );
    paired_costs(
        &mut costs,
        &study["second_session"],
        "",
        "New fit times (ms) ↓",
    )?;
    generated("design/search-recovery-costs.md", &costs, write)?;
    let mut view = json!({"epochs":study["epochs"]});
    for name in ["second_session", "from_start", "including_sunk"] {
        let cost = &study[name];
        view[name] = json!({"wall_ms":cost["wall_ms"], "operation_ms":cost["operation_ms"], "peak_mib":cost["peak_mib"]});
    }
    generated(
        "design/search-recovery-view.json",
        &format!("{view}\n"),
        write,
    )?;
    let groups = |key: &str| -> Result<_> {
        let bars = |scope: &str, a, b| -> Result<_> {
            let cost = &study[scope][key];
            Ok(vec![
                (a, number(&cost["previous"])?),
                (b, number(&cost["current"])?),
            ])
        };
        Ok([
            Group {
                title: "After six fits: work left to do",
                bars: bars("second_session", "Restart", "Resume")?,
            },
            Group {
                title: "From scratch: all twelve fits",
                bars: bars("from_start", "One run", "Two runs")?,
            },
        ])
    };
    let subtitle = "Restaurants · median of six pairs";
    Ok(vec![
        (
            "search-recovery-time",
            panel("Wall time (ms)", subtitle, false, 2, &groups("wall_ms")?)?,
        ),
        (
            "search-recovery-ram",
            panel("Peak RAM (MiB)", subtitle, false, 3, &groups("peak_mib")?)?,
        ),
    ])
}

pub(super) fn extension(study: &Value, write: bool) -> Result<Vec<(&'static str, String)>> {
    let mut table = String::from(
        "| Work counted | Fresh | Extend | Paired Δ | Extend lower |\n| --- | ---: | ---: | ---: | ---: |\n",
    );
    let mut view = json!({"epochs":[study["epochs"][0][1],study["epochs"][1][1]]});
    for (name, label) in [("incremental", "Next · "), ("from_start", "All · ")] {
        let cost = &study[name];
        paired_costs(&mut table, cost, label, "New fit times (ms) ↓")?;
        for key in ["wall_ms", "operation_ms", "peak_mib", "output_bytes"] {
            view[name][key] = cost[key].clone();
        }
    }
    generated("design/search-extension-costs.md", &table, write)?;
    generated(
        "design/search-extension-view.json",
        &format!("{view}\n"),
        write,
    )?;

    let mut charts = vec![];
    for (name, title, key, scale, digits) in [
        ("search-extension-time", "Wall time (ms)", "wall_ms", 1., 2),
        ("search-extension-ram", "Peak RAM (MiB)", "peak_mib", 1., 3),
        (
            "search-extension-output",
            "Output (KiB)",
            "output_bytes",
            1024.,
            1,
        ),
    ] {
        let bars = |scope: &str, a, b| -> Result<_> {
            let cost = &study[scope][key];
            Ok(vec![
                (a, number(&cost["previous"])? / scale),
                (b, number(&cost["current"])? / scale),
            ])
        };
        let groups = [
            Group {
                title: "Four trials done: next command",
                bars: bars("incremental", "Fresh", "Extend")?,
            },
            Group {
                title: "All six trials: include the first four",
                bars: bars("from_start", "One run", "Two runs")?,
            },
        ];
        charts.push((
            name,
            panel(
                title,
                "Restaurants · median of six pairs",
                false,
                digits,
                &groups,
            )?,
        ));
    }
    let winners = &study["winners"];
    let quality = |key: &str| -> Result<_> {
        Ok(vec![
            ("4 trials", number(&winners[0][key])?),
            ("6 trials", number(&winners[1][key])?),
        ])
    };
    charts.push((
        "search-extension-quality",
        scaled_panel(
            "NDCG@10",
            "Restaurants · validation for each winner",
            true,
            5,
            &[
                Group {
                    title: "Selection: mean over three seeds",
                    bars: quality("ndcg")?,
                },
                Group {
                    title: "Deployment: seed 42",
                    bars: quality("first_ndcg")?,
                },
            ],
            1.,
        )?,
    ));
    Ok(charts)
}
