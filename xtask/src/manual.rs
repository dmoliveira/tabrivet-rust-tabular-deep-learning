//! Apply the playbook metadata to mdBook's generated pages without forking
//! its theme. Fail a local build on missing chapters, assets or fragments.
mod history;
mod inbox;
mod live;
mod navigation;
mod postings;
mod results;
mod search_index;

use anyhow::{Context, Result, ensure};
use std::{collections::BTreeMap, env, fmt::Write, fs, path::Path, process::Command};

const META: &str = include_str!("../../design/metadata.tsv");

fn guide_commands() -> impl Iterator<Item = &'static str> {
    include_str!("../../design/start.txt")
        .lines()
        .filter(|line| line.starts_with("cargo tabrivet "))
}

fn example_command(prefix: &str) -> Result<&'static str> {
    include_str!("../../design/start.txt")
        .lines()
        .find(|line| line.starts_with(prefix))
        .with_context(|| format!("missing guide example: {prefix}"))
}

// Keep the interactive example small. The CLI report also includes six
// confusion matrices, calibration bands, per-class scores and top-k hits.
fn weekday_queues(report: &serde_json::Value, dir: &Path) -> Result<()> {
    use serde_json::json;
    let groups = report["groups"].as_array().context("missing weekdays")?;
    let mut queues = BTreeMap::new();
    for (key, scores) in std::iter::once(("all", &report["overall"])).chain(
        groups
            .iter()
            .map(|g| (g["group"].as_str().unwrap_or_default(), &g["scores"])),
    ) {
        let r = &scores["review"];
        let mut budgets = Vec::new();
        for b in r["budgets"].as_array().context("missing budgets")? {
            budgets.push(json!({
                "percent": b["percent"], "reviewed": b["reviewed"], "expected": b["expected_positives"],
                "min": b["min_positives"], "max": b["max_positives"]
            }));
        }
        queues.insert(
            key,
            json!({"rows": r["rows"], "positives": r["positives"], "budgets": budgets}),
        );
    }
    ensure!(
        queues
            .keys()
            .copied()
            .eq(["all", "fri", "mon", "thu", "tue", "wed"])
            && queues["all"]["rows"] == 8238
            && queues["thu"]["budgets"][2]["expected"] == 144.5,
        "unexpected Bank validation queues"
    );
    let data = serde_json::to_string(&queues)? + "\n";
    fs::write(dir.join("group-queues.json"), &data)?;
    ensure!(
        data == fs::read_to_string("design/group-queues.json")?
            && fs::read(dir.join("weekdays/loss.svg"))? == fs::read("docs/assets/groups-bank.svg")?,
        "Bank weekday queues or chart differ from the guide output"
    );
    println!("Bank: checked all 18 review budgets and the weekday chart");
    Ok(())
}

/// Exercise the shared snippets as CLI arguments. Use the current checkout,
/// a single Cargo build and a fresh output directory, without a shell.
pub fn guide() -> Result<()> {
    let bin = super::build("tabrivet", false)?;
    let dir = super::output_dir("guide.")?;
    println!("Quickstart outputs: {}", dir.display());
    let mut steps = 0;
    let mut letters_baseline: Option<(f64, serde_json::Value)> = None;
    let mut review_model = None;
    let mut harbor_index = None;
    for line in guide_commands() {
        let mut args = line.split_ascii_whitespace().skip(2);
        let verb = args.next().context("missing quickstart subcommand")?;
        let mut cmd = Command::new(&bin);
        cmd.arg(verb);
        for arg in args {
            if let Some(path) = arg.strip_prefix("runs/") {
                cmd.arg(dir.join(path));
            } else {
                cmd.arg(arg);
            }
        }
        steps += 1;
        let out = cmd.output().with_context(|| line)?;
        ensure!(
            out.status.success(),
            "{line} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let report: serde_json::Value =
            serde_json::from_slice(&out.stdout).with_context(|| line)?;
        fs::write(dir.join(format!("{steps:02}-{verb}.json")), &out.stdout)?;
        match verb {
            "score-predictions" if line.contains("examples/stops/") => {
                let weighted = line.contains("--equal-groups stop");
                let expected = if weighted { 5. } else { (57.0_f64 / 9.).sqrt() };
                let actual = report["rmse"].as_f64().context("missing bus RMSE")?;
                ensure!(
                    report["rows"] == 9
                        && (!weighted
                            || (report["groups"] == 2 && report["group_column"] == "stop"))
                        && report["weight_sum"] == if weighted { 2. } else { 9. }
                        && (actual - expected).abs() < 1e-12,
                    "changed bus forecast or voting rule"
                );
            }
            "score-ranking" => {
                let points = report["at_k"].as_array().context("missing ranked scores")?;
                let together = line.contains("--score together");
                let expected: &[f64] = if together { &[1.] } else { &[1., 0.5, 0.7] };
                ensure!(
                    report["positive_rows"] == 2
                        && points
                            .iter()
                            .map(|s| s["map"].as_f64())
                            .eq(expected.iter().copied().map(Some))
                        && points.iter().all(|s| s["mrr"] == 1.)
                        && points.last().is_some_and(|s| s["k"] == 5 && s["hits"] == 2),
                    "changed bookmark positions"
                );
            }
            "text" if line.contains("text search ") => {
                let mut csv = csv::Reader::from_path(dir.join("harbor.csv"))?;
                let hits = csv
                    .deserialize::<(usize, usize, usize, f32)>()
                    .collect::<csv::Result<Vec<_>>>()?;
                ensure!(
                    report["catalog"]["rows"] == 6
                        && report["queries"]["rows"] == 3
                        && report["empty_lists"] == 1
                        && report["output_rows"] == 4
                        && hits
                            == [
                                (0, 1, 0, 1.3669164),
                                (0, 2, 1, 1.2648116),
                                (1, 1, 2, 1.1123567),
                                (1, 2, 4, 1.1123567)
                            ],
                    "changed harbor ranking, tie order or empty query"
                );
            }
            "text" if line.contains("runs/harbor.safetensors") => {
                let digest = report["content_sha256"]
                    .as_str()
                    .context("missing index ID")?;
                ensure!(
                    report["documents"] == 6
                        && report["terms"] == 16
                        && report["postings"] == 22
                        && report["text"] == "title"
                        && report["catalog"]["sha256"]
                            == crate::compare::digest(Path::new("examples/harbor/catalog.csv"))?
                        && report["artifact_bytes"]
                            == dir.join("harbor.safetensors").metadata()?.len(),
                    "unexpected saved harbor catalog"
                );
                if line.contains("text index ") {
                    harbor_index = Some(digest.to_owned());
                } else {
                    ensure!(
                        harbor_index.as_deref() == Some(digest),
                        "different harbor index"
                    );
                }
                if line.contains("--within ") {
                    let mut csv = csv::Reader::from_path(dir.join("available.csv"))?;
                    let hits = csv
                        .deserialize::<(usize, usize, usize, f32)>()
                        .collect::<csv::Result<Vec<_>>>()?;
                    ensure!(
                        report["within"]["rows"] == 3
                            && report["within"]["sha256"]
                                == crate::compare::digest(Path::new(
                                    "examples/harbor/available.csv"
                                ))?
                            && report["empty_lists"] == 1
                            && report["output_rows"] == 3
                            && hits.iter().map(|h| (h.0, h.1, h.2)).eq([
                                (0, 1, 1),
                                (0, 2, 3),
                                (1, 1, 4)
                            ])
                            && hits[0].3 == 1.2648116
                            && hits[2].3 == 1.1123567,
                        "changed filtered harbor ranking or original scores"
                    );
                } else if line.contains("text query ") {
                    ensure!(
                        report["empty_lists"] == 1
                            && fs::read(dir.join("reopened.csv"))?
                                == fs::read(dir.join("harbor.csv"))?,
                        "reopened result differs from one-shot search"
                    );
                }
            }
            "text" => {
                let digest = report["content_sha256"]
                    .as_str()
                    .context("missing text model ID")?;
                ensure!(
                    report["labels"] == serde_json::json!(["negative", "positive"]),
                    "changed review label order"
                );
                if line.contains("text train ") {
                    review_model = Some(digest.to_owned());
                } else {
                    ensure!(
                        review_model.as_deref() == Some(digest),
                        "different review model"
                    );
                }
                if line.contains("text inspect ") {
                    ensure!(
                        report["words"] == 84
                            && report["trigrams"] == 349
                            && report["terms"] == 433
                            && report["parameter_bytes"] == 3472
                            && report["artifact_bytes"] == 7792,
                        "changed review vocabulary or file size"
                    );
                }
                if line.contains("--group-by focus") {
                    let report = &report["scores"];
                    let overall = &report["overall"];
                    let groups = report["groups"]
                        .as_array()
                        .context("missing review groups")?;
                    ensure!(
                        groups.len() == 2
                            && groups[0]["group"] == "dish"
                            && groups[1]["group"] == "mixed"
                    );
                    let dish = &groups[0]["scores"];
                    let mixed = &groups[1]["scores"];
                    ensure!(
                        overall["rows"] == 6
                            && dish["rows"] == 4
                            && mixed["rows"] == 2
                            && dish["top_k_accuracy"][0]["hits"] == 4
                            && mixed["top_k_accuracy"][0]["hits"] == 1
                            && mixed["review"]["budgets"][0]["reviewed"] == 0
                            && mixed["review"]["budgets"][0]["precision"].is_null(),
                        "unexpected review group counts"
                    );
                    let chart = fs::read_to_string(dir.join("focus.svg"))?;
                    ensure!(
                        chart == fs::read_to_string("docs/assets/groups-focus.svg")?,
                        "the review group chart differs from the guide output"
                    );
                    for (key, value, expected) in [
                        ("dish", &dish["log_loss"], 0.03442),
                        ("mixed", &mixed["log_loss"], 0.60471),
                        ("All rows", &overall["log_loss"], 0.22452),
                        (
                            "One vote per group",
                            &report["mean_group_log_loss"],
                            0.31957,
                        ),
                    ] {
                        let loss = value.as_f64().context("missing group loss")?;
                        ensure!(
                            (loss - expected).abs() < 0.00005
                                && chart.contains(key)
                                && chart.contains(&format!("{loss:.5}")),
                            "unexpected loss or chart for {key}: {loss}"
                        );
                    }
                    println!(
                        "Reviews: checked grouped log loss, shortlist hits, empty queue and focus.svg"
                    );
                }
            }
            "audit-labels" => {
                let window = &report["validation"];
                ensure!(
                    report["input"]["rows"] == 6
                        && window["visible"]["positive_rate"] == 0.0
                        && window["excluded"]["positives"] == 1
                        && window["eventual"]["positive_rate"] == 0.5
                        && window["unobserved"] == 1,
                    "unexpected validation labels at day 20"
                );
            }
            "time-folds" => {
                let windows = report["windows"]
                    .as_array()
                    .context("missing clock preview")?;
                ensure!(
                    report["input"]["rows"] == 12669
                        && windows.len() == 5
                        && windows[0]
                            == serde_json::json!({
                                "train":0..6611, "selection":6616..7624, "test":7629..8637
                            })
                        && windows[4]["test"] == serde_json::json!(11661..12669),
                    "unexpected weekly forecast windows"
                );
                let unsafe_gap = Command::new(&bin)
                    .args(
                        line.replace("--gap 5", "--gap 4")
                            .split_ascii_whitespace()
                            .skip(2),
                    )
                    .output()?;
                ensure!(
                    !unsafe_gap.status.success()
                        && unsafe_gap.stdout.is_empty()
                        && String::from_utf8_lossy(&unsafe_gap.stderr).contains("increase the gap"),
                    "a four-row gap must reject late labels"
                );
                println!("Energy: five weekly windows and a ten-minute label leak checked");
            }
            "backtest" => {
                let path = dir.join("weeks/out-of-fold.csv");
                let mut csv = csv::Reader::from_path(&path)?;
                ensure!(
                    csv.headers()?
                        .iter()
                        .eq(["source_row", "fold", "prediction"])
                );
                let mut count = 0;
                for record in csv.deserialize::<(usize, usize, f64)>() {
                    let (row, fold, prediction) = record?;
                    ensure!(row == count + 7630 && fold == count / 1008 && prediction.is_finite());
                    count += 1;
                }
                ensure!(
                    count == 5040
                        && report["pooled"]["rows"] == count
                        && report["out_of_fold"]["sha256"] == crate::compare::digest(&path)?
                        && report["folds"][0]["best_epoch"] == 7
                        && report["folds"][4]["window"]["test"] == serde_json::json!(11661..12669),
                    "changed five-week forecast export"
                );
                for (summary, rmse) in [("pooled", 90.03), ("equal_fold", 89.60)] {
                    let score = &report[summary];
                    ensure!(
                        (score["rmse"].as_f64().context("missing RMSE")? - rmse).abs() < 0.005
                            && (score["mae"].as_f64().context("missing MAE")? - 48.58).abs()
                                < 0.005,
                        "changed {summary} example scores"
                    );
                }
                println!("Energy: verified 5,040 test predictions, pooled and weekly errors");
            }
            "score-folds" => {
                let saved: serde_json::Value =
                    serde_json::from_slice(&fs::read(dir.join("weeks/report.json"))?)?;
                ensure!(
                    report["input_sha256"] == saved["source"]["sha256"]
                        && report["scores_sha256"] == saved["out_of_fold"]["sha256"]
                        && report["target"] == "appliances_wh"
                        && report["folds"] == 5
                        && report["first_source_row"] == 7630
                        && report["last_source_row"] == 12669
                        && report["rows"] == 5040,
                    "wrong source or held-out forecasts"
                );
                for metric in ["rmse", "mae", "r2"] {
                    let expected = saved["pooled"][metric]
                        .as_f64()
                        .context("missing pooled score")?;
                    let actual = report[metric].as_f64().context("missing rescored metric")?;
                    ensure!(
                        (expected - actual).abs() < 1e-9,
                        "changed forecast {metric}"
                    );
                }
                println!("Energy: rescored rows 7,630–12,669 from the original training CSV");
            }
            "group-folds" => {
                ensure!(
                    report["input"]["rows"] == 5962
                        && report["input"]["groups"] == 17
                        && report["folds"][0] == serde_json::json!({"rows":1078,"groups":3})
                        && report["folds"].as_array().is_some_and(|f| f.len() == 5),
                    "unexpected phone fold preview"
                );
            }
            "check" if line.contains("examples/bells/") => {
                let weights = &report["row_weights"];
                ensure!(
                    weights["column"] == "share"
                        && weights["positive_rows"] == 2
                        && weights["zero_rows"] == 2
                        && weights["effective_rows"] == 1.6
                        && report["profile"]["target"]["mean"] == 6.0,
                    "unexpected bell weights or fitted mean"
                );
            }
            "check" if line.contains("--preview-query") => {
                let first = &report["preview"];
                ensure!(
                    report["ranking_pairs"]["queries"] == 72
                        && report["ranking_pairs"]["pairs_per_epoch"] == 1261
                        && first["group"] == "U1010"
                        && first["grades"] == serde_json::json!([2, 1, 1, 1, 0, 1, 1, 0])
                        && first["first_row"] == 70
                        && first["pairs"]
                            .as_array()
                            .is_some_and(|pairs| pairs.len() == 17)
                        && first["pairs"][0] == serde_json::json!([71, 74])
                        && first["input_differences"][0] == 0
                        && first["input_differences"][4] == 2,
                    "unexpected first RankNet update"
                );
                println!("Restaurants: checked pair counts and input differences for U1010");
            }
            "ensemble" if line.contains("runs/inbox/") => inbox::check(&report, &dir)?,
            "ensemble" if line.contains("diner-six") => {
                let members = report["member_sha256"]
                    .as_array()
                    .context("missing rankers")?;
                ensure!(members.len() == 3);
                if line.contains("--item") {
                    let mut csv = csv::Reader::from_path(dir.join("diner-six/top3.csv"))?;
                    let mut rows = csv.deserialize::<(String, usize, String, f64)>();
                    for (rank, venue) in ["135106", "135028", "135032"].into_iter().enumerate() {
                        let (id, position, item, _) = rows.next().context("short shortlist")??;
                        ensure!(id == "U1004" && position == rank + 1 && item == venue);
                    }
                    ensure!(
                        report["rows"] == 84 && rows.collect::<csv::Result<Vec<_>>>()?.len() == 81
                    );
                    println!("Restaurants: checked 84 recommendations and U1004’s tie");
                } else {
                    let scores = &report["metrics"];
                    let ndcg = scores["ndcg_at_10"].as_f64().context("missing NDCG")?;
                    ensure!(
                        scores["rows"] == 238
                            && scores["groups"] == 28
                            && scores["skipped_zero_gain"] == 5
                            && scores["at_k"][3]["k"] == 10
                            && (ndcg - 0.868701).abs() < 0.0000005,
                        "unexpected combined ranking"
                    );
                }
            }
            "tune" if line.contains("--extend-from") => {
                let previous: serde_json::Value =
                    serde_json::from_slice(&fs::read(dir.join("diner-stages/report.json"))?)?;
                let old = previous["leaderboard"]
                    .as_array()
                    .context("missing old trials")?;
                let trials = report["leaderboard"]
                    .as_array()
                    .context("missing new trials")?;
                ensure!(
                    report["sampling"]["numbers"] == serde_json::json!([1, 3, 4, 6, 8, 10])
                        && trials
                            .iter()
                            .map(|t| t["number"].as_u64())
                            .eq([10, 6, 8, 3, 4, 1].map(Some))
                        && report["selected_model"] == trials[0]["runs"][0]["model"]
                        && trials[0]["runs"][0]["seed"] == 42,
                    "unexpected six-trial search"
                );
                for trial in trials {
                    let prior = old.iter().find(|t| t["number"] == trial["number"]);
                    let runs = trial["runs"].as_array().context("missing runs")?;
                    ensure!(runs.len() == 3);
                    for (i, fit) in runs.iter().enumerate() {
                        let model = Path::new(fit["model"].as_str().context("missing model")?);
                        ensure!(model.starts_with(dir.join("diner-six")) && model.is_file());
                        if let Some(t) = prior {
                            let source = &t["runs"][i];
                            ensure!(
                                fit["recovery"] == "reused"
                                    && fit["elapsed_seconds"] == source["elapsed_seconds"]
                                    && fit["metrics"] == source["metrics"]
                                    && fs::read(model)?
                                        == fs::read(
                                            source["model"]
                                                .as_str()
                                                .context("missing source model")?
                                        )?,
                                "original fit changed during import"
                            );
                        } else {
                            ensure!(fit.get("recovery").is_none());
                        }
                    }
                }
                println!(
                    "Restaurants: extended four trials to six, checked twelve copies and six new fits"
                );
            }
            "tune" if line.contains("diner-stages") && line.contains("--max-fits") => {
                let root = dir.join("diner-stages");
                ensure!(
                    report
                        == serde_json::json!({"status":"paused","fits":12,"completed_fits":6,
                        "next_trial":6,"next_seed":42})
                        && !root.join("selected.yaml").exists()
                        && !root.join("report.json").exists(),
                    "a partial search must pause before trial six without a winner"
                );
            }
            "tune" if line.contains("diner-stages") && line.contains("--resume") => {
                let trials = report["leaderboard"].as_array().context("missing trials")?;
                ensure!(
                    trials
                        .iter()
                        .map(|t| t["number"].as_u64())
                        .eq([6, 8, 3, 1].map(Some))
                        && report["selected_model"] == trials[0]["runs"][0]["model"],
                    "changed result after search recovery"
                );
                for trial in trials {
                    let reused = matches!(trial["number"].as_u64(), Some(1 | 3));
                    let runs = trial["runs"].as_array().context("missing seeds")?;
                    ensure!(
                        runs.iter()
                            .map(|r| r["seed"].as_u64())
                            .eq([42, 7, 123].map(Some))
                            && runs.iter().all(|r| if reused {
                                r["recovery"] == "reused"
                            } else {
                                r.get("recovery").is_none()
                            })
                    );
                }
                println!("Restaurants: verified six earlier fits and six new ones");
            }
            "tune" if line.contains("restaurants/search.yaml") => {
                let trials = report["trials"].as_array().context("missing plan")?;
                ensure!(
                    report["total_trials"] == 12
                        && report["fits"] == 12
                        && report["sample"] == serde_json::json!({"trials":4,"seed":2026})
                        && report["seeds"] == serde_json::json!([42, 7, 123])
                        && trials
                            .iter()
                            .map(|t| t["number"].as_u64())
                            .eq([1, 3, 6, 8].map(Some)),
                    "unexpected restaurant search budget"
                );
                println!("Restaurants: checked four sampled settings and twelve planned fits");
            }
            "tune" if line.contains("restaurants/stopping.yaml") => {
                let trials = report["leaderboard"].as_array().context("missing trials")?;
                ensure!(
                    trials.len() == 2
                        && trials[0]["training"].get("min_delta").is_none()
                        && trials[1]["training"]["min_delta"] == 0.01,
                    "unexpected restaurant stopping rules"
                );
                for (trial, last) in trials.iter().zip([(11, 16, 0.882126), (1, 6, 0.857346)]) {
                    let runs = trial["runs"].as_array().context("missing seed results")?;
                    ensure!(runs.len() == 3);
                    let expected = [(1, 6, 0.855710), (2, 7, 0.859565), last];
                    for ((run, seed), (best, total, ndcg)) in
                        runs.iter().zip([42, 7, 123]).zip(expected)
                    {
                        let score = run["metrics"]["ndcg_at_10"]
                            .as_f64()
                            .context("missing NDCG")?;
                        ensure!(
                            run["seed"] == seed
                                && run["best_epoch"] == best
                                && run["completed_epochs"] == total
                                && (score - ndcg).abs() < 0.0000005,
                            "unexpected stopping decision or NDCG for seed {seed}"
                        );
                    }
                }
                println!(
                    "Restaurants: checked selected and completed epochs and NDCG for six fits"
                );
            }
            "preview-stopping" => {
                let history = Path::new("examples/restaurants/seed-123/metrics.jsonl");
                let rows = report["previews"].as_array().context("missing previews")?;
                ensure!(
                    rows.len() == 4
                        && report["log_sha256"] == crate::compare::digest(history)?
                        && report["seed"] == 123
                        && report["recorded_epochs"] == 16
                        && report["epoch_limit"] == 25,
                    "unexpected replay source or grid"
                );
                let grid: serde_json::Value =
                    serde_json::from_slice(&fs::read(dir.join("diner-stopping/report.json"))?)?;
                for (i, margin) in [0., 0.01].into_iter().enumerate() {
                    let fit = &grid["leaderboard"][i]["runs"][2];
                    let row = &rows[2 * i];
                    // The bundled log and a fresh fit can use different
                    // platforms' log2 implementations for NDCG discounts.
                    let near = |a: &serde_json::Value, b: &serde_json::Value| {
                        a.as_f64()
                            .zip(b.as_f64())
                            .is_some_and(|(a, b)| (a - b).abs() < 1e-12)
                    };
                    ensure!(
                        row["min_delta"] == margin
                            && row["patience"] == 5
                            && row["status"] == "decided"
                            && row["early_stopped"] == true
                            && row["best_epoch"] == fit["best_epoch"]
                            && row["completed_epochs"] == fit["completed_epochs"]
                            && near(&row["metrics"]["ndcg_at_10"], &fit["metrics"]["ndcg_at_10"])
                            && near(&row["best_score"], &fit["score"]),
                        "preview differs from restaurant fit at margin {margin}"
                    );
                    ensure!(
                        rows[2 * i + 1]
                            == serde_json::json!({
                                "min_delta":margin, "patience":0, "status":"insufficient_history",
                                "required_epoch":17
                            }),
                        "incorrect short-history result"
                    );
                }
                println!("Restaurants: matched two preview decisions and two missing epochs");
            }
            "check" => ensure!(
                report["inputs"]["train"]["rows"] == 90
                    && report["inputs"]["validation"]["rows"] == 30,
                "unexpected Iris split"
            ),
            "describe" if line.contains("--category-shift") => {
                let months = report["categorical"]
                    .as_array()
                    .and_then(|cols| cols.iter().find(|c| c["name"] == "mnth"))
                    .context("missing month distribution")?;
                ensure!(
                    report["train"]["rows"] == 547
                        && report["comparison"]["rows"] == 92
                        && months["comparison_unseen"] == 0
                        && months["shift"]["total_variation"].as_f64() == Some(455. / 547.),
                    "unexpected Bike Sharing split or month shift"
                );
                ensure!(
                    fs::read(dir.join("calendar.svg"))?
                        == fs::read("docs/assets/bikes-category-shift.svg")?,
                    "the published category chart differs from the guide output"
                );
                println!("Bike Sharing: verified the category chart and 83.18% month shift");
            }
            "describe" => {
                ensure!(
                    report["train"]["rows"] == 280
                        && report["comparison"]["rows"] == 58
                        && report["numeric"].as_array().is_some_and(|cols| cols
                            .iter()
                            .any(|c| c["name"] == "year" && c["above_train_max"] == 58)),
                    "unexpected Auto MPG split or year range"
                );
                ensure!(
                    fs::read(dir.join("cars.svg"))?
                        == fs::read("docs/assets/mpg-correlations.svg")?,
                    "the published Auto MPG heatmap differs from the guide output"
                );
                let mut pairs = String::new();
                for p in report["correlations"].as_array().context("missing pairs")? {
                    writeln!(
                        pairs,
                        "{},{},{:+.2},{}",
                        p["left"].as_str().context("missing horizontal axis")?,
                        p["right"].as_str().context("missing vertical axis")?,
                        p["pearson"].as_f64().context("missing correlation")?,
                        p["pairs"]
                    )?;
                }
                ensure!(
                    fs::read_to_string("design/mpg-pairs.csv")? == pairs,
                    "stale Auto MPG scatter labels"
                );
                println!("Auto MPG: verified the training heatmap and all 58 later model years");
            }
            "importance" => {
                let groups = report["groups"]
                    .as_array()
                    .context("missing shuffle groups")?;
                ensure!(
                    report["rows_seen"] == 58
                        && report["baseline"]["rows"] == 58
                        && report["repeats"] == 10
                        && report["seed"] == 42
                        && groups.len() == 3,
                    "unexpected Auto MPG validation sample or settings"
                );
                for (group, (names, expected)) in groups.iter().zip([
                    ("weight,horsepower", 5.30),
                    ("weight", 3.22),
                    ("horsepower", 1.40),
                ]) {
                    let observed = group["loss_increase"]
                        .as_f64()
                        .context("missing RMSE increase")?;
                    ensure!(
                        group["features"]
                            == serde_json::json!(names.split(',').collect::<Vec<_>>())
                            && group["per_shuffle"]
                                .as_array()
                                .is_some_and(|v| v.len() == 10)
                            && (observed - expected).abs() < 0.005,
                        "unexpected effect for {names}: {observed}"
                    );
                }
                println!(
                    "Auto MPG: verified the marginal and joint effects of weight and horsepower"
                );
            }
            "train" if line.contains("examples/bells/skip.yaml") => ensure!(
                report["rows_this_invocation"] == 4
                    && report["skipped_zero_batches"] == 1
                    && report["updates"] == 1
                    && report["completed_epochs"] == 1,
                "expected one skipped batch and one bell update"
            ),
            "train" if line.contains("examples/bells/") => {
                let rmse = report["last"]["rmse"]
                    .as_f64()
                    .context("missing bell RMSE")?;
                let expected = if line.contains("weighted.yaml") {
                    3.61
                } else {
                    3.0
                };
                ensure!(
                    report["updates"] == 120
                        && report["best"]["epoch"] == 1
                        && (rmse - expected).abs() < 0.005,
                    "unexpected bell result: {rmse}"
                );
                println!("Bell: validation RMSE ↓ at update 120 = {rmse:.3} s");
            }
            "train" if line.contains("--max-steps") => ensure!(
                report["status"] == "paused"
                    && report["updates"] == 7
                    && report["rows_in_epoch"] == 16,
                "unexpected pause position"
            ),
            "predict" if line.contains("runs/petals/") => ensure!(
                report["shared_members"] == 3
                    && report["rows"] == 30
                    && if line.contains("--member 0") {
                        report["member"] == 0
                    } else {
                        report.get("member").is_none()
                    },
                "unexpected shared Iris export"
            ),
            "evaluate" if line.contains("runs/petals/") => {
                let overall = &report["overall"];
                let groups = report["groups"]
                    .as_array()
                    .context("missing petal widths")?;
                let missed: Vec<_> = groups
                    .iter()
                    .filter(|g| g["scores"]["accuracy"] != 1.)
                    .map(|g| (g["group"].as_str(), g["scores"]["rows"].as_u64()))
                    .collect();
                ensure!(
                    overall["rows"] == 30
                        && overall["top_k_accuracy"][0]["hits"] == 28
                        && overall["top_k_accuracy"][1]["hits"] == 30
                        && groups.len() == 12
                        && missed == [(Some("1.5"), Some(3)), (Some("1.6"), Some(1))]
                        && fs::read(dir.join("petals/widths.svg"))?
                            == fs::read("docs/assets/groups-petals.svg")?,
                    "shared Iris report or chart differs from the guide"
                );
                println!("Petals: checked 12 petal widths, both mistakes and the grouped chart");
            }
            "train" if line.contains("examples/letters/") => ensure!(
                report["inputs"]["train"]["rows"] == 12_136
                    && report["best"]["metrics"]["rows"] == 1_891
                    && report["best_model"].is_string(),
                "expected a model selected on the Letters validation split"
            ),
            "temperature" => {
                let fit = &report["fit"];
                let t = report["temperature"]["parameters"]["temperature"]
                    .as_f64()
                    .context("missing temperature")?;
                let before = fit["log_loss_before"]
                    .as_f64()
                    .context("missing baseline loss")?;
                let after = fit["log_loss_after"]
                    .as_f64()
                    .context("missing adjusted loss")?;
                ensure!(
                    fit["rows"] == 2_963
                        && (0.25..=4.).contains(&t)
                        && (0.0..=before).contains(&after),
                    "invalid Letters calibration"
                );
                println!("Letters: T = {t:.4} · calibration log loss ↓ {before:.5} → {after:.5}");
            }
            "evaluate" if line.contains("examples/letters/") => {
                let scaled = line.contains("--temperature");
                let file = if scaled { "after.svg" } else { "before.svg" };
                let svg = fs::read_to_string(dir.join("probabilities").join(file))?;
                let bands = report["confidence_bins"]
                    .as_array()
                    .context("missing confidence bands")?;
                let ece = report["expected_calibration_error"]
                    .as_f64()
                    .context("missing calibration error")?;
                ensure!(
                    !bands.is_empty()
                        && svg.matches("<title>Band ").count() == bands.len()
                        && svg.contains(&format!(
                            "3010 rows. Expected calibration error {:.3} percentage points",
                            ece * 100.
                        )),
                    "{file} disagrees with the detailed evaluation"
                );
                let loss = report["log_loss"]
                    .as_f64()
                    .context("missing test log loss")?;
                ensure!(
                    report["rows"] == 3_010
                        && loss >= 0.
                        && report["top_k_accuracy"][25]["hits"] == 3_010
                        && report["confusion_matrix"].is_array(),
                    "expected a detailed report on all 3,010 test letters"
                );
                if scaled {
                    let (original_loss, before) = letters_baseline
                        .take()
                        .context("missing original evaluation")?;
                    for field in ["accuracy", "top_k_accuracy", "confusion_matrix"] {
                        ensure!(
                            before[field] == report[field],
                            "{field} changed after scaling"
                        );
                    }
                    println!(
                        "Letters: test log loss ↓ {original_loss:.5} → {loss:.5} · same top-k hits · verified before.svg and after.svg"
                    );
                } else {
                    letters_baseline = Some((loss, report));
                }
            }
            "resume" => ensure!(
                report["updates"].as_u64().is_some_and(|n| n > 7)
                    && report["best_model"].is_string(),
                "missing resumed model"
            ),
            "evaluate" if line.contains("--group-by day_of_week") => weekday_queues(&report, &dir)?,
            "evaluate" if line.contains("--detailed") => {
                ensure!(
                    report["top_k_accuracy"][1]["k"] == 2,
                    "missing top-2 report"
                );
                println!(
                    "Iris: {} of 30 answers in the first two guesses",
                    report["top_k_accuracy"][1]["hits"]
                );
            }
            "evaluate" if line.contains("--calibration") => {
                ensure!(
                    report["rows"] == 664 && report["target_coverage"] == 0.9,
                    "unexpected coverage report"
                );
                println!(
                    "Abalone: {} of 664 values inside the intervals",
                    report["covered"]
                );
            }
            _ => {}
        }
    }
    ensure!(
        letters_baseline.is_none(),
        "missing adjusted Letters evaluation"
    );
    let mut paired = csv::Reader::from_path(dir.join("soup-vectors.csv"))?;
    ensure!(
        paired.headers()?.iter().eq([
            "prediction",
            "p_negative",
            "p_positive",
            "embedding_0",
            "embedding_1",
        ]),
        "wrong paired review columns"
    );
    let mut paired = paired.records();
    for (file, rows, columns) in [
        ("flowers/predictions.csv", 30, 4),
        ("flowers/top2.csv", 30, 4),
        ("petals/mean.csv", 30, 4),
        ("petals/first.csv", 30, 4),
        ("books/books.csv", 6, 4),
        ("books/vectors.csv", 9, 16),
        ("rings/regions.csv", 664, 3),
        ("soup.csv", 6, 3),
        ("bells-plain/seconds.csv", 2, 1),
        ("bells-weighted/seconds.csv", 2, 1),
    ] {
        let mut csv = csv::Reader::from_path(dir.join(file))?;
        ensure!(
            csv.headers()?.len() == columns,
            "wrong column count in {file}"
        );
        if file == "soup.csv" {
            ensure!(
                csv.headers()?
                    .iter()
                    .eq(["prediction", "p_negative", "p_positive"]),
                "wrong review columns"
            );
        }
        let count = csv.records().try_fold(0, |n, record| -> Result<_> {
            let row = record?;
            if file.starts_with("bells-") {
                let expected = if file.starts_with("bells-plain") {
                    6.
                } else {
                    8.
                };
                ensure!(
                    (row[0].parse::<f64>()? - expected).abs() < 0.01,
                    "unexpected duration in {file}"
                );
            }
            if file == "soup.csv" {
                let both = paired.next().context("missing review vector")??;
                let p = row[2].parse::<f64>()?;
                let log_odds = both[4].parse::<f64>()? - both[3].parse::<f64>()?;
                ensure!(
                    both.iter().take(3).eq(row.iter())
                        && (1. / (1. + (-log_odds).exp()) - p).abs() < 1e-6
                        && (n >= 2 || (p - [0.9401, 0.0314][n]).abs() < 0.00005),
                    "changed soup prediction or logits"
                );
            }
            Ok(n + 1)
        })?;
        ensure!(count == rows, "wrong row count in {file}");
        println!("{file}: {rows} rows × {columns} columns");
    }
    ensure!(paired.next().is_none(), "extra review vector");
    super::run(
        Command::new(super::artifact("shared", &["--no-default-features"])?)
            .arg(dir.join("petals")),
    )?;
    inbox::example(&dir)?;
    history::example(&dir)?;
    super::run(&mut Command::new(super::artifact(
        "sparse_reports",
        &["--no-default-features"],
    )?))?;
    live::example(&dir)?;
    postings::example(&dir)?;
    // Exercise the borrowed SDK result against the same file and expected
    // identity as the CSV example. Only the formatting rounds the outputs.
    let replay = Command::new(super::artifact("load_text", &["--no-default-features"])?)
        .arg(dir.join("soup.safetensors"))
        .arg("--expected")
        .arg(review_model.context("missing review model")?)
        .args(["Delightful soup", "Disappointing soup", "Delightful soup"])
        .output()?;
    ensure!(
        replay.status.success(),
        "{}",
        String::from_utf8_lossy(&replay.stderr)
    );
    let display = std::str::from_utf8(&replay.stdout)?;
    ensure!(
        display
            .lines()
            .filter_map(|line| line.strip_prefix("  positive: "))
            .eq(["94.01%", "3.14%", "94.01%"]),
        "unexpected session predictions: {display}"
    );
    let served = Command::new(super::artifact(
        "ensemble_session",
        &["--no-default-features"],
    )?)
    .arg(dir.join("diner-six/trial-010"))
    .output()?;
    ensure!(
        served.status.success() && served.stdout == fs::read(dir.join("diner-six/top3.csv"))?,
        "session recommendations differ from the CLI: {}",
        String::from_utf8_lossy(&served.stderr)
    );
    println!(
        "Checked {steps} quickstart commands, three messages and 28 diner lists through Rust sessions."
    );
    Ok(())
}

fn replace(html: &mut String, prefix: &str, replacement: &str) -> Result<()> {
    let mut matches = html.match_indices(prefix);
    let (start, _) = matches
        .next()
        .with_context(|| format!("missing {prefix}"))?;
    ensure!(matches.next().is_none(), "duplicate {prefix}");
    let end = html[start..].find('\n').context("unterminated tag")?;
    html.replace_range(start..start + end, replacement);
    Ok(())
}

fn head(title: &str, description: &str, base: &str, url: &str, translated: bool) -> Result<String> {
    let mut tags = format!(
        r#"<title>{title}</title>
<meta property="og:type" content="website">
<meta property="og:site_name" content="TabRivet">
<meta property="og:title" content="{title}">
<meta property="og:description" content="{description}">"#
    );
    if !base.is_empty() {
        write!(
            tags,
            r#"
<link rel="canonical" href="{url}">
<meta property="og:url" content="{url}">
<meta property="og:image" content="{base}/assets/tabrivet.webp">
<meta name="twitter:card" content="summary_large_image">"#
        )?;
        if translated {
            for page in META.lines().map(|line| line.split('\t').next().unwrap()) {
                let lang = match page.strip_prefix("start-") {
                    Some(lang) => lang,
                    None if page == "quickstart" => "en",
                    _ => continue,
                };
                write!(
                    tags,
                    "\n<link rel=\"alternate\" hreflang=\"{lang}\" href=\"{base}/{page}.html\">"
                )?;
            }
        }
    }
    Ok(tags)
}

fn validate(pages: &BTreeMap<String, String>) -> Result<()> {
    let mut links = 0;
    for (name, html) in pages {
        for marker in [" href=\"", " src=\""] {
            for tag in html.split(marker).skip(1) {
                let reference = tag.split_once('"').context("unclosed link")?.0;
                if reference.starts_with("https:")
                    || reference.starts_with("http:")
                    || reference.starts_with("mailto:")
                    || reference.starts_with("data:")
                {
                    continue;
                }
                let (target, fragment) = reference.split_once('#').unwrap_or((reference, ""));
                // The standalone charts live below the book root. Resolve their
                // links as URLs so fragment keys use '/' even on Windows.
                let mut parts: Vec<_> = name.split('/').collect();
                if !target.is_empty() {
                    parts.pop();
                    for part in target.split('/') {
                        match part {
                            ".." => {
                                ensure!(parts.pop().is_some(), "link outside book: {reference}")
                            }
                            "." | "" => (),
                            _ => parts.push(part),
                        }
                    }
                    if target.ends_with('/') {
                        parts.push("index.html");
                    }
                }
                let path = parts.join("/");
                ensure!(
                    Path::new("book").join(&path).is_file(),
                    "broken link in {name}: {reference}"
                );
                if !fragment.is_empty() {
                    ensure!(
                        pages
                            .get(&path)
                            .is_some_and(|page| page.contains(&format!(" id=\"{fragment}\""))),
                        "missing fragment in {name}: {reference}"
                    );
                }
                links += 1;
            }
        }
    }
    println!(
        "Checked {} pages and {links} local links and assets.",
        pages.len()
    );
    Ok(())
}

/// Check what an anonymous reader can fetch. The content hash in the URL
/// bypasses an older cached deployment and makes reruns cacheable.
fn published(base: &str, pages: &BTreeMap<String, String>) -> Result<()> {
    use std::{io::Read, sync::Mutex, thread, time::Duration};
    let agent = ureq::Agent::config_builder()
        .https_only(true)
        .timeout_connect(Some(Duration::from_secs(10)))
        .timeout_global(Some(Duration::from_secs(25)))
        .build()
        .new_agent();
    // The search index is much larger than the other manual assets. Keep
    // their existing timeout while allowing a slow connection to fetch it.
    let search_agent = ureq::Agent::config_builder()
        .https_only(true)
        .timeout_connect(Some(Duration::from_secs(10)))
        .timeout_global(Some(Duration::from_secs(120)))
        .build()
        .new_agent();
    let verify = |path: &str, bytes: &[u8]| -> Result<()> {
        let hash = super::install::sha256(bytes)?;
        let url = format!("{base}/{path}?v={}", &hash[..12]);
        let mut result = Vec::new();
        let selected = if path.starts_with("searchindex-") {
            &search_agent
        } else {
            &agent
        };
        let fetch = || {
            selected
                .get(&url)
                .header("Accept-Encoding", "identity")
                .call()
        };
        // A single transient Pages gateway failure would otherwise restart
        // hundreds of requests. Retry only this GET, with the same hash.
        let response = match fetch() {
            Err(ureq::Error::StatusCode(502..=504)) => {
                std::thread::sleep(Duration::from_secs(1));
                fetch()
            }
            other => other,
        };
        response
            .with_context(|| format!("fetching {url}"))?
            .into_body()
            .into_reader()
            .take(bytes.len() as u64 + 1)
            .read_to_end(&mut result)?;
        ensure!(result == bytes, "published content differs: {url}");
        Ok(())
    };
    let mut paths: Vec<_> = pages.keys().cloned().collect();
    for folder in ["design", "assets", "benchmarks"] {
        for entry in fs::read_dir(Path::new("book").join(folder))? {
            let entry = entry?;
            if entry.file_type()?.is_file() {
                let name = entry.file_name();
                let path = format!("{folder}/{}", name.to_string_lossy());
                if !pages.contains_key(&path) {
                    paths.push(path);
                }
            }
        }
    }
    paths.extend(["sitemap.xml".into(), navigation::SCRIPT.into()]);
    paths.extend(search_index::published_assets(Path::new("book"))?);
    let checked = paths.len();
    // Share the HTTPS pool, keeping at most six responses in flight. Read
    // each asset only when needed and stop assigning work on the first error.
    let pending = Mutex::new(paths.iter());
    let worker = || -> Result<()> {
        while let Some(name) = {
            let mut queue = pending.lock().unwrap();
            queue.next()
        } {
            let result = if let Some(html) = pages.get(name) {
                let path = match name.as_str() {
                    "index.html" => "",
                    "benchmarks/index.html" => "benchmarks/",
                    _ => name,
                };
                verify(path, html.as_bytes())
            } else {
                fs::read(Path::new("book").join(name))
                    .with_context(|| format!("reading {name}"))
                    .and_then(|bytes| verify(name, &bytes))
            };
            if result.is_err() {
                *pending.lock().unwrap() = [].iter();
                return result;
            }
        }
        Ok(())
    };
    thread::scope(|scope| {
        let jobs: Vec<_> = (0..6).map(|_| scope.spawn(worker)).collect();
        jobs.into_iter().try_for_each(|job| job.join().unwrap())
    })?;
    println!("Matched {checked} published files at {base}/");
    Ok(())
}

pub fn build(verify_published: bool) -> Result<()> {
    let base = env::var("PAGES_BASE_URL").unwrap_or_else(|_| {
        if verify_published {
            "https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning".into()
        } else {
            String::new()
        }
    });
    let base = base.trim_end_matches('/');
    ensure!(
        !verify_published || !base.is_empty(),
        "missing published Pages URL"
    );
    ensure!(
        base.is_empty()
            || (base.starts_with("https://")
                && base.len() > 8
                && base
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"./:_-".contains(&b))),
        "expected an HTTPS Pages URL"
    );
    super::run(Command::new(super::install::mdbook()?).arg("build"))?;
    navigation::prepare(Path::new("book"))?;
    let search = search_index::prepare(Path::new("book"))?;
    fs::copy("theme/favicon.svg", "book/assets/mark.svg")?;
    results::publish(Path::new("book/benchmarks"))?;
    let mut sitemap = String::from(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<urlset xmlns=\"http://www.sitemaps.org/schemas/sitemap/0.9\">\n",
    );
    let mut pages = BTreeMap::new();
    for line in META.lines() {
        let parts = line.split('\t').collect::<Vec<_>>();
        let [slug, title, summary] = parts[..] else {
            anyhow::bail!("bad metadata: {line}")
        };
        ensure!(
            !title.is_empty()
                && !summary.is_empty()
                && !line.contains(['<', '>', '&', '"'])
                && slug.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-'),
            "invalid metadata: {line}"
        );
        let name = format!("{slug}.html");
        let path = Path::new("book").join(&name);
        let mut html = fs::read_to_string(&path).with_context(|| name.clone())?;
        navigation::update(&mut html).with_context(|| name.clone())?;
        if let Some(search) = &search {
            search.update(&mut html).with_context(|| name.clone())?;
        }
        let url = format!("{base}/{}", if slug == "index" { "" } else { &name });
        let lang = slug.strip_prefix("start-");
        let tags = head(
            title,
            summary,
            base,
            &url,
            lang.is_some() || slug == "quickstart",
        )?;
        replace(&mut html, "<title>", &tags)?;
        replace(
            &mut html,
            "<meta name=\"description\"",
            &format!("<meta name=\"description\" content=\"{summary}\">"),
        )?;
        if lang.is_some() || matches!(slug, "quickstart" | "retail") {
            ensure!(
                html.contains(history::command()?),
                "{name}: missing ordered history example"
            );
        }
        if matches!(slug, "quickstart" | "time-folds") {
            ensure!(
                html.contains(example_command("cargo tabrivet time-folds ")?)
                    && html.contains(example_command("cargo tabrivet backtest ")?)
                    && html.contains(example_command("cargo tabrivet score-folds ")?)
                    && html.contains(example_command("cargo tabrivet audit-labels ")?),
                "{name}: missing forecast or label audit example"
            );
        }
        if slug == "purchase-csv" {
            ensure!(
                html.contains(history::ticket_command()?),
                "{name}: missing ticket example"
            );
        }
        if lang.is_some() || matches!(slug, "quickstart" | "sparse-reports") {
            ensure!(
                html.contains(example_command(
                    "cargo run --quiet --locked --no-default-features --example sparse_reports"
                )?),
                "{name}: missing sparse report example"
            );
        }
        if lang.is_some() || matches!(slug, "quickstart" | "live-profiles") {
            ensure!(
                html.contains(live::command()?),
                "{name}: missing live shopper example"
            );
        }
        if slug == "live-profiles" {
            ensure!(
                html.contains(live::positive_command()?),
                "{name}: missing positive-only example"
            );
        }
        if lang.is_some() || matches!(slug, "quickstart" | "inverted-cosine") {
            ensure!(
                html.contains(postings::command()?),
                "{name}: missing posting list example"
            );
        }
        if slug == "inverted-cosine" {
            ensure!(
                html.contains(live::tiled_command()?),
                "{name}: missing tiled search example"
            );
        }
        if let Some(code) = lang {
            // Check the rendered snippets, so a missing or misplaced mdBook
            // include cannot silently remove a step in just one language.
            let mut remaining = html.as_str();
            for line in guide_commands() {
                (_, remaining) = remaining
                    .split_once(line)
                    .with_context(|| format!("{name}: missing or out-of-order command: {line}"))?;
            }
            html = html
                .replacen("<html lang=\"en\"", &format!("<html lang=\"{code}\""), 1)
                .replace(
                    "<nav id=\"mdbook-sidebar\"",
                    "<nav lang=\"en\" id=\"mdbook-sidebar\"",
                );
            if code == "ar" {
                html = html.replace("<main>", "<main dir=\"rtl\">");
            }
        }
        let menu = "<div class=\"right-buttons\">";
        ensure!(html.contains(menu), "missing language menu in {name}");
        html = html.replace(
            menu,
            &format!(
                "{menu}\n<a class=\"tr-lang\" href=\"languages.html\" lang=\"en\">Languages</a>"
            ),
        );
        fs::write(path, &html)?;
        ensure!(
            pages.insert(name, html).is_none(),
            "duplicate metadata for {slug}"
        );
        writeln!(sitemap, "  <url><loc>{url}</loc></url>")?;
    }
    for entry in fs::read_dir("book")? {
        let name = entry?.file_name();
        let name = name.to_string_lossy();
        if name.ends_with(".html")
            && !matches!(name.as_ref(), "404.html" | "print.html" | "toc.html")
        {
            ensure!(
                pages.contains_key(name.as_ref()),
                "missing metadata for {name}"
            );
        }
    }
    let charts = "benchmarks/index.html";
    pages.insert(
        charts.into(),
        fs::read_to_string(Path::new("book").join(charts))?,
    );
    writeln!(sitemap, "  <url><loc>{base}/benchmarks/</loc></url>")?;
    let error = Path::new("book/404.html");
    let mut html = fs::read_to_string(error)?.replace(
        "</title>",
        "</title>\n<meta name=\"robots\" content=\"noindex\">",
    );
    navigation::update(&mut html)?;
    if let Some(search) = &search {
        search.update(&mut html)?;
    }
    fs::write(error, html)?;
    let print = Path::new("book/print.html");
    let mut html = fs::read_to_string(print)?;
    navigation::update(&mut html)?;
    if let Some(search) = &search {
        search.update(&mut html)?;
    }
    fs::write(print, html)?;
    if !base.is_empty() {
        sitemap.push_str("</urlset>\n");
        fs::write("book/sitemap.xml", sitemap)?;
    }
    validate(&pages)?;
    if verify_published {
        published(base, &pages)?;
    }
    Ok(())
}
