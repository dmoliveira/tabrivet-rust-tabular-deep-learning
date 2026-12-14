//! Microsoft Web: one hidden area per query. Check the same visitor sets,
//! outputs and model before showing quality, speed or memory side by side.
use super::{Group, Shortlist, check_peak, labeled_panel, panel, scaled_panel, verify_trials};
use crate::compare::report::median;
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{collections::BTreeSet, fs, path::Path};

const AREAS: usize = 294;
const METHODS: [(&str, &str); 6] = [
    ("popularity", "Popularity"),
    ("text", "Text"),
    ("cosine", "Co-visits"),
    ("confidence", "Confidence"),
    ("hybrid", "Hybrid"),
    ("ranknet", "RankNet"),
];
const SLOTS: [u64; 4] = [1, 3, 5, 10];

fn number(v: &Value) -> Result<f64> {
    v.as_f64().context("missing Microsoft Web measurement")
}

fn selection(data: &Value) -> Result<Vec<Group>> {
    let search = &data["validation_search"]["result"];
    check_peak(search)?;
    ensure!(
        search["metric"] == "1 - ndcg_at_10",
        "wrong selection metric"
    );
    for split in ["train", "validation"] {
        for key in ["rows", "groups", "sha256"] {
            ensure!(
                search["inputs"][split][key] == data[split][key],
                "changed {split} input"
            );
        }
    }
    verify_trials(
        search,
        [
            json!([]),
            json!(["text"]),
            json!([
                "log_lift",
                "log_shared",
                "max_confidence",
                "mean_confidence"
            ]),
            json!([
                "cosine",
                "log_lift",
                "log_shared",
                "max_confidence",
                "mean_confidence"
            ]),
        ],
    )?;
    let board = search["leaderboard"].as_array().context("feature sets")?;
    let selected = &board[0]["runs"][0];
    let valid = &data["validation"]["methods"]["ranknet"]["ranking"];
    ensure!(
        selected["content_sha256"] == data["content_sha256"]
            && data["content_sha256"]
                == "ce5b613d0da3838e590b867778cc81aed7db946c8bb78d9e3636dbe89143dcc3"
            && board[0]["model"] == json!({"width":16,"blocks":1})
            && board[0]["training"]["threads"] == 1
            && (1. - number(&selected["score"])? - number(&valid["ndcg_at_10"])?).abs() < 1e-12,
        "unexpected deployed model"
    );
    let fits = data["refits"].as_array().context("missing refits")?;
    ensure!(fits.len() == 3, "expected three refits");
    for run in fits {
        let fit = &run["result"];
        check_peak(fit)?;
        let metrics = &fit["best"]["metrics"];
        ensure!(
            fit["inputs"] == search["inputs"]
                && fit["content_sha256"] == data["content_sha256"]
                && fit["best"]["epoch"] == selected["best_epoch"]
                && metrics["ndcg_at_10"] == valid["ndcg_at_10"]
                && metrics["mrr_at_10"] == valid["mrr_at_10"]
                && number(&run["wall_seconds"])? >= number(&fit["elapsed_seconds"])?
                && number(&run["peak_rss_bytes"])? >= number(&fit["peak_rss_bytes"])?,
            "refit changed the selected model, data or scores"
        );
    }
    let mut means = vec![];
    let mut first = vec![];
    for (trial, name) in board
        .iter()
        .rev()
        .zip(["Base", "+ cosine", "No text", "All eight"])
    {
        means.push((name, 1. - number(&trial["mean_score"])?));
        first.push((name, 1. - number(&trial["runs"][0]["score"])?));
    }
    Ok(vec![
        Group {
            title: "Mean · seeds 42, 7 and 123",
            bars: means,
        },
        Group {
            title: "Seed 42 · fixed before selection",
            bars: first,
        },
    ])
}

// The pre-commit playbook comparison measured RSS from inside the worker.
// It is a different workload from the CLI-only process trials below.
fn development_runs(data: &Value) -> Result<()> {
    let runs = data["development_comparison"]
        .as_array()
        .context("missing loader comparison")?;
    ensure!(runs.len() == 10, "expected five pairs");
    let workers = [&runs[0]["worker_sha256"], &runs[1]["worker_sha256"]];
    ensure!(workers[0] != workers[1], "duplicate loader worker");
    for (i, run) in runs.iter().enumerate() {
        let j = (i + i / 2) % 2;
        check_peak(run)?;
        ensure!(
            run["round"] == i / 2 + 1
                && run["method"] == ["buffered", "streamed"][j]
                && &run["worker_sha256"] == workers[j]
                && run["split"] == "validation.csv"
                && run["process_scope"] == "msweb"
                && run["input_sha256"]
                    == json!([data["train"]["sha256"], data["validation"]["sha256"]])
                && run["model_content_sha256"] == data["content_sha256"]
                && run["report_sha256"] == data["validation"]["comparison_sha256"]
                && number(&run["wall_seconds"])? >= number(&run["elapsed_seconds"])?,
            "mismatched loader comparison"
        );
    }
    Ok(())
}

#[derive(Deserialize)]
struct Exposure {
    k: u64,
    distinct_items: u64,
    catalog_coverage: f64,
    lists_shorter_than_k: u64,
    returned: u64,
}

pub(super) fn check_method(key: &str, m: &Value, n: u64) -> Result<([Shortlist; 4], u64)> {
    let r = &m["ranking"];
    let lists: [Shortlist; 4] = serde_json::from_value(r["at_k"].clone())?;
    let reach: [Exposure; 4] = serde_json::from_value(m["exposure"].clone())?;
    ensure!(
        m["catalog_size"] == AREAS
            && r["groups"] == n
            && r["positive_rows"] == n
            && r["skipped_zero_gain"] == 0
            && r["rows"] == lists[3].returned
            && r["ndcg_at_10"] == lists[3].ndcg
            && r["mrr_at_10"] == lists[3].mrr,
        "invalid {key} denominator or summary"
    );
    let (mut hits, mut areas, mut ndcg, mut mrr) = (0, 0, 0., 0.);
    for (i, &k) in SLOTS.iter().enumerate() {
        let (l, e) = (&lists[i], &reach[i]);
        let short = e.lists_shorter_than_k;
        ensure!(
            l.k == k
                && e.k == k
                && l.hits == l.groups_with_hit
                && (hits..=n).contains(&l.hits)
                && (l.hit_rate - l.hits as f64 / n as f64).abs() < 1e-12
                && l.recall == l.hit_rate
                && (mrr..=l.ndcg + 1e-12).contains(&l.mrr)
                && (ndcg..=l.hit_rate + 1e-12).contains(&l.ndcg)
                && (l.hit_rate / k as f64 - 1e-12..=l.hit_rate + 1e-12).contains(&l.precision)
                && (areas..=AREAS as u64).contains(&e.distinct_items)
                && (e.catalog_coverage - e.distinct_items as f64 / AREAS as f64).abs() < 1e-12
                && short <= n
                && e.returned == l.returned
                && ((n - short) * k..=n * k - short).contains(&l.returned),
            "inconsistent {key} at {k} slots"
        );
        ensure!(key != "ranknet" || short == 0, "incomplete ranker output");
        (hits, areas, ndcg, mrr) = (l.hits, e.distinct_items, l.ndcg, l.mrr);
    }
    Ok((lists, areas))
}

fn quality(split: &Value, n: u64) -> Result<[Vec<(&'static str, f64)>; 3]> {
    let mut bars: [_; 3] = std::array::from_fn(|_| vec![]);
    let paired: [[u64; 4]; 4] = serde_json::from_value(split["paired"].clone())?;
    for counts in &paired {
        ensure!(counts.iter().sum::<u64>() == n, "missing paired visitors");
    }
    for (key, label) in METHODS {
        let (lists, areas) = check_method(key, &split["methods"][key], n)?;
        for (l, [_, only_net, only_rule, both]) in lists.iter().zip(paired) {
            match key {
                "ranknet" => ensure!(l.hits == both + only_net, "network pairs"),
                "confidence" => ensure!(l.hits == both + only_rule, "confidence pairs"),
                _ => {}
            }
        }
        bars[0].push((label, lists[3].ndcg));
        bars[1].push((label, 100. * lists[3].hit_rate));
        bars[2].push((label, areas as f64));
    }
    Ok(bars)
}

// Rebuild the reference triangle directly from the compact visit sets.
// The explorer can swap direction without shipping the individual histories.
fn explorer(data: &Value, write: bool) -> Result<()> {
    let mut names = vec![];
    for row in csv::Reader::from_path("examples/msweb/areas.csv")?.deserialize() {
        let (id, _, name, _): (usize, u16, String, String) = row?;
        ensure!(id == names.len(), "catalog order");
        names.push(name.trim().to_owned());
    }
    ensure!(names.len() == AREAS, "invalid area count");
    let mut shared: Vec<_> = (1..=AREAS).map(|n| vec![0u32; n]).collect();
    let mut unique = BTreeSet::new();
    let mut demo = json!({"names":names, "schema":data["schema"]});
    for (split, expected) in [
        ("reference", 19522),
        ("train", 5779),
        ("validation", 3398),
        ("test", 3453),
    ] {
        let input = &data[split];
        let mut rows = csv::Reader::from_path(format!("examples/msweb/{split}.csv"))?;
        let (mut n, mut visible, mut cold) = (0, 0, 0);
        let mut cohorts = [0u64; 3];
        for record in rows.records() {
            let row = record?;
            let seen = row[1]
                .split_whitespace()
                .map(str::parse::<usize>)
                .collect::<Result<Vec<_>, _>>()?;
            ensure!(
                unique.insert(row[0].to_owned())
                    && !seen.is_empty()
                    && seen.iter().all(|&i| i < AREAS)
                    && seen.windows(2).all(|p| p[0] < p[1]),
                "invalid {split} history"
            );
            visible += seen.len();
            cohorts[match seen.len() {
                1 => 0,
                2..=3 => 1,
                _ => 2,
            }] += 1;
            if split == "reference" {
                for (i, &a) in seen.iter().enumerate() {
                    for &b in &seen[..=i] {
                        shared[a][b] += 1;
                    }
                }
            } else {
                let target: usize = row[2].parse()?;
                ensure!(
                    target < AREAS && !seen.contains(&target),
                    "invalid hidden ID"
                );
                cold += usize::from(shared[target][target] == 0);
                if split == "validation" && n < 12 {
                    let example = &input["examples"][n];
                    let lists: [Vec<usize>; 6] = serde_json::from_value(example["lists"].clone())?;
                    ensure!(
                        example["visitor"] == row[0]
                            && example["seen"] == json!(seen)
                            && example["target"] == target
                            && lists[5].len() == 10,
                        "wrong example {n}"
                    );
                    for list in lists {
                        ensure!(
                            list.len() <= 10
                                && list.iter().all(|id| *id < AREAS && !seen.contains(id))
                                && list.iter().collect::<BTreeSet<_>>().len() == list.len(),
                            "invalid example list"
                        );
                    }
                }
            }
            n += 1;
        }
        ensure!(
            n == expected && input["groups"] == n,
            "changed {split} size"
        );
        if split == "reference" {
            ensure!(
                input["visits"] == visible
                    && input["areas"] == (0..AREAS).filter(|&i| shared[i][i] > 0).count(),
                "reference totals"
            );
            demo["population"] = n.into();
        } else {
            let candidates = if split == "train" {
                32 * n
            } else {
                AREAS * n - visible
            };
            ensure!(
                input["visible"] == visible
                    && input["rows"] == candidates
                    && input["zero_reference_targets"] == cold,
                "changed {split} candidates"
            );
            if split != "train" {
                let parts: [[[u64; 4]; 4]; 3] = serde_json::from_value(input["cohorts"].clone())?;
                for (part, size) in parts.iter().zip(cohorts) {
                    ensure!(
                        part.iter().all(|c| c.iter().sum::<u64>() == size),
                        "wrong history size"
                    );
                }
                for (i, _) in SLOTS.iter().enumerate() {
                    let sums: [u64; 4] =
                        std::array::from_fn(|j| parts.iter().map(|c| c[i][j]).sum());
                    ensure!(
                        input["paired"][i] == json!(sums),
                        "history groups do not add up"
                    );
                }
                check_peak(&input["runtime"])?;
                demo[split] =
                    json!({"groups":n, "methods":input["methods"], "paired":input["paired"]});
            }
        }
    }
    demo["shared"] = json!(shared);
    demo["examples"] = data["validation"]["examples"].clone();
    let text = format!("{demo}\n");
    ensure!(!text.contains("--"), "unsafe HTML comment");
    let path = "design/web-areas.json";
    if write {
        fs::write(path, text)?;
    } else {
        ensure!(
            fs::read_to_string(path)? == text,
            "stale {path}: run cargo xtask charts --write"
        );
    }
    Ok(())
}

fn timings(data: &Value) -> Result<[Vec<Group>; 2]> {
    let test = &data["test"];
    let rows = test["rows"].as_u64().context("missing candidate count")?;
    let mut measurements = [[[0.; 6]; 3]; 4];
    let orders = [
        [1, 32, 256],
        [32, 256, 1],
        [256, 1, 32],
        [256, 32, 1],
        [1, 256, 32],
        [32, 1, 256],
    ];
    let trials = data["trials"].as_array().context("missing trials")?;
    ensure!(
        trials.len() == orders.len()
            && data["verification"]["batches"] == json!([1, 32, 256])
            && data["verification"]["predictions_sha256"] == test["predictions_sha256"],
        "unmatched trials"
    );
    for (round, (runs, order)) in trials.iter().zip(orders).enumerate() {
        let runs = runs.as_array().context("missing round")?;
        ensure!(runs.len() == 3, "missing batch size");
        for (run, size) in runs.iter().zip(order) {
            let scoring = &run["scoring"]["result"];
            let t = &scoring["timings"];
            let output = &run["ranking"]["result"];
            check_peak(t)?;
            ensure!(
                run["batch"] == size
                    && scoring["threads"] == 1
                    && scoring["engine"] == "rust"
                    && scoring["model_bytes"] == 3652
                    && t["batch_size"] == size
                    && t["passes"] == 1
                    && t["rows"] == rows
                    && t["batches"] == rows.div_ceil(size)
                    && number(&t["p50_us"])? > 0.
                    && number(&t["p50_us"])? <= number(&t["p95_us"])?
                    && number(&t["p95_us"])? <= number(&t["p99_us"])?
                    && (number(&t["rows_per_second"])? * number(&t["seconds"])? - rows as f64)
                        .abs()
                        < 1e-6
                    && output["rows"] == 34530
                    && output["sha256"] == test["ranked_sha256"],
                "inconsistent scoring or ranking trial"
            );
            let i = match size {
                1 => 0,
                32 => 1,
                _ => 2,
            };
            for (j, key) in ["scoring", "ranking"].iter().enumerate() {
                let wall = number(&run[key]["wall_seconds"])?;
                let bytes = number(&run[key]["peak_rss_bytes"])?;
                ensure!(wall > 0. && bytes > 0., "invalid process measurement");
                measurements[j][i][round] = 1000. * wall;
                measurements[2 + j][i][round] = bytes / 1048576.;
            }
        }
    }
    let mut panels = [vec![], vec![]];
    for (i, rows) in measurements.iter_mut().enumerate() {
        panels[i / 2].push(Group {
            title: [
                "Score CSV · no output file",
                "Rank CSV · write 34,530 suggestions",
            ][i % 2],
            bars: ["1 row", "32 rows", "256 rows"]
                .into_iter()
                .zip(rows.iter_mut().map(|r| median(r)))
                .collect(),
        });
    }
    Ok(panels)
}

pub(super) fn figures(dir: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let data: Value =
        serde_json::from_reader(fs::File::open(dir.join("native-msweb-c91c05c.json"))?)?;
    ensure!(
        data["revision"] == "c91c05cb64f02f4e9e944b0f5ced44d7c11fbd3a"
            && data["schema"]["examples"] == json!(METHODS.map(|m| m.0))
            && data["schema"]["ks"] == json!(SLOTS)
            && data["schema"]["paired"]
                == json!(["neither", "ranknet_only", "confidence_only", "both"])
            && data["schema"]["cohorts"] == json!(["1", "2-3", "4+"])
            && data["validation"]["examples"]
                .as_array()
                .is_some_and(|e| e.len() == 12),
        "unexpected Microsoft Web experiment"
    );
    for file in [
        "areas.csv",
        "reference.csv",
        "train.csv",
        "validation.csv",
        "test.csv",
        "ranking.yaml",
        "ablation.yaml",
    ] {
        let digest =
            crate::install::sha256(fs::File::open(Path::new("examples/msweb").join(file))?)?;
        ensure!(
            data["source_sha256"][file] == digest,
            "changed Microsoft Web input: {file}"
        );
    }
    let inputs = selection(&data)?;
    development_runs(&data)?;
    let [wall, ram] = timings(&data)?;
    let mut plots: [Vec<Group>; 3] = Default::default();
    for (key, title, n) in [
        ("validation", "Validation · 3,398 visitors", 3398),
        ("test", "Test · 3,453 visitors", 3453),
    ] {
        for (plot, bars) in plots.iter_mut().zip(quality(&data[key], n)?) {
            plot.push(Group { title, bars });
        }
    }
    explorer(&data, write)?;
    let site = "Microsoft Web · one hidden area per visitor";
    let cost = "1,004,991 test rows · median of six processes";
    Ok(vec![
        (
            "web-ndcg",
            scaled_panel("NDCG@10", site, true, 4, &plots[0], 1.)?,
        ),
        (
            "web-hit",
            scaled_panel("Hit rate@10 (%)", site, true, 2, &plots[1], 100.)?,
        ),
        (
            "web-areas",
            labeled_panel(
                "Areas shown",
                "Distinct areas across all top-ten lists",
                "◎ Check relevance",
                0,
                &plots[2],
                AREAS as f64,
            )?,
        ),
        (
            "web-inputs",
            scaled_panel(
                "NDCG@10",
                "Microsoft Web · validation only",
                true,
                5,
                &inputs,
                1.,
            )?,
        ),
        ("web-wall", panel("Wall time (ms)", cost, false, 2, &wall)?),
        ("web-ram", panel("Peak RAM (MiB)", cost, false, 2, &ram)?),
    ])
}
