//! Validate the visitor counts, paired decisions and timing samples shown in the manual.
use super::{Group, panel, scaled_panel, verify_trials};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{fs::File, path::Path};

const METHODS: [(&str, &str); 4] = [
    ("popularity", "Popularity"),
    ("last_one", "Last one"),
    ("last_two", "Last two"),
    ("network", "TabRivet"),
];

#[derive(Deserialize)]
struct Hits {
    rows: u64,
    top1: u64,
    top3: u64,
}

fn number(v: &Value) -> Result<f64> {
    v.as_f64().context("missing MSNBC measurement")
}

fn check_peak(record: &Value) -> Result<()> {
    let bytes = number(&record["peak_rss_bytes"])?;
    ensure!(
        bytes > 0.
            && (bytes * 100. / 1_048_576.).round_ties_even() / 100.
                == number(&record["peak_rss_mib"])?,
        "inconsistent MSNBC peak RAM"
    );
    Ok(())
}

fn check_runs(data: &Value) -> Result<()> {
    let search = &data["validation_search"];
    ensure!(
        search["metric"] == "log_loss"
            && search["inputs"]["train"]["rows"] == 172_530
            && search["inputs"]["validation"]["rows"] == 37_053
            && search["inputs"]["train"]["sha256"] == data["source_sha256"]["train.csv"]
            && search["inputs"]["validation"]["sha256"] == data["source_sha256"]["validation.csv"],
        "wrong MSNBC selection objective or input"
    );
    check_peak(search)?;
    verify_trials(
        search,
        [
            json!([]),
            json!(["distinct", "last_count", "streak", "switches"]),
            json!([
                "distinct",
                "lag2",
                "lag3",
                "lag4",
                "lag5",
                "last_count",
                "streak",
                "switches"
            ]),
        ],
    )?;
    let selected = &search["leaderboard"][0]["runs"][0];
    let trials = data["trials"].as_array().context("missing MSNBC timings")?;
    ensure!(
        trials.len() == 3
            && selected["content_sha256"] == data["content_sha256"]
            && selected["score"] == data["validation"]["network"]["log_loss"],
        "unexpected MSNBC model selection"
    );
    for trial in trials {
        let fit = &trial["training"];
        check_peak(fit)?;
        let inference = trial["inference"]
            .as_array()
            .context("missing scoring trials")?;
        ensure!(
            fit["inputs"] == search["inputs"]
                && fit["best"]["epoch"] == selected["best_epoch"]
                && fit["best"]["metrics"]["log_loss"] == selected["score"]
                && number(&fit["elapsed_seconds"])? > 0.
                && inference.len() == 2,
            "inconsistent MSNBC refit"
        );
        for size in [1_u64, 256] {
            let run = inference
                .iter()
                .find(|r| r["timings"]["batch_size"] == size)
                .context("missing MSNBC batch size")?;
            let t = &run["timings"];
            check_peak(t)?;
            ensure!(
                run["model_bytes"] == 21_852
                    && run["engine"] == "rust"
                    && run["threads"] == 1
                    && t["passes"] == 10
                    && t["rows"] == 372_760
                    && t["batches"] == 10 * 37_276_u64.div_ceil(size)
                    && number(&t["p50_us"])? > 0.
                    && number(&t["p50_us"])? <= number(&t["p95_us"])?
                    && number(&t["p95_us"])? <= number(&t["p99_us"])?
                    && number(&t["seconds"])? > 0.
                    && (number(&t["rows_per_second"])? * number(&t["seconds"])? - 372_760.).abs()
                        < 1e-6,
                "inconsistent MSNBC scoring trial"
            );
        }
    }
    Ok(())
}

// The interactive lesson reveals real validation outcomes. Keep its examples
// tied to the corresponding CSV rows and the 17-class probability scale.
fn check_examples(examples: &Value) -> Result<()> {
    let mut file = csv::Reader::from_path("examples/msnbc/validation.csv")?;
    let rows = file
        .deserialize::<[u8; 10]>()
        .take(8)
        .collect::<csv::Result<Vec<_>>>()?;
    let examples = examples.as_array().context("missing MSNBC examples")?;
    ensure!(rows.len() == 8 && examples.len() == 5, "missing visitor");
    for (example, index) in examples.iter().zip([1, 3, 4, 6, 8]) {
        let visit = rows[index - 1];
        let [a, p, b, q, c, r]: [f64; 6] = serde_json::from_value(example["top3"].clone())?;
        ensure!(
            example["row"] == index
                && example["path"] == json!(&visit[..5])
                && example["next"] == visit[9]
                && [a, b, c]
                    .iter()
                    .all(|x| x.fract() == 0. && (0. ..17.).contains(x))
                && a != b
                && b != c
                && a != c
                && p >= q
                && q >= r
                && r >= 0.
                && p + q + r <= 1. + 1e-12
                && p + q + 15. * r >= 1. - 1e-12,
            "invalid MSNBC example for validation visitor {index}"
        );
    }
    Ok(())
}

pub(super) fn figures(dir: &Path) -> Result<Vec<(&'static str, String)>> {
    let data: Value = serde_json::from_reader(File::open(dir.join("native-msnbc-be2e577.json"))?)?;
    for file in [
        "train.csv",
        "validation.csv",
        "test.csv",
        "sections.csv",
        "next.yaml",
        "ablation.yaml",
    ] {
        let digest = crate::install::sha256(File::open(Path::new("examples/msnbc").join(file))?)?;
        ensure!(
            data["source_sha256"][file] == digest,
            "changed MSNBC input: {file}"
        );
    }
    check_runs(&data)?;
    check_examples(&data["validation"]["examples"])?;
    let mut losses = Vec::new();
    let mut all = Vec::new();
    let mut switches = Vec::new();
    for (name, title, rows, changed) in [
        ("validation", "Validation · 37,053 visitors", 37_053, 12_676),
        ("test", "Test · 37,276 visitors", 37_276, 12_892),
    ] {
        let split = &data[name];
        check_peak(&split["playbook"])?;
        let mut bars = Vec::new();
        for (method, label) in METHODS {
            let report = &split[method];
            let hits: [u64; 17] = serde_json::from_value(report["top_k_hits"].clone())?;
            let mut totals = [0, 0];
            for (group, n) in [("repeat", rows - changed), ("switch", changed)] {
                let h: Hits = serde_json::from_value(report["hits"][group].clone())?;
                ensure!(
                    h.rows == n && h.top1 <= h.top3 && h.top3 <= n,
                    "invalid {name} {method} {group} count"
                );
                totals[0] += h.top1;
                totals[1] += h.top3;
                if name == "test" && group == "switch" {
                    switches.push((label, 100. * h.top3 as f64 / n as f64));
                }
            }
            ensure!(
                report["rows"] == rows
                    && hits.is_sorted()
                    && hits[16] == rows
                    && totals == [hits[0], hits[2]]
                    && (number(&report["accuracy"])? * rows as f64 - hits[0] as f64).abs() < 1e-8,
                "inconsistent {name} {method} shortlist"
            );
            bars.push((label, number(&report["log_loss"])?));
            if name == "test" {
                all.push((label, 100. * hits[2] as f64 / rows as f64));
            }
        }
        for (k, key) in [(0, "top1"), (2, "top3")] {
            let paired = &split["paired"][key];
            let count = |field: &str| {
                paired[field]
                    .as_u64()
                    .filter(|v| *v <= rows)
                    .context("missing or invalid paired visitor count")
            };
            let both = count("both")?;
            let net = count("network_only")?;
            let rule = count("last_two_only")?;
            ensure!(
                both + net + rule + count("neither")? == rows
                    && split["network"]["top_k_hits"][k] == both + net
                    && split["last_two"]["top_k_hits"][k] == both + rule,
                "inconsistent {name} {key} paired results"
            );
        }
        losses.push(Group { title, bars });
    }
    Ok(vec![
        (
            "clicks-loss",
            panel(
                "Log loss",
                "MSNBC · probability of the next section",
                false,
                4,
                &losses,
            )?,
        ),
        (
            "clicks-accuracy",
            scaled_panel(
                "Top 3 accuracy (%)",
                "MSNBC · held-out visitors · three slots",
                true,
                2,
                &[
                    Group {
                        title: "All 37,276 visitors",
                        bars: all,
                    },
                    Group {
                        title: "12,892 who switched sections",
                        bars: switches,
                    },
                ],
                100.,
            )?,
        ),
    ])
}
