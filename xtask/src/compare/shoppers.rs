//! Does adding a similar-shopper vote improve a fixed Online Retail ranker?
//! Only validation selects a checkpoint or a neighborhood size. All designs
//! train on the same file, including the same unselected vote columns.
mod serving;
pub(crate) mod speed;
mod stats;

use super::{
    atlas::{Timing, compact_inputs, worker},
    digest,
    fit_trials::{self, Identity},
    invoke, read_json, save, seeded_recipe, valid_hash,
};
use crate::{build, install::sha256, output_dir};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use serving::Serving;
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    process::Command,
};

const FILE: &str = "native-shoppers.json";
const AUDITED: &str = "c3c0b3be6ccfde680fed1ed6fdbf38ba6535ff3be81a539d476b5aae4bfa5a93";
const SEEDS: [u32; 3] = [42, 7, 123];
const DESIGNS: [&str; 4] = ["base", "k10", "k50", "k200"];

#[derive(clap::Args)]
pub struct Args {
    /// Score only the baseline and the frozen validation winner on later purchases.
    #[arg(long, conflicts_with = "archive")]
    include_test: bool,
    /// Verify the published validation, test and serving evidence offline.
    #[arg(long)]
    archive: bool,
}

#[derive(Serialize, Deserialize)]
pub(super) struct Fit {
    pub design: String,
    pub seed: u32,
    recipe_sha256: String,
    pub best_epoch: u64,
    pub epochs: u64,
    pub fit_seconds: f64,
    pub process: Timing,
    identity: Identity,
    pub validation: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub test: Option<Test>,
}

#[derive(Serialize, Deserialize)]
pub(super) struct Test {
    pub metrics: Value,
    pub process: Timing,
    prediction_sha256: String,
}

#[derive(Serialize, Deserialize)]
pub(super) struct Study {
    cli_sha256: String,
    playbook_sha256: String,
    rerank_sha256: String,
    compact_sha256: BTreeMap<String, String>,
    pub preparation: Timing,
    inputs: Value,
    pub fits: Vec<Fit>,
    pub validation: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub test: Option<Value>,
    pub serving: [Serving; 2],
}

fn recipe(design: &str, seed: u32) -> Result<String> {
    let source = Path::new("examples/retail");
    let original = seeded_recipe(&source.join("ranking.yaml"), seed.into())?;
    if design == "base" {
        return Ok(original);
    }
    let text = seeded_recipe(&source.join("shoppers.yaml"), seed.into())?;
    ensure!(text.matches(", vote200").count() == 1 && text.replace(", vote200", "") == original);
    Ok(text.replace("vote200", &format!("vote{}", &design[1..])))
}

fn path(root: &Path, fit: &Fit) -> PathBuf {
    root.join(format!("run-{}-{}", fit.design, fit.seed))
}

fn model(root: &Path, fit: &Fit) -> PathBuf {
    path(root, fit).join("best.safetensors")
}

fn number(v: &Value) -> Result<f64> {
    v.as_f64().context("missing shopper measurement")
}

fn fit(cli: &Path, root: &Path, design: &str, seed: u32, inputs: &Value) -> Result<Fit> {
    let id = format!("{design}-{seed}");
    let config = root.join(format!("{id}.yaml"));
    let run = root.join(format!("run-{id}"));
    fs::write(&config, recipe(design, seed)?)?;
    let (process, report) = worker(
        Command::new(cli)
            .arg("train")
            .arg(&config)
            .args(["--quiet", "--run"])
            .arg(&run),
    )?;
    save(&run.join("fit.json"), &report)?;
    let checked = fit_trials::inspect(cli, &run, root, &report)?;
    ensure!(
        report["inputs"] == *inputs
            && checked.settings["seed"] == seed
            && checked.settings["threads"] == 1
            && checked.settings["batch_size"] == 128
    );
    let best = &report["best"];
    println!(
        "{id} · validation NDCG@10 ↑ {:.6} · MRR@10 ↑ {:.6} · {:.2} s · {} peak",
        number(&best["metrics"]["ndcg_at_10"])?,
        number(&best["metrics"]["mrr_at_10"])?,
        process.wall_seconds,
        crate::ram_mib(&json!(process.peak_rss_bytes))
    );
    Ok(Fit {
        design: design.into(),
        seed,
        recipe_sha256: digest(&config)?,
        best_epoch: best["epoch"].as_u64().context("missing selected epoch")?,
        epochs: report["completed_epochs"]
            .as_u64()
            .context("missing total epochs")?,
        fit_seconds: number(&report["elapsed_seconds"])?,
        process,
        identity: checked.identity,
        validation: best["metrics"].clone(),
        test: None,
    })
}

fn final_score(cli: &Path, root: &Path, input: &Path, fit: &Fit) -> Result<Test> {
    let best = model(root, fit);
    let output = path(root, fit).join("test.csv");
    let (process, metrics) = worker(
        Command::new(cli)
            .arg("evaluate")
            .arg(&best)
            .arg(input)
            .args(["--batch-size", "128", "--threads", "1", "--detailed"]),
    )?;
    let export = invoke(
        Command::new(cli)
            .arg("predict")
            .arg(&best)
            .arg(input)
            .args(["--batch-size", "128", "--threads", "1", "-o"])
            .arg(&output),
    )?;
    ensure!(
        export["model_content_sha256"] == fit.identity.model_content_sha256
            && export["rows"] == metrics["rows"]
    );
    Ok(Test {
        metrics,
        process,
        prediction_sha256: digest(&output)?,
    })
}

fn analyze(root: &Path, labeled: &Path, fits: &[Fit], split: &str) -> Result<Value> {
    let exports = std::array::from_fn(|i| {
        [0, 3].map(|j| path(root, &fits[4 * i + j]).join(format!("{split}.csv")))
    });
    stats::analyze(&root.join("train.csv"), labeled, &exports)
}

fn collect(test: bool) -> Result<PathBuf> {
    let cli = build("tabrivet", true)?;
    let playbook = build("playbook", true)?;
    let rerank = build("rerank", true)?;
    let root = output_dir("shoppers.")?;
    println!("Saving Online Retail evidence under {}", root.display());
    let hashes = || -> Result<_> { Ok([digest(&cli)?, digest(&playbook)?, digest(&rerank)?]) };
    let [cli_sha256, playbook_sha256, rerank_sha256] = hashes()?;
    let compact_sha256 = compact_inputs("retail", false)?;
    let data = root.join("data");
    let mut prepare = Command::new(&playbook);
    prepare
        .args(["--only", "retail", "--shopper-votes", "--prepare"])
        .arg(&data);
    if test {
        prepare.arg("--test");
    }
    let (preparation, _) = worker(&prepare)?;
    let check = invoke(
        Command::new(&cli)
            .arg("check")
            .arg(data.join("ranking.yaml")),
    )?;
    let mut inputs = check["inputs"].clone();
    let mut fits = vec![];
    for seed in SEEDS {
        for design in DESIGNS {
            fits.push(fit(&cli, &data, design, seed, &inputs)?);
        }
    }
    let validation = analyze(&data, &data.join("validation.csv"), &fits, "validation")?;
    check_analysis(&fits, &validation, false)?;
    let winner = winner(&fits)?;
    println!("Mean validation NDCG@10 selects {winner}.");
    let test = if test {
        ensure!(
            winner == "k200",
            "validation winner differs from the frozen study; stopping before test"
        );
        let input = data.join("test.csv");
        let hash = digest(&input)?;
        for fit in &mut fits {
            if matches!(fit.design.as_str(), "base" | "k200") {
                fit.test = Some(final_score(&cli, &data, &input, fit)?);
            }
        }
        let result = analyze(&data, &input, &fits, "test")?;
        ensure!(digest(&input)? == hash);
        inputs["test"] = json!({"sha256":hash,"groups":3351,"rows":428928});
        Some(result)
    } else {
        None
    };
    println!("Checking validation lists against CSV and timing full and text-filtered reranking.");
    let serving = [
        Serving::measure(&rerank, &data, None, &fits)?,
        Serving::measure(&rerank, &data, Some(50), &fits)?,
    ];
    for split in ["train", "validation"] {
        ensure!(inputs[split]["sha256"] == digest(&data.join(format!("{split}.csv")))?);
    }
    ensure!(
        hashes()?
            == [
                cli_sha256.clone(),
                playbook_sha256.clone(),
                rerank_sha256.clone()
            ]
    );
    let study = Study {
        cli_sha256,
        playbook_sha256,
        rerank_sha256,
        compact_sha256,
        preparation,
        inputs,
        fits,
        validation,
        test,
        serving,
    };
    save(&root.join(FILE), &serde_json::to_value(study)?)?;
    Ok(root)
}

fn winner(fits: &[Fit]) -> Result<&'static str> {
    let mut best = ("", f64::NEG_INFINITY);
    for (j, design) in DESIGNS.iter().enumerate() {
        let mut sum = 0.;
        for (i, &seed) in SEEDS.iter().enumerate() {
            let fit = &fits[i * DESIGNS.len() + j];
            ensure!(fit.seed == seed && fit.design == *design);
            sum += number(&fit.validation["ndcg_at_10"])?;
        }
        if sum > best.1 {
            best = (design, sum);
        }
    }
    Ok(best.0)
}

// Recompute each score independently from positional exports. The stable
// sort in stats retains product order even on a boundary tie.
fn check_analysis(fits: &[Fit], analysis: &Value, test: bool) -> Result<()> {
    let (cutoff, groups, eligible) = if test {
        (304, 3351, 1521)
    } else {
        (243, 2920, 1161)
    };
    ensure!(
        analysis["queries"] == groups
            && analysis["eligible"] == eligible
            && analysis["cutoff"] == cutoff
            && analysis["shopper"]["n"] == eligible
            && analysis["bootstrap"]["replicates"] == 20000
    );
    for fit in fits {
        let i = match fit.design.as_str() {
            "base" => 0,
            "k200" => 1,
            _ => {
                ensure!(fit.test.is_none());
                continue;
            }
        };
        let row = &analysis["seeds"][fit.seed.to_string()];
        let metrics = if test {
            let held = fit.test.as_ref().context("missing test fit")?;
            held.process.check()?;
            ensure!(
                valid_hash(&held.prediction_sha256)
                    && held.metrics["positive_rows"] == analysis["purchased_items"]
                    && held.metrics["at_k"][3]["hits"] == row["items"]["counts"][i]
                    && held.metrics["at_k"][3]["groups_with_hit"] == row["any"]["counts"][i]
            );
            &held.metrics
        } else {
            &fit.validation
        };
        ensure!(
            metrics["rows"] == groups * 128
                && metrics["groups"] == groups
                && metrics["skipped_zero_gain"] == groups - eligible
                && row["n"] == eligible
        );
        for (name, key) in [("ndcg", "ndcg_at_10"), ("mrr", "mrr_at_10")] {
            ensure!(
                (number(&row[name][&fit.design])? - number(&metrics[key])?).abs() < 1e-12,
                "{} seed {}: exported {name} differs from model evaluation",
                fit.design,
                fit.seed
            );
        }
    }
    Ok(())
}

fn load(dir: &Path, archive: bool) -> Result<Study> {
    let path = dir.join(FILE);
    if archive {
        ensure!(digest(&path)? == AUDITED, "changed Online Retail study");
    }
    let s: Study = serde_json::from_value(read_json(&path)?)?;
    ensure!(
        s.compact_sha256 == compact_inputs("retail", false)?
            && [&s.cli_sha256, &s.playbook_sha256, &s.rerank_sha256]
                .iter()
                .all(|h| valid_hash(h))
            && s.inputs["train"]["groups"] == 1884
            && s.inputs["train"]["rows"] == 241152
            && s.inputs["validation"]["groups"] == 2920
            && s.inputs["validation"]["rows"] == 373760
            && s.fits.len() == DESIGNS.len() * SEEDS.len()
            && s.serving[0].pool.is_none()
            && s.serving[1].pool == Some(50)
    );
    s.preparation.check()?;
    let selected = winner(&s.fits)?;
    for fit in &s.fits {
        fit.process.check()?;
        ensure!(
            fit.fit_seconds > 0.
                && fit.fit_seconds <= fit.process.wall_seconds
                && (1..=fit.epochs).contains(&fit.best_epoch)
                && fit.epochs <= 10
                && valid_hash(&fit.identity.model_content_sha256)
                && sha256(recipe(&fit.design, fit.seed)?.as_bytes())? == fit.recipe_sha256
                && fit.validation["rows"] == 373760
                && fit.validation["groups"] == 2920
                && fit.validation["skipped_zero_gain"] == 1759
        );
        for m in ["ndcg_at_10", "mrr_at_10"] {
            ensure!((0.0..=1.).contains(&number(&fit.validation[m])?));
        }
    }
    check_analysis(&s.fits, &s.validation, false)?;
    if let Some(test) = &s.test {
        ensure!(selected == "k200" && s.inputs["test"]["sha256"].as_str().is_some_and(valid_hash));
        check_analysis(&s.fits, test, true)?;
    } else {
        ensure!(!archive && s.fits.iter().all(|f| f.test.is_none()) && s.inputs["test"].is_null());
    }
    for case in &s.serving {
        case.check(&s.fits)?;
    }
    Ok(s)
}

pub(super) fn archived(dir: &Path) -> Result<Study> {
    load(dir, true)
}

pub fn run(args: Args) -> Result<()> {
    let s = if args.archive {
        archived(Path::new("benchmarks/results"))?
    } else {
        load(&collect(args.include_test)?, false)?
    };
    println!(
        "Online Retail · 241,152 training rows · mean validation NDCG@10 ↑ selects {}",
        winner(&s.fits)?
    );
    for (name, a) in [
        ("Validation", Some(&s.validation)),
        ("Test", s.test.as_ref()),
    ] {
        let Some(a) = a else { continue };
        let queries = a["queries"].as_u64().context("missing shoppers")?;
        println!(
            "{name} · {} rows · {} of {queries} shoppers with purchases",
            128 * queries,
            a["eligible"]
        );
        for (metric, label) in [("ndcg", "NDCG@10"), ("mrr", "MRR@10")] {
            let m = &a["shopper"][metric];
            println!(
                "  {label} ↑ {:.6} → {:.6} · Δ {:+.6} · 95% paired interval [{:+.6}, {:+.6}]",
                number(&m["base"])?,
                number(&m["k200"])?,
                number(&m["delta"])?,
                number(&m["ci95"][0])?,
                number(&m["ci95"][1])?
            );
        }
    }
    for case in &s.serving {
        println!(
            "Validation · {} rows · previous: baseline, current: vote200",
            case.rows
        );
        case.check(&s.fits)?.print("rank");
    }
    Ok(())
}
