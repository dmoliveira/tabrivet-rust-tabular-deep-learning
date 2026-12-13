//! Run every bundled task with a fresh output directory. No data download.
use anyhow::Result;
use clap::Parser;
use std::{fs, path::Path};
use tabrivet::{Backend, Config, ErrorCosts, Predictor, fit};

#[derive(Parser)]
struct Args {
    /// Score the test splits instead of validation. Use after model selection.
    #[arg(long)]
    test: bool,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let split = if args.test {
        "test.csv"
    } else {
        "validation.csv"
    };
    fs::create_dir_all("runs")?;
    let out = tempfile::Builder::new()
        .prefix("playbook.")
        .tempdir_in("runs")?
        .keep();
    println!("Scoring {split}. Models and CSVs: {}", out.display());
    for recipe in [
        "iris/binary.toml",
        "iris/multiclass.toml",
        "wine/classifier.yaml",
        "letters/classifier.yaml",
        "mpg/regression.yaml",
        "mpg/quantile.yaml",
        "bikes/poisson.yaml",
        "abalone/regression.yaml",
        "abalone/lower.yaml",
        "abalone/upper.yaml",
        "banknote/classifier.yaml",
        "maintenance/classifier.yaml",
        "cars/classifier.yaml",
        "cars/ranking.yaml",
        "restaurants/ranking.yaml",
        "shelf/recommend.yaml",
    ] {
        let path = Path::new("examples").join(recipe);
        let dir = path.parent().unwrap();
        let input = dir.join(split);
        let run = out.join(Path::new(recipe).with_extension(""));
        let model = fit(&Config::load(&path)?, &run)?;
        let metrics = if model.profile().schema.task.is_classification() {
            let report = model.classification_report(&input, 256)?;
            if recipe == "letters/classifier.yaml" {
                model.top_classes_csv(&input, &run.join("shortlist.csv"), 256, 3)?;
                println!(
                    "  Letters top 3: {}",
                    serde_json::to_string(&report.top_k_accuracy[2])?
                );
            }
            fs::write(
                run.join("classification.json"),
                serde_json::to_vec_pretty(&report)?,
            )?;
            report.metrics
        } else {
            model.evaluate(&input, 256)?
        };
        println!("{recipe}: {}", serde_json::to_string(&metrics)?);
        model.predict_csv(&input, &run.join("predictions.csv"), 256)?;
        match recipe {
            "maintenance/classifier.yaml" => {
                let costs = ErrorCosts {
                    false_positive: 1,
                    false_negative: 10,
                };
                let (rule, selection) =
                    model.select_threshold(&dir.join("decision.csv"), 256, costs)?;
                rule.save(&run.join("threshold.json"))?;
                println!("  Selection cost: {}", selection.selected.total_cost);
                if args.test {
                    let detector = model.thresholded(&rule)?;
                    let report = detector.evaluate(&input, 256)?;
                    detector.predict_csv(&input, &run.join("alerts.csv"), 256)?;
                    fs::write(
                        run.join("decisions.json"),
                        serde_json::to_vec_pretty(&report)?,
                    )?;
                    println!("  Held-out decisions: {}", serde_json::to_string(&report)?);
                }
            }
            "abalone/regression.yaml"
            | "banknote/classifier.yaml"
            | "letters/classifier.yaml"
            | "abalone/upper.yaml" => {
                let split = dir.join("calibration.csv");
                let lower;
                let cutoff;
                let calibrated = if recipe == "abalone/upper.yaml" {
                    lower =
                        Predictor::load(&out.join("abalone/lower/best.safetensors"), Backend::Cpu)?;
                    cutoff = lower.calibrate_quantiles(&model, &split, 256, 90)?;
                    lower.calibrated_quantiles(&model, &cutoff)?
                } else {
                    cutoff = model.calibrate(&split, 256, 90)?;
                    model.calibrated(&cutoff)?
                };
                cutoff.save(&run.join("calibration.json"))?;
                calibrated.predict_csv(&input, &run.join("regions.csv"), 256)?;
                if args.test {
                    let report = calibrated.evaluate(&input, 256)?;
                    println!("  Held-out coverage: {}", serde_json::to_string(&report)?);
                }
            }
            "wine/classifier.yaml" => {
                model.embed_csv(&input, &run.join("embeddings.csv"), 256)?;
            }
            "cars/ranking.yaml" => {
                model.recommend_csv(&input, &run.join("ranked.csv"), 256, "query", "option", 3)?;
            }
            "restaurants/ranking.yaml" => {
                model.recommend_csv(&input, &run.join("ranked.csv"), 256, "diner", "venue", 3)?;
            }
            "shelf/recommend.yaml" => {
                model.recommend_csv(
                    &dir.join("candidates.csv"),
                    &run.join("books.csv"),
                    256,
                    "reader",
                    "title",
                    2,
                )?;
            }
            _ => {}
        }
    }
    Ok(())
}
