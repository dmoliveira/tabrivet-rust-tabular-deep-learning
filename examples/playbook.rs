//! Run every bundled task with a fresh output directory. No data download.
mod msnbc;
mod msweb;
mod retail;

use anyhow::{Result, ensure};
use clap::Parser;
use std::{
    fs,
    path::{Path, PathBuf},
};
use tabrivet::{
    Backend, ClassificationReport, Config, ErrorCosts, Metrics, PermutationOptions, Predictor,
    RankingReport, ReviewReport, Task, fit,
};

#[derive(Parser)]
struct Args {
    /// Score the test splits instead of validation. Use after model selection.
    #[arg(long)]
    test: bool,
    /// Run only one dataset, e.g. `--only retail` or `--only iris`.
    #[arg(default_value_if("peer_votes", "true", "msweb"))]
    #[arg(default_value_if("shopper_votes", "true", "retail"))]
    #[arg(long, value_parser = ["iris", "wine", "letters", "digits", "motion", "spam", "bank", "mpg", "bikes", "energy", "airfoil", "abalone", "banknote", "maintenance", "cars", "restaurants", "shelf", "retail", "msnbc", "msweb"])]
    only: Option<String>,
    /// Microsoft Web: replace mean confidence with a vote split among other areas.
    #[arg(long)]
    peer_votes: bool,
    /// Online Retail: add a vote from up to 200 similar shoppers.
    #[arg(long, conflicts_with = "peer_votes")]
    shopper_votes: bool,
    /// Expand candidate tables without fitting. Use --only retail or --only msweb.
    #[arg(long, value_name = "NEW_DIR")]
    prepare: Option<PathBuf>,
}

// Keep the compact event log in Git and stream the expanded candidate
// tables into this run. See notebooks/src/retail.rs for a guided version.
fn shopping(out: &Path, test: bool, shopper_votes: bool) -> Result<()> {
    use tabrivet::{
        baskets::{PurchaseLog, Split},
        features::Tfidf,
    };
    let source = Path::new("examples/retail");
    let data = retail::load(source)?;
    let text = Tfidf::fit(&data.names, 1024)?.transform(&data.names)?;
    let log = PurchaseLog::from_sparse(text, data.events)?;
    fs::create_dir(out)?;
    fs::copy(source.join("ranking.yaml"), out.join("ranking.yaml"))?;
    let neighbors: &[usize] = if shopper_votes { &[10, 50, 200] } else { &[] };
    if shopper_votes {
        fs::copy(source.join("shoppers.yaml"), out.join("shoppers.yaml"))?;
    }
    log.write_csv_with_votes(
        &out.join("train.csv"),
        &[121..182, 182..243],
        Split::Train,
        &[10],
        neighbors,
    )?;
    for (name, window) in [("validation", 243..304), ("test", 304..365)] {
        if name == "test" && !test {
            break;
        }
        let reports = log.write_csv_with_votes(
            &out.join(format!("{name}.csv")),
            std::slice::from_ref(&window),
            Split::Evaluate,
            RankingReport::DEFAULT_CUTOFFS,
            neighbors,
        )?;
        fs::write(
            out.join(format!("{name}-top-k.json")),
            serde_json::to_vec_pretty(&reports)?,
        )?;
        let scores = reports.into_metrics();
        fs::write(
            out.join(format!("{name}-baselines.json")),
            serde_json::to_vec_pretty(&scores)?,
        )?;
        let summary = format!(
            "  {name} NDCG@10 ↑ · popularity {:.4} · repeats {:.4} · content {:.4}",
            1. - scores.popularity.score(),
            1. - scores.repeats.score(),
            1. - scores.content.score()
        );
        if shopper_votes {
            eprintln!("{summary}");
        } else {
            println!("{summary}");
        }
    }
    // Keep the deployed recipe separate from the optional validation study.
    let mut study = Config::load(&out.join("ranking.yaml"))?;
    study.schema.features.push("days_since".into());
    study.write_new(&out.join("study.yaml"))?;
    Ok(())
}

// Temperature scaling and conformal class sets are separate experiments.
// Freeze the model and fit the temperature before reading any test labels.
fn classification(
    model: &Predictor,
    run: &Path,
    input: &Path,
    calibration: Option<&Path>,
) -> Result<ClassificationReport> {
    let temperature = calibration
        .map(|path| model.fit_temperature(path, 256))
        .transpose()?;
    let percentages = if model.profile().schema.task == Task::Binary {
        ReviewReport::DEFAULT_PERCENTAGES
    } else {
        &[]
    };
    let report = model.classification_report_with_review(input, 256, percentages)?;
    if let Some(review) = &report.review {
        review.save_svg(&run.join("review.svg"))?;
        println!("{}", review.table()?);
    }
    report.save_reliability(&run.join("reliability.svg"))?;
    fs::write(
        run.join("classification.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    if let Some((t, _)) = temperature {
        t.save(&run.join("temperature.json"))?;
        let view = model.temperature_scaled(&t)?;
        let scaled = view.classification_report_with_review(input, 256, percentages)?;
        ensure!(
            scaled.top_k_accuracy == report.top_k_accuracy
                && scaled.confusion_matrix == report.confusion_matrix
                && scaled.review == report.review,
            "temperature changed class predictions"
        );
        view.predict_csv(input, &run.join("scaled-predictions.csv"), 256)?;
        scaled.save_reliability(&run.join("scaled-reliability.svg"))?;
        fs::write(
            run.join("scaled-classification.json"),
            serde_json::to_vec_pretty(&scaled)?,
        )?;
        println!(
            "  T = {:.4} · test log loss ↓ {:.5e} → {:.5e} · calibration error ↓ {:.5e} → {:.5e}",
            t.value(),
            report.metrics.score(),
            scaled.metrics.score(),
            report.expected_calibration_error,
            scaled.expected_calibration_error
        );
    }
    Ok(report)
}

// Test each signal alone and both together on the same validation rows.
// The last Car Evaluation group is constant within each query.
fn shuffles(
    recipe: &str,
    model: &Predictor,
    input: &Path,
    run: &Path,
    baseline: &Metrics,
) -> Result<()> {
    let groups: &[&[&str]] = match recipe {
        "mpg/regression.yaml" => &[&["weight"], &["horsepower"], &["weight", "horsepower"]],
        "cars/ranking.yaml" => &[
            &["seats"],
            &["safety"],
            &["seats", "safety"],
            &["price", "doors", "boot"],
        ],
        "retail/ranking.yaml" => &[
            &["similarity"],
            &["co_purchase"],
            &["similarity", "co_purchase"],
        ],
        "retail/shoppers.yaml" => &[&["vote200"], &["co_purchase"], &["vote200", "co_purchase"]],
        "msweb/ranking.yaml" => &[&["text"], &["cosine"], &["text", "cosine"]],
        "msweb/votes.yaml" => &[&["peer_vote"], &["cosine"], &["peer_vote", "cosine"]],
        _ => return Ok(()),
    };
    let options = PermutationOptions {
        repeats: 10,
        ..Default::default()
    };
    let report = model.grouped_permutation_importance(input, 128, options, groups)?;
    ensure!(
        &report.baseline == baseline,
        "unexpected shuffle baseline for {recipe}"
    );
    fs::write(
        run.join("shuffles.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    let label = if matches!(baseline, Metrics::Ranking { .. }) {
        "NDCG@10 drop"
    } else {
        "RMSE increase (mpg)"
    };
    for effect in report.groups {
        println!(
            "  {} · mean {label}: {:+.4}",
            effect.features.join(" + "),
            effect.loss_increase
        );
    }
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(
        !args.peer_votes || args.only.as_deref() == Some("msweb"),
        "--peer-votes is for --only msweb"
    );
    ensure!(
        !args.shopper_votes || args.only.as_deref() == Some("retail"),
        "--shopper-votes is for --only retail"
    );
    if let Some(out) = args.prepare {
        let start = std::time::Instant::now();
        match args.only.as_deref() {
            Some("retail") => shopping(&out, args.test, args.shopper_votes)?,
            Some("msweb") => {
                let source = Path::new("examples/msweb");
                msweb::prepare(source, &out, args.test, args.peer_votes)?;
                if args.peer_votes {
                    // The wider table also contains every original feature.
                    fs::copy(source.join("ranking.yaml"), out.join("ranking.yaml"))?;
                }
            }
            _ => anyhow::bail!("--prepare needs --only retail or --only msweb"),
        }
        if args.shopper_votes {
            let memory = tabrivet::ProcessMemory::capture();
            println!(
                "{}",
                serde_json::json!({
                    "directory": out, "elapsed_seconds": start.elapsed().as_secs_f64(),
                    "peak_rss_bytes": memory.peak_rss_bytes, "peak_rss_mib": memory.peak_rss_mib,
                })
            );
        } else {
            println!("Prepared candidate tables: {}", out.display());
        }
        return Ok(());
    }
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
        "digits/classifier.yaml",
        "motion/classifier.yaml",
        "spam/classifier.yaml",
        "bank/classifier.yaml",
        "mpg/regression.yaml",
        "mpg/quantile.yaml",
        "bikes/poisson.yaml",
        "energy/forecast.yaml",
        "airfoil/regression.yaml",
        "abalone/regression.yaml",
        "abalone/lower.yaml",
        "abalone/upper.yaml",
        "banknote/classifier.yaml",
        "maintenance/classifier.yaml",
        "cars/classifier.yaml",
        "cars/ranking.yaml",
        "restaurants/ranking.yaml",
        "shelf/recommend.yaml",
        if args.shopper_votes {
            "retail/shoppers.yaml"
        } else {
            "retail/ranking.yaml"
        },
        "msnbc/next.yaml",
        if args.peer_votes {
            "msweb/votes.yaml"
        } else {
            "msweb/ranking.yaml"
        },
    ] {
        if args
            .only
            .as_ref()
            .is_some_and(|name| !Path::new(recipe).starts_with(name))
        {
            continue;
        }
        let start = std::time::Instant::now();
        let mut web = None;
        let path = if recipe.starts_with("retail/") {
            shopping(&out.join("retail"), args.test, args.shopper_votes)?;
            out.join(recipe)
        } else if recipe.starts_with("msweb/") {
            web = Some(msweb::prepare(
                Path::new("examples/msweb"),
                &out.join("msweb"),
                args.test,
                args.peer_votes,
            )?);
            out.join(recipe)
        } else {
            Path::new("examples").join(recipe)
        };
        let dir = path.parent().unwrap();
        let input = dir.join(split);
        let run = out.join(Path::new(recipe).with_extension(""));
        let model = fit(&Config::load(&path)?, &run)?;
        let metrics = if model.profile().schema.task.is_classification() {
            let compare = args.test
                && matches!(
                    recipe,
                    "banknote/classifier.yaml" | "letters/classifier.yaml"
                );
            let calibration = compare.then(|| dir.join("calibration.csv"));
            let report = classification(&model, &run, &input, calibration.as_deref())?;
            if matches!(recipe, "letters/classifier.yaml" | "msnbc/next.yaml") {
                model.top_classes_csv(&input, &run.join("shortlist.csv"), 256, 3)?;
                if recipe == "msnbc/next.yaml" {
                    msnbc::compare(&dir.join("train.csv"), &input, &run, &report)?;
                } else {
                    println!(
                        "  Letters top 3: {}",
                        serde_json::to_string(&report.top_k_accuracy[2])?
                    );
                }
            }
            report.metrics
        } else if model.profile().schema.task == Task::Ranking {
            let report = model.ranking_report(&input, 256, RankingReport::DEFAULT_CUTOFFS)?;
            if let Some(web) = web {
                model.recommend_csv(&input, &run.join("ranked.csv"), 256, "visitor", "area", 10)?;
                web.compare(&run, &report)?;
            }
            fs::write(
                run.join("ranking.json"),
                serde_json::to_vec_pretty(&report)?,
            )?;
            report.metrics
        } else {
            model.evaluate(&input, 256)?
        };
        println!("{recipe}: {}", serde_json::to_string(&metrics)?);
        fs::write(
            run.join("scores.json"),
            serde_json::to_vec_pretty(&metrics)?,
        )?;
        model.predict_csv(&input, &run.join("predictions.csv"), 256)?;
        if !args.test {
            shuffles(recipe, &model, &input, &run, &metrics)?;
        }
        match recipe {
            "digits/classifier.yaml" => {
                let classifier =
                    model.neighbor_classifier(&dir.join("train.csv"), Default::default())?;
                let all = classifier.compare_csv(&input)?;
                let selective = classifier.with_search_below(0.95)?.compare_csv(&input)?;
                println!(
                    "  Correct ↑ · network {}, all votes {}, selective {} ({}/{} searched)",
                    all.network.correct,
                    all.blended.correct,
                    selective.blended.correct,
                    selective.searched,
                    selective.rows,
                );
                let report = serde_json::json!({
                    "model_content_sha256": model.content_sha256(),
                    "reference": "train.csv", "neighbors": 3, "weight": 0.5,
                    "all": all, "search_below": 0.95, "selective": selective,
                });
                fs::write(
                    run.join("neighbors.json"),
                    serde_json::to_vec_pretty(&report)?,
                )?;
            }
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
            "retail/ranking.yaml" | "retail/shoppers.yaml" => {
                model.recommend_csv(&input, &run.join("ranked.csv"), 128, "query", "item", 10)?;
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
        let elapsed = start.elapsed().as_secs_f64();
        let memory = tabrivet::ProcessMemory::capture();
        println!("  {elapsed:.2} s · {memory} (process so far)");
        let measurement = serde_json::json!({
            "recipe": recipe,
            "split": split,
            "elapsed_seconds": elapsed,
            "peak_rss_bytes": memory.peak_rss_bytes,
            "peak_rss_mib": memory.peak_rss_mib,
            "process_scope": args.only.as_deref().unwrap_or("all"),
        });
        fs::write(
            run.join("runtime.json"),
            serde_json::to_vec_pretty(&measurement)?,
        )?;
    }
    Ok(())
}
