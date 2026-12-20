//! Standalone figures for GitHub, mdBook and the offline comparison report.
//! Only fixed labels and finite numbers enter the SVG. Each panel shares one
//! linear scale with a visible zero; printed values don't depend on color.
use super::document;
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::Value;
use std::{fmt::Write, fs, path::Path};

mod airfoil;
mod atlas;
mod batch_speed;
mod buckets;
mod bundles;
mod buyer_bm25;
mod call_tables;
mod candidates;
mod class_session;
mod clicks;
mod compact;
mod confidence;
mod cross_validation;
mod csr_cosine;
mod csv_speed;
mod decay;
mod dense_filter;
mod dining;
mod diversity;
mod embedding_reuse;
mod energy;
mod ensemble;
mod ensemble_csv;
mod event_history;
mod folds;
mod group_costs;
mod history_speed;
mod hybrid;
mod hybrid_age;
mod hybrid_stock;
mod index;
mod intervals;
mod inverted_cosine;
mod lessons;
mod letter_neighbors;
mod links;
mod live_profiles;
mod member_grid;
mod motion;
mod neighbor_votes;
#[path = "../../../src/data/order.rs"]
mod order;
mod packing;
mod piecewise;
mod pools;
mod positive_cosine;
mod prefix_reports;
mod purchase_tables;
mod quartiles;
mod rank_ensemble;
mod rank_ids;
mod rank_inputs;
mod rank_map;
mod rank_pairs;
mod rank_projection;
mod rank_session;
mod rank_weighting;
mod reads;
mod related;
mod repeats;
mod report_speed;
mod requests;
mod rerank;
mod retail;
mod review;
mod robust;
mod row_groups;
mod row_projection;
mod scaling;
mod scans;
mod score_folds;
mod search_budget;
mod sections;
mod selected_history;
mod sentiment;
mod shared;
mod shared_categories;
mod shared_scratch;
mod shared_temperature;
mod shopper;
mod shoppers;
mod shuffles;
mod signals;
mod sparse_inputs;
mod story_build;
mod story_engines;
mod story_filter;
mod story_index;
mod story_search;
mod suffix;
mod sweep;
mod text_calls;
mod text_pair;
mod text_speed;
mod tiled_cosine;
mod time_folds;
mod timings;
mod topics;
mod votes;
mod web;
mod weighted;

const TASKS: [(&str, &str); 3] = [
    ("binary", "Iris · binary"),
    ("multiclass", "Iris · multiclass"),
    ("regression", "Bike Sharing · hourly rentals"),
];

struct Group {
    title: &'static str,
    bars: Vec<(&'static str, f64)>,
}

fn number(v: &Value) -> Result<f64> {
    v.as_f64().context("missing benchmark measurement")
}

fn list(value: &Value) -> Result<&[Value]> {
    Ok(value.as_array().context("missing study rows")?)
}

fn retail_names() -> Result<Vec<String>> {
    let mut names = Vec::new();
    for row in csv::Reader::from_path("examples/retail/catalog.csv")?.deserialize() {
        let (id, name): (usize, String) = row?;
        ensure!(id == names.len() && !name.is_empty(), "invalid catalog row");
        names.push(name);
    }
    ensure!(names.len() == 128, "expected the bundled Retail catalog");
    Ok(names)
}

pub(crate) fn grouped(n: u64) -> String {
    if n < 1000 {
        n.to_string()
    } else {
        format!("{},{:03}", grouped(n / 1000), n % 1000)
    }
}

fn generated(path: &str, content: &str, write: bool) -> Result<()> {
    if write {
        fs::write(path, content)?;
    } else {
        ensure!(
            fs::read_to_string(path).is_ok_and(|s| s == content),
            "stale or missing {path}: run cargo xtask charts --write"
        );
    }
    Ok(())
}

fn paired_costs(table: &mut String, cost: &Value, prefix: &str, operation: &str) -> Result<()> {
    let fields = [
        ("wall_ms", "Wall ms ↓", 2),
        ("operation_ms", operation, 2),
        ("peak_bytes", "Exit peak bytes ↓", 0),
        ("peak_mib", "Exit peak MiB ↓", 3),
        ("output_bytes", "Logical output bytes ↓", 1),
    ];
    paired_rows(table, cost, prefix, &fields)
}

fn paired_rows(
    table: &mut String,
    cost: &Value,
    prefix: &str,
    fields: &[(&str, &str, usize)],
) -> Result<()> {
    for &(key, label, digits) in fields {
        if key == "output_bytes" && cost.get(key).is_none() {
            continue;
        }
        let v = &cost[key];
        writeln!(
            table,
            "| {prefix}{label} | {:.digits$} | {:.digits$} | {:+.digits$} | {}/6 |",
            number(&v["previous"])?,
            number(&v["current"])?,
            number(&v["paired_delta"])?,
            v["wins"]
        )?;
    }
    Ok(())
}

fn panel(
    title: &str,
    subtitle: &str,
    higher: bool,
    digits: usize,
    groups: &[Group],
) -> Result<String> {
    scaled_panel(title, subtitle, higher, digits, groups, 0.)
}

fn scaled_panel(
    title: &str,
    subtitle: &str,
    higher: bool,
    digits: usize,
    groups: &[Group],
    max: f64,
) -> Result<String> {
    let direction = if higher {
        "↑ Higher is better"
    } else {
        "↓ Lower is better"
    };
    labeled_panel(title, subtitle, direction, digits, groups, max)
}

fn labeled_panel(
    title: &str,
    subtitle: &str,
    direction: &str,
    digits: usize,
    groups: &[Group],
    mut max: f64,
) -> Result<String> {
    let mut height = 87;
    let mut description = format!("{subtitle}. {direction}.");
    for group in groups {
        height += 39 + 26 * group.bars.len();
        write!(description, " {}", group.title)?;
        if !group.title.ends_with('?') {
            description.push(':');
        }
        for &(label, value) in &group.bars {
            ensure!(value.is_finite() && value >= 0., "invalid {title} value");
            max = max.max(value);
            write!(description, " {label} {value:.digits$}.")?;
        }
    }
    let mut svg = format!(
        r#"<svg xmlns="http://www.w3.org/2000/svg" class="tr-chart" width="420" height="{height}" viewBox="0 0 420 {height}" role="img">
<title>{title}</title>
<desc>{description}</desc>
<style>
.tr-chart {{ --paper:#f2f8f5; --ink:#163b3a; --dim:#446761; --rail:#d8e8e2; --rust:#087367; --trees:#b74919; }}
@media (prefers-color-scheme:dark) {{
  .tr-chart {{ --paper:#122d2f; --ink:#edf7f2; --dim:#b9d2cc; --rail:#2b4949; --rust:#8fdec5; --trees:#ffac78; }}
}}
</style>
<rect width="420" height="{height}" rx="15" fill="var(--paper)"/>
<g fill="var(--ink)" font-family="system-ui,sans-serif" font-size="16">
<text x="20" y="34" font-size="21" font-weight="700">{title}</text>
<text x="400" y="33" text-anchor="end" fill="var(--dim)" font-size="14" font-weight="600">{direction}</text>
<text x="20" y="58" fill="var(--dim)" font-size="15">{subtitle}</text>
"#
    );
    let mut y = 73;
    for group in groups {
        writeln!(svg, r#"<path d="M20 {y}H400" stroke="var(--rail)"/>"#)?;
        y += 24;
        writeln!(
            svg,
            r#"<text x="20" y="{y}" font-weight="650">{}</text>"#,
            group.title
        )?;
        for &(label, value) in &group.bars {
            y += 26;
            let paint = match label {
                "Solo"
                    if matches!(
                        subtitle,
                        "Reusable heap capacity · one caller" | "One process · setup and both APIs"
                    ) =>
                {
                    "dim"
                }
                "Scaled" if group.bars[0].0 == "Solo" => "trees",
                "Stay" if subtitle == "MSNBC validation · compared with Solo" => "rust",
                "Switch" if subtitle == "MSNBC validation · compared with Solo" => "trees",
                "Fit" if subtitle.starts_with("History index ·") => "dim",
                "Clone" if subtitle.starts_with("History index ·") => "trees",
                "Collect" if subtitle.starts_with("Purchase CSV ·") => "trees",
                "Lists" if group.bars.last().is_some_and(|b| b.0 == "CSR") => "trees",
                "Expanding" => "trees",
                "Exit" | "Wall" if subtitle.starts_with("Rescore ·") => "trees",
                "Last value" => "dim",
                "Stream" if subtitle.starts_with("Purchase CSV ·") => "rust",
                "Prior" if subtitle.starts_with("News ·") => "dim",
                "Member 1" if group.bars[0].0 == "Mean" => "trees",
                "ReLU 32" if subtitle.starts_with("News ·") || subtitle.contains(" · scale 0–") => {
                    "dim"
                }
                "Original" | "Full" | "Row reuse" | "Rebuild" | "Fused" | "+ 1" | "Scratch" => {
                    "trees"
                }
                "TF-IDF" if group.bars.last().is_some_and(|bar| bar.0 == "BM25") => "trees",
                "Shortcut" | "Exclude" | "Rows" | "Whole" => "trees",
                "Tantivy" => "trees",
                "bm25" => "dim",
                "Separate" if group.bars[0].0 == "Single" => "dim",
                "After" if group.bars.last().is_some_and(|bar| bar.0 == "Within") => "trees",
                "Separate" | "Inputs" | "Single" | "All rows" | "Float32" | "Owned" | "Batch" => {
                    "trees"
                }
                "Batch · 1" | "Network" | "Prior CLI" | "Save once" => "dim",
                "Votes" | "History" if group.bars[0].0 == "Votes" && group.bars.len() == 7 => "dim",
                "History" if group.bars[0].0 == "Network" && group.title == "37,053 visitors" => {
                    "trees"
                }
                "Stay" | "Switch" if title == "Lost hits" => "trees",
                "Both" => "rust",
                "Count" if group.bars[0].0 == "Count" => "trees",
                "Votes" | "Scale" if group.bars[0].0 == "Count" => "dim",
                "Raw" if title == "RMSE (dB)" => "trees",
                "Raw" if group.bars.last().is_some_and(|bar| bar.0 == "Scaled") => "trees",
                "Seed 42" if group.bars.last().is_some_and(|b| b.0 == "Mean") => "trees",
                "Seed 42" if subtitle == "RankNet and XGBoost · scale 0–1" => "dim",
                "Seed 7" | "Seed 123" if group.bars.last().is_some_and(|b| b.0 == "Mean") => "dim",
                "Scalar" if group.bars[0].0 == "Scalar" => "trees",
                "Pad 5" | "Pad 9" => "dim",
                "Direct" if matches!(group.bars[0].0, "Before" | "Snapshot") => "rust",
                "Snapshot"
                    if group
                        .bars
                        .last()
                        .is_some_and(|b| matches!(b.0, "Direct" | "Events")) =>
                {
                    "trees"
                }
                _ if group.bars[0].0 == "Original" => "dim",
                "XGBoost" | "Popularity" | "Repeats" | "Text cosine" | "+ 6 pairs" | "Last one"
                | "Last two" | "Before" | "Dense" | "Text" | "CSV" | "Matrices" => "trees",
                "Stream" | "All 128" | "Direct" | "50 links" | "Buyers" | "Matched"
                | "1 thread" | "Co-visits" | "32 rows" | "No text" => "dim",
                "Confidence" | "1 row" | "Base" | "Serial" | "3,010 rows" => "trees",
                "Parallel" | "Base net" | "MSE" | "Standard" | "CSR · 1" => "dim",
                "Swap" if group.bars[0].0 == "Uniform" => "dim",
                "Old robust" | "General 1" | "General 2" => "trees",
                "Fold mean" if group.bars[0].0 == "Pooled" => "trees",
                "Windows" if group.bars.last().is_some_and(|bar| bar.0 == "People") => "trees",
                "Mean of F1s" | "CSV column" | "Report only" | "Margin 0.01" => "trees",
                "Restart" | "One run" | "Fresh" | "4 trials"
                    if subtitle.starts_with("Restaurants ·") =>
                {
                    "trees"
                }
                "Cosine" if group.title.starts_with("Retail · ") => "trees",
                _ => "rust",
            };
            let width = if max == 0. { 0. } else { value / max * 210. };
            writeln!(
                svg,
                r#"<g transform="translate(20 {y})">
<text fill="var(--dim)">{label}</text>
<rect x="99" y="-12" width="210" height="12" rx="3" fill="var(--rail)"/>
<rect x="99" y="-12" width="{width:.2}" height="12" rx="3" fill="var(--{paint})"/>
<text x="380" text-anchor="end" font-family="ui-monospace,monospace" font-weight="700">{value:.digits$}</text>
</g>"#
            )?;
        }
        y += 15;
    }
    svg.push_str("</g>\n</svg>\n");
    Ok(svg)
}

/// The same three-seed summary drives both the bars and the numeric table.
pub(super) fn scores(
    pairs: &[Value],
    task: &str,
    split: &str,
    model: &str,
    metric: &str,
) -> Result<[f64; 3]> {
    let mut values = [0.; 3];
    let mut selected = pairs.iter().filter(|p| p["task"] == task);
    for value in &mut values {
        let pair = selected.next().context("expected three seeds")?;
        *value = pair[split][model][metric]
            .as_f64()
            .with_context(|| format!("missing {task} {split} {model} {metric}"))?;
    }
    ensure!(selected.next().is_none(), "expected three seeds");
    values.sort_unstable_by(f64::total_cmp);
    Ok(values)
}

pub(super) fn quality(
    pairs: &[Value],
    split: &str,
    archived: bool,
) -> Result<Vec<(&'static str, String)>> {
    let label = if split == "test" {
        "Held-out test"
    } else {
        "Validation"
    };
    let source = if archived { " · XGBoost archived" } else { "" };
    let mut figures = Vec::new();
    for (name, title, units, digits, entries) in [
        (
            "bike",
            "Bike Sharing",
            "rentals per hour",
            2,
            [
                ("regression", "rmse", "RMSE · larger misses weigh more"),
                ("regression", "mae", "MAE · average absolute miss"),
            ],
        ),
        (
            "iris",
            "Iris",
            "log loss",
            4,
            [
                ("binary", "log_loss", "Binary · is it virginica?"),
                ("multiclass", "log_loss", "Multiclass · which species?"),
            ],
        ),
    ] {
        let mut groups = vec![];
        for (task, metric, title) in entries {
            if !pairs.iter().any(|p| p["task"] == task) {
                continue;
            }
            let mut bars = vec![];
            for model in ["TabRivet", "XGBoost"] {
                bars.push((model, scores(pairs, task, split, model, metric)?[1]));
            }
            groups.push(Group { title, bars });
        }
        if !groups.is_empty() {
            let subtitle = format!("{label} · {units}{source}");
            figures.push((name, panel(title, &subtitle, false, digits, &groups)?));
        }
    }
    Ok(figures)
}

/// Don't present a median based on a subset of the three seeds.
pub(super) fn fit_ram(fits: &[super::report::Fit]) -> Result<Option<String>> {
    let mut groups = Vec::new();
    for (task, title) in TASKS {
        let mut bars = Vec::new();
        for model in ["TabRivet", "XGBoost"] {
            let mut peaks = Vec::new();
            for fit in fits.iter().filter(|f| f.task == task && f.model == model) {
                let Some(bytes) = fit.peak_rss_bytes else {
                    return Ok(None);
                };
                ensure!(bytes > 0, "invalid peak RSS for {task} {model}");
                peaks.push(bytes);
            }
            if !peaks.is_empty() {
                ensure!(peaks.len() == 3, "expected three fits for {task} {model}");
                peaks.sort_unstable();
                bars.push((model, peaks[1] as f64 / 1_048_576.));
            }
        }
        if !bars.is_empty() {
            groups.push(Group { title, bars });
        }
    }
    ensure!(!groups.is_empty(), "missing training measurements");
    panel(
        "Training RAM",
        "Peak RSS · MiB per fit · median of 3",
        false,
        2,
        &groups,
    )
    .map(Some)
}

#[derive(Deserialize)]
struct Timing {
    task: String,
    batch: u32,
    model: String,
    p99_us: f64,
    rows_per_second: f64,
    peak_rss_bytes: u64,
}

#[derive(Deserialize)]
struct Replay {
    rows: u32,
    threads: u32,
    wall_seconds: f64,
    peak_rss_bytes: u64,
    train_sha256: String,
}

/// Recommendation studies choose inputs by mean validation loss
/// and deploy the first seed of that trial, not its luckiest seed.
fn verify_trials<const N: usize>(search: &Value, omissions: [Value; N]) -> Result<()> {
    let trials = search["leaderboard"]
        .as_array()
        .context("missing feature study")?;
    ensure!(trials.len() == omissions.len(), "expected {N} feature sets");
    let number = |v: &Value| v.as_f64().context("missing validation loss");
    let mut previous = 0.;
    for (trial, omitted) in trials.iter().zip(omissions) {
        let runs = trial["runs"].as_array().context("missing paired fits")?;
        ensure!(
            runs.len() == 3
                && trial["drop_features"] == omitted
                && trial["training"] == trials[0]["training"]
                && trial["model"] == trials[0]["model"],
            "feature study changed settings"
        );
        let mut scores = Vec::new();
        for (run, seed) in runs.iter().zip([42, 7, 123]) {
            let loss = number(&run["score"])?;
            ensure!(
                run["seed"] == seed
                    && loss >= 0.
                    && (search["metric"] != "1 - ndcg_at_10" || loss <= 1.),
                "invalid study seed or score"
            );
            scores.push(loss);
        }
        let mean = scores.iter().sum::<f64>() / 3.;
        let variance = scores.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / 3.;
        ensure!(
            mean >= previous
                && (mean - number(&trial["mean_score"])?).abs() < 1e-12
                && (variance.sqrt() - number(&trial["stddev"])?).abs() < 1e-12,
            "validation summary disagrees with individual fits"
        );
        previous = mean;
    }
    Ok(())
}

fn check_peak(record: &Value) -> Result<()> {
    let bytes = record["peak_rss_bytes"]
        .as_u64()
        .context("missing peak RSS")?;
    let mib = record["peak_rss_mib"]
        .as_f64()
        .context("missing peak MiB")?;
    check_mib(bytes, mib)
}

fn check_mib(bytes: u64, mib: f64) -> Result<()> {
    ensure!(
        bytes > 0 && mib == (bytes as f64 * 100. / 1_048_576.).round_ties_even() / 100.,
        "inconsistent peak RAM"
    );
    Ok(())
}

#[derive(Deserialize)]
struct Shortlist {
    k: u64,
    returned: u64,
    hits: u64,
    groups_with_hit: u64,
    hit_rate: f64,
    precision: f64,
    recall: f64,
    mrr: f64,
    ndcg: f64,
}

pub(super) fn check_peer_rule(report: &Value, visitors: u64) -> Result<()> {
    web::check_method("peer_vote", report, visitors)?;
    Ok(())
}

pub(crate) fn published(write: bool) -> Result<()> {
    let data = Path::new("benchmarks/results");
    let manifest: Value = document(data.join("native-quality-2026-12-14.json"))?;
    let pairs = manifest["pairs"]
        .as_array()
        .context("missing paired scores")?;
    ensure!(
        manifest["archived_xgboost"] == false
            && manifest["tabrivet_trainer"] == "rust"
            && manifest["xgboost"] == "3.4.1"
            && manifest["quality_only"] == true
            && pairs.len() == 9,
        "expected the native paired benchmark"
    );
    for (task, seeds) in super::fixtures::CASES {
        for seed in seeds {
            ensure!(
                pairs.iter().any(|p| p["task"] == task && p["seed"] == seed),
                "missing {task} seed {seed} in published comparison"
            );
        }
    }
    let mut figures = quality(pairs, "test", false)?;
    reads::table(data, write)?;
    figures.extend(atlas::figures(data, write)?);
    figures.extend(airfoil::figures(data, write)?);
    figures.extend(piecewise::figures(data, write)?);
    figures.extend(ensemble::figures(data, write)?);
    figures.extend(shared::figures(data, write)?);
    figures.extend(shared_temperature::figures(data, write)?);
    figures.extend(shared_scratch::figures(data, write)?);
    figures.extend(shared_categories::figures(data, write)?);
    figures.extend(member_grid::figures(data, write)?);
    figures.extend(batch_speed::figures(data, write)?);
    figures.extend(ensemble_csv::figures(data, write)?);
    figures.extend(weighted::figures(data, write)?);
    figures.extend(topics::figures(data, write)?);
    figures.extend(sentiment::figures(data, write)?);
    figures.extend(text_speed::figures(data, write)?);
    figures.extend(text_calls::figures(data, write)?);
    figures.extend(text_pair::figures(data, write)?);
    figures.extend(story_search::figures(data, write)?);
    figures.extend(story_engines::figures(data, write)?);
    figures.extend(story_index::figures(data, write)?);
    figures.extend(story_build::figures(data, write)?);
    figures.extend(story_filter::figures(data, write)?);
    figures.extend(bundles::figures(data, write)?);
    figures.extend(signals::figures(data, write)?);
    let (forecast, boundaries, backtest) = super::paired::time_folds::published()?;
    figures.extend(time_folds::figures(
        &forecast, boundaries, &backtest, write,
    )?);
    let baseline = super::paired::folds::cv::out_of_fold::published()?;
    figures.extend(score_folds::figures(&baseline, &backtest, write)?);
    figures.extend(folds::figures(&baseline.study, write)?);
    figures.extend(cross_validation::figures(&baseline.cv, write)?);
    let equal = super::paired::folds::cv::equal::verified(data, &baseline.cv, &baseline.study)?;
    figures.extend(cross_validation::equal_groups(&equal, write)?);
    figures.extend(cross_validation::exports::figures(
        &baseline.exports,
        write,
    )?);
    let stopping = super::paired::folds::cv::min_delta::published(&baseline)?;
    figures.extend(cross_validation::stopping::figures(&stopping, write)?);
    let replay = super::stopping_replay::verify(data)?;
    figures.extend(cross_validation::stopping::replay(&replay, write)?);
    figures.extend(search_budget::figures(
        &super::search_budget::verify(data)?,
        write,
    )?);
    figures.extend(search_budget::recovery(
        &super::search_budget::recovery::verify(data)?,
        write,
    )?);
    figures.extend(search_budget::extension(
        &super::search_budget::extension::verify(data)?,
        write,
    )?);
    figures.extend(group_costs::figures(data, write)?);
    figures.extend(report_speed::figures(data, write)?);
    figures.extend(csv_speed::figures(data, write)?);
    figures.extend(review::figures(data, write)?);
    figures.extend(robust::figures(data, write)?);
    figures.extend(scaling::figures(data, write)?);
    figures.extend(quartiles::figures(data, write)?);
    figures.extend(retail::figures(data)?);
    figures.extend(buckets::figures(data, write)?);
    figures.extend(clicks::figures(data)?);
    figures.extend(sections::figures(data, write)?);
    figures.extend(suffix::figures(data, write)?);
    figures.extend(row_groups::figures(data, write)?);
    figures.extend(packing::figures(data, write)?);
    figures.extend(rank_pairs::figures(data, write)?);
    figures.extend(rank_weighting::figures(data, write)?);
    figures.extend(rank_ensemble::figures(data, write)?);
    figures.extend(rank_map::figures(data, write)?);
    figures.extend(rank_ids::figures(data, write)?);
    figures.extend(rank_session::figures(data, write)?);
    figures.extend(rank_projection::figures(data, write)?);
    figures.extend(rank_inputs::figures(data, write)?);
    figures.extend(row_projection::figures(data, write)?);
    figures.extend(dining::figures(data, write)?);
    figures.extend(shoppers::figures(data, write)?);
    figures.extend(sparse_inputs::figures(data, write)?);
    figures.extend(embedding_reuse::figures(data, write)?);
    figures.extend(letter_neighbors::figures(data, write)?);
    figures.extend(neighbor_votes::figures(data, write)?);
    figures.extend(compact::figures(data, write)?);
    figures.extend(confidence::figures(data, write)?);
    figures.extend(shuffles::figures(data, write)?);
    figures.extend(web::figures(data, write)?);
    figures.extend(votes::figures(data, write)?);
    figures.extend(links::figures(data, write)?);
    figures.extend(sweep::figures(data, write)?);
    figures.extend(repeats::figures(data, write)?);
    figures.extend(decay::figures(data, write)?);
    figures.extend(hybrid_age::figures(data, write)?);
    figures.extend(buyer_bm25::figures(data, write)?);
    figures.extend(hybrid_stock::figures(data, write)?);
    figures.extend(dense_filter::figures(data, write)?);
    figures.extend(csr_cosine::figures(data, write)?);
    figures.extend(inverted_cosine::figures(data, write)?);
    figures.extend(live_profiles::figures(data, write)?);
    figures.extend(prefix_reports::figures(data, write)?);
    figures.extend(history_speed::figures(data, write)?);
    figures.extend(selected_history::figures(data, write)?);
    figures.extend(pools::figures(data, write)?);
    figures.extend(diversity::figures(data, write)?);
    figures.extend(lessons::figures(data, write)?);
    figures.extend(timings::figures(data)?);
    figures.extend(candidates::figures(data, write)?);
    // Both sides of the buffer-reuse comparison must describe the exact
    // seeds and validation-selected models in the quality archive.
    for revision in ["75510fc", "5199d9a"] {
        let fits = csv::Reader::from_path(data.join(format!("native-fit-ram-{revision}.csv")))?
            .deserialize()
            .collect::<csv::Result<Vec<super::report::Fit>>>()?;
        ensure!(
            fits.len() == 2 * pairs.len(),
            "unexpected fit count at {revision}"
        );
        for pair in pairs {
            for model in ["TabRivet", "XGBoost"] {
                ensure!(
                    fits.iter().any(|f| f.model == model
                        && pair["task"] == f.task
                        && pair["seed"] == f.seed
                        && pair[model] == f.selected_round_or_epoch
                        && f.peak_rss_bytes.is_some_and(|n| n > 0)),
                    "missing or mismatched {model} training RAM at {revision}: {} seed {}",
                    pair["task"],
                    pair["seed"]
                );
            }
        }
        if revision == "5199d9a" {
            figures.push(("fit-ram", fit_ram(&fits)?.context("missing training RAM")?));
        }
    }
    let times = csv::Reader::from_path(data.join(format!("{}-summary.csv", super::ARCHIVE)))?
        .deserialize()
        .collect::<csv::Result<Vec<Timing>>>()?;
    let grouped = |batch, measure: fn(&Timing) -> f64| -> Result<Vec<Group>> {
        let mut groups = vec![];
        for (task, title) in TASKS {
            let mut bars = vec![];
            for model in ["TabRivet", "XGBoost"] {
                let row = times
                    .iter()
                    .find(|r| r.task == task && r.model == model && r.batch == batch)
                    .with_context(|| format!("missing {model} {task} batch {batch}"))?;
                bars.push((model, measure(row)));
            }
            groups.push(Group { title, bars });
        }
        Ok(groups)
    };
    figures.push((
        "latency",
        panel(
            "Warm p99 latency",
            "1 row per call · microseconds",
            false,
            3,
            &grouped(1, |r| r.p99_us)?,
        )?,
    ));
    figures.push((
        "throughput",
        panel(
            "Batch throughput",
            "512 rows per call · million rows/s",
            true,
            3,
            &grouped(512, |r| r.rows_per_second / 1e6)?,
        )?,
    ));
    figures.push((
        "inference-ram",
        panel(
            "Inference RAM",
            "1 row per call · peak RSS · MiB · median of 9",
            false,
            2,
            &grouped(1, |r| r.peak_rss_bytes as f64 / 1_048_576.)?,
        )?,
    ));
    let runs = csv::Reader::from_path(data.join("native-replay.csv"))?
        .deserialize()
        .collect::<csv::Result<Vec<Replay>>>()?;
    figures.extend(scans::figures(data, &runs)?);
    scans::category_times(data, write)?;
    for (name, title, unit, rate) in [
        (
            "training",
            "Training rate",
            "Million rows/s · whole process",
            true,
        ),
        (
            "memory",
            "Peak memory",
            "Resident memory · MiB per process",
            false,
        ),
    ] {
        let mut groups = vec![];
        for (threads, title) in [(1, "One CPU thread"), (4, "Four CPU threads")] {
            let mut bars = vec![];
            for (rows, label) in [
                (1_000_000, "1M rows"),
                (10_000_000, "10M rows"),
                (100_000_000, "100M rows"),
            ] {
                if threads == 1 && rows > 1_000_000 {
                    continue;
                }
                let run = runs
                    .iter()
                    .find(|r| r.threads == threads && r.rows == rows)
                    .with_context(|| format!("missing {rows}-row replay with {threads} threads"))?;
                let value = if rate {
                    f64::from(run.rows) / run.wall_seconds / 1e6
                } else {
                    run.peak_rss_bytes as f64 / 1_048_576.
                };
                bars.push((label, value));
            }
            groups.push(Group { title, bars });
        }
        figures.push((name, panel(title, unit, rate, 2, &groups)?));
    }
    for (name, svg) in &figures {
        let file = format!("docs/assets/benchmark-{name}.svg");
        generated(&file, svg, write)?;
    }
    println!(
        "{} {} benchmark figures.",
        if write { "Wrote" } else { "Checked" },
        figures.len()
    );
    Ok(())
}
