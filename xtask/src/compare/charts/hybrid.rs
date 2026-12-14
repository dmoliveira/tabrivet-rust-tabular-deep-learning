//! Validate the two sources, hybrid, matched-length controls and ranking
//! results before rendering or publishing the study.
use super::{
    Group,
    candidates::{count, matrix},
    labeled_panel, panel, related, scaled_panel,
};
use crate::candidates::Study;
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::Value;
use std::{fs::File, path::Path};

#[derive(Deserialize)]
struct Evidence {
    revision: String,
    threads: usize,
    studies: [Study; 2],
    compact_rerank: Value,
}

const METHODS: [(&str, &str); 3] = [("text", "Text"), ("buyers", "Buyers"), ("hybrid", "Hybrid")];

fn number(v: &Value) -> Result<f64> {
    v.as_f64().context("missing hybrid measurement")
}

fn group(title: &'static str) -> Group {
    Group {
        title,
        bars: vec![],
    }
}

pub(super) struct Window {
    pub items: u64,
    pub shoppers: u64,
    pub buyers: u64,
    pub purchases: u64,
}

impl Window {
    pub fn check(&self, quality: &Value, cutoffs: &[u64]) -> Result<()> {
        let r = &quality["ranking"];
        related::ranking(r, self.shoppers, self.buyers, self.purchases, cutoffs)?;
        let exposure = quality["exposure"].as_array().context("missing exposure")?;
        ensure!(
            quality["catalog_size"] == self.items && exposure.len() == cutoffs.len(),
            "wrong catalog or cutoffs"
        );
        let mut previous = (0, 0, 0, 0);
        for (i, (row, &k)) in exposure.iter().zip(cutoffs).enumerate() {
            let scores = &r["at_k"][i];
            let distinct = count(&row["distinct_items"])?;
            let short = count(&row["lists_shorter_than_k"])?;
            let rows = count(&row["returned"])?;
            let hits = count(&scores["hits"])?;
            let (old_distinct, old_short, old_rows, old_hits) = previous;
            ensure!(
                row["k"] == k
                    && (old_short..=self.shoppers).contains(&short)
                    && ((self.shoppers - short) * k..=self.shoppers * k - short).contains(&rows)
                    && count(&scores["returned"])? <= rows
                    && rows >= old_rows
                    && (old_distinct..=self.items.min(rows)).contains(&distinct)
                    && distinct - old_distinct <= rows - old_rows
                    && hits >= old_hits
                    && row["catalog_coverage"] == distinct as f64 / self.items as f64,
                "inconsistent exposure at {k}"
            );
            previous = (distinct, short, rows, hits);
        }
        ensure!(
            r["rows"] == previous.2,
            "pool size differs from reported rows"
        );
        Ok(())
    }
}

fn verify_pool(source: &Value, k: usize, pool: &Value, matched: bool) -> Result<()> {
    let a = &source["ranking"]["at_k"][k];
    let b = &pool["ranking"]["at_k"][k];
    if matched {
        ensure!(
            ["returned", "lists_shorter_than_k"]
                .iter()
                .all(|&key| source["exposure"][k][key] == pool["exposure"][k][key])
                && a["returned"] == b["returned"],
            "control did not match the reference lengths"
        );
    } else {
        ensure!(
            ["hits", "groups_with_hit", "returned", "recall"]
                .iter()
                .all(|&key| a[key]
                    .as_f64()
                    .zip(b[key].as_f64())
                    .is_some_and(|(x, y)| x <= y)),
            "truncated rankings exceed the available pool"
        );
    }
    Ok(())
}

pub(super) fn figures(
    data: &Path,
    sources: [&Study; 2],
    write: bool,
) -> Result<Vec<(&'static str, String)>> {
    let run: Evidence = serde_json::from_reader(File::open(data.join("native-hybrid.json"))?)?;
    let read = |name: &str| -> Result<Value> {
        Ok(serde_json::from_reader(File::open(data.join(name))?)?)
    };
    let graphs = read("native-related.json")?;
    let windows = read("native-window.json")?;
    let model = read("native-retail-604eb12.json")?;
    let rerank = read("native-rerank-speed.json")?;
    ensure!(
        run.revision == "a3f7e7e"
            && run.threads == 1
            && run.studies[0].worker_sha256 == run.studies[1].worker_sha256
            && run.studies[0].worker_sha256.len() == 64,
        "unexpected hybrid worker"
    );
    let mut recall = [vec![], vec![]];
    let mut controls = vec![];
    let mut times = vec![];
    let mut peaks = vec![];
    let mut coverage = vec![];
    let mut hit_rates = vec![];
    let mut ordering = [group("Before RankNet"), group("After RankNet")];
    for (i, (study, text)) in run.studies.iter().zip(sources).enumerate() {
        let catalog = ["128 products", "2,877 products"][i];
        let items = count(&text.results[0].report["history"]["columns"])?;
        ensure!(
            study.catalog_sha256 == text.catalog_sha256
                && study.events_sha256 == text.events_sha256
                && study.results.len() == 3,
            "hybrid catalog inputs changed"
        );
        for (j, result) in study.results.iter().enumerate() {
            let r = &result.report;
            let day = [121, 182, 243][j];
            let outcomes = &r["outcomes"];
            let hybrid = &outcomes["hybrid"];
            let shoppers = count(&r["history"]["rows"])?;
            let purchases = count(&r["labels"]["nonzero"])?;
            let skipped = count(&hybrid["quality"]["ranking"]["skipped_zero_gain"])?;
            let buyers = shoppers
                .checked_sub(skipped)
                .context("invalid skipped shoppers")?;
            let window = Window {
                items,
                shoppers,
                buyers,
                purchases,
            };
            matrix(&r["history"], shoppers, items)?;
            matrix(&r["labels"], shoppers, items)?;
            ensure!(
                r["start"] == day
                    && r["end"] == day + 61
                    && r["links"] == 10
                    && r["pool"] == 50
                    && r["constant"] == 60
                    && r["window_sha256"].as_str().is_some_and(|s| s.len() == 64),
                "wrong hybrid settings"
            );
            let mut panel = group(["April–May", "June–July", "August–September"][j]);
            let medians = result.published_medians()?;
            ensure!(medians.len() == 3, "expected three retrieval methods");
            for ((key, name), m) in METHODS.into_iter().zip(&medians) {
                let outcome = &outcomes[key];
                let q = &outcome["quality"];
                window.check(q, &[10, 50])?;
                ensure!(
                    m.method == key
                        && outcome["ranked"].is_null()
                        && outcome["candidates_sha256"]
                            .as_str()
                            .is_some_and(|s| s.len() == 64),
                    "invalid retrieval trial"
                );
                if key != "hybrid" {
                    ensure!(
                        hybrid["inputs"][key] == outcome["candidates_sha256"],
                        "changed source"
                    );
                    let c = &r["controls"][key];
                    window.check(c, &[10, 50])?;
                    for index in 0..2 {
                        verify_pool(c, index, q, true)?;
                        verify_pool(c, index, &hybrid["quality"], false)?;
                    }
                }
                panel
                    .bars
                    .push((name, 100. * number(&q["ranking"]["at_k"][1]["recall"])?));
            }
            recall[i].push(panel);
            if j != 2 {
                continue;
            }
            let graph = &graphs["studies"][i]["results"][0]["report"];
            let baseline = &text.results[1].report["validation"];
            let text_scores = &outcomes["text"]["quality"]["ranking"]["at_k"][1];
            ensure!(
                r["window_sha256"] == windows["study"]["results"][i]["report"]["sha256"]
                    && r["history"] == graph["history"]
                    && outcomes["buyers"]["candidates_sha256"] == graph["candidates_sha256"]
                    && outcomes["buyers"]["quality"]["ranking"] == graph["validation"]
                    && outcomes["text"]["candidates_sha256"] == baseline["shortlist_sha256"]
                    && text_scores["recall"] == baseline["recall"]
                    && text_scores["hits"] == baseline["purchases_found"],
                "changed August baselines"
            );
            let mut lengths = group(catalog);
            for (label, q) in [
                ("Text", &outcomes["text"]["quality"]),
                ("Matched", &r["controls"]["text"]),
                ("Hybrid", &hybrid["quality"]),
            ] {
                lengths
                    .bars
                    .push((label, 100. * number(&q["ranking"]["at_k"][1]["recall"])?));
            }
            controls.push(lengths);
            let mut time = group(catalog);
            let mut peak = group(catalog);
            let mut products = group(catalog);
            let mut people = group(catalog);
            for ((key, name), m) in METHODS.into_iter().zip(medians) {
                let before = &outcomes[key]["quality"];
                products.bars.push((
                    name,
                    100. * number(&before["exposure"][0]["catalog_coverage"])?,
                ));
                people.bars.push((
                    name,
                    100. * number(&before["ranking"]["at_k"][0]["hit_rate"])?,
                ));
                time.bars.push((name, 1000. * m.step_seconds));
                peak.bars.push((
                    name,
                    m.peak_bytes.context("missing exit RAM")? as f64 / 1_048_576.,
                ));
                if i == 0 {
                    let rank = &run.compact_rerank[key];
                    let after = &rank["quality"];
                    window.check(after, &[10])?;
                    let scores = &after["ranking"]["at_k"][0];
                    ensure!(
                        rank["model_content_sha256"] == model["content_sha256"]
                            && after["exposure"][0]["returned"]
                                == before["exposure"][0]["returned"]
                            && count(&scores["hits"])?
                                <= count(&before["ranking"]["at_k"][1]["hits"])?,
                        "changed ranker or impossible shortlist"
                    );
                    ordering[0]
                        .bars
                        .push((name, number(&before["ranking"]["ndcg_at_10"])?));
                    ordering[1].bars.push((name, number(&scores["ndcg"])?));
                }
            }
            times.push(time);
            peaks.push(peak);
            coverage.push(products);
            hit_rates.push(people);
        }
    }
    ensure!(
        run.compact_rerank["buyers"]["quality"]["ranking"]
            == graphs["compact_rerank"][0]["ranking"]["validation"]
            && run.compact_rerank["text"]["quality"]["ranking"]
                == rerank["study"]["results"][1]["report"]["validation"],
        "different RankNet results for earlier pools"
    );
    let mut figures = vec![
        (
            "hybrid-compact",
            scaled_panel(
                "Recall@50",
                "128 products · mean share found (%)",
                true,
                2,
                &recall[0],
                100.,
            )?,
        ),
        (
            "hybrid-expanded",
            scaled_panel(
                "Recall@50",
                "2,877 products · mean share found (%)",
                true,
                2,
                &recall[1],
                100.,
            )?,
        ),
        (
            "hybrid-matched",
            scaled_panel(
                "Recall@50",
                "Validation · match text list lengths (%)",
                true,
                2,
                &controls,
                100.,
            )?,
        ),
        (
            "hybrid-rank",
            scaled_panel(
                "NDCG@10",
                "Validation · 128 products · ten slots",
                true,
                4,
                &ordering,
                1.,
            )?,
        ),
        (
            "hybrid-coverage",
            labeled_panel(
                "Coverage@10",
                "Validation · products shown at least once (%)",
                "↑ Wider exposure",
                2,
                &coverage,
                100.,
            )?,
        ),
        (
            "hybrid-hits",
            scaled_panel(
                "Hit rate@10",
                "Validation · buyers with at least one hit (%)",
                true,
                2,
                &hit_rates,
                100.,
            )?,
        ),
        (
            "hybrid-time",
            panel(
                "Retrieval time",
                "Validation · ms · median of 3",
                false,
                2,
                &times,
            )?,
        ),
        (
            "hybrid-ram",
            panel(
                "Peak RAM",
                "Validation · process MiB · median of 3",
                false,
                2,
                &peaks,
            )?,
        ),
    ];
    figures.extend(super::index::figures(data, &run.studies, sources, &graphs)?);
    figures.extend(super::requests::figures(data, &run.studies, write)?);
    Ok(figures)
}
