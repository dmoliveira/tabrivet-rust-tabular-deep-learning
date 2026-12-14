//! Verify selection, paired hidden ranks and equal-size retail pools before
//! exporting the score charts, interactive counts and timing tables.
use super::{
    Group, Shortlist, candidates::count, check_peak, generated, related, scaled_panel,
    verify_trials, web,
};
use crate::compare::{
    digest, read_json,
    shuffles::Focus,
    valid_hash,
    votes::{Ranks, WEB, archived, summarize},
};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{fmt::Write, path::Path};

fn number(value: &Value) -> Result<f64> {
    value.as_f64().context("missing vote measurement")
}

fn selection(data: &Value, prior: &Value, write: bool) -> Result<()> {
    let dir = Path::new("examples/msweb");
    let search = &data["selection"]["result"];
    let control = &data["position_control"]["result"];
    let original = &prior["validation_search"]["result"]["leaderboard"][0];
    for split in ["train", "validation"] {
        ensure!(
            ["groups", "rows"]
                .iter()
                .all(|&key| search["inputs"][split][key] == prior[split][key]),
            "different {split} example counts"
        );
    }
    ensure!(
        data["recipe_sha256"] == digest(&dir.join("votes.yaml"))?
            && data["grid_sha256"] == digest(&dir.join("vote-grid.yaml"))?
            && data["threads"] == 1
            && data["batch_size"] == 256
            && search["inputs"] == control["inputs"]
            && search["inputs"]["validation"]["sha256"] == data["validation"]["sha256"]
            && search["inputs"]["train"]["sha256"]
                == "a667f9ebd89a1c379fbdf6dc00a4260c8281e3f418ea00b019b476f0005f24ed",
        "unmatched vote study inputs"
    );
    for key in ["selection", "position_control"] {
        let job = &data[key];
        check_peak(&job["result"])?;
        ensure!(
            job["result"]["metric"] == "1 - ndcg_at_10"
                && number(&job["wall_seconds"])? > 0.
                && count(&job["peak_rss_bytes"])? >= count(&job["result"]["peak_rss_bytes"])?,
            "invalid {key} job"
        );
    }
    verify_trials(
        search,
        [json!(["mean_confidence"]), json!([]), json!(["peer_vote"])],
    )?;
    verify_trials(control, [json!([])])?;
    let board = &search["leaderboard"];
    let fixed = &control["leaderboard"][0];
    ensure!(
        board[2]["runs"] == original["runs"]
            && board[0]["runs"][0]["content_sha256"]
                == "2aa663717996387a098dee4f2a2fa1e25df667f80f142dcd5d2473b89a96fbaf"
            && (1.
                - number(&board[0]["runs"][0]["score"])?
                - number(&data["validation"]["ranknet"]["ranking"]["ndcg_at_10"])?)
            .abs()
                < 1e-12,
        "unexpected Web control or deployed model"
    );
    let mut table = String::from(
        "| RankNet inputs | Seed 42 | Seed 7 | Seed 123 | Mean ↑ |\n| --- | ---: | ---: | ---: | ---: |\n",
    );
    let base = [
        "log_visitors",
        "seen_count",
        "text",
        "cosine",
        "mean_confidence",
        "max_confidence",
        "log_lift",
        "log_shared",
    ];
    let mut nine = base.to_vec();
    nine.push("peer_vote");
    let mut selected = nine.clone();
    selected.remove(4);
    let mut reordered = selected.clone();
    reordered[7] = "mean_confidence";
    for (name, trial, names) in [
        ("Original eight", &board[2], &base[..]),
        ("Add votes · nine", &board[1], &nine),
        ("Replace mean · eight", &board[0], &selected),
        ("Position control¹", fixed, &reordered),
    ] {
        ensure!(
            trial["features"] == json!(names)
                && trial["training"] == original["training"]
                && trial["model"] == original["model"],
            "unexpected settings for {name}"
        );
        write!(table, "| {name} |")?;
        for fit in trial["runs"].as_array().context("missing fits")? {
            ensure!(
                fit["content_sha256"].as_str().is_some_and(valid_hash)
                    && (1..=6).contains(&count(&fit["best_epoch"])?)
            );
            write!(table, " {:.5} |", 1. - number(&fit["score"])?)?;
        }
        writeln!(table, " {:.5} |", 1. - number(&trial["mean_score"])?)?;
    }
    generated("design/peer-grid.md", &table, write)?;
    let raw = &data["shuffles"];
    let focused: Focus = serde_json::from_value(raw.clone())?;
    let baseline = &focused.baseline;
    ensure!(
        raw["seed"] == 42
            && raw["repeats"] == 10
            && raw["rows_seen"] == 989271
            && baseline["rows"] == raw["rows_seen"]
            && baseline["groups"] == 3398
            && baseline["skipped_zero_gain"] == 0
            && baseline["kind"] == "ranking"
            && ["ndcg_at_10", "mrr_at_10"]
                .iter()
                .all(|&key| baseline[key] == data["validation"]["ranknet"]["ranking"][key]),
        "wrong vote model for validation shuffles"
    );
    focused.check(true, &["peer_vote", "cosine", "peer_vote,cosine"])
}

// Reconstruct both reports at all four cutoffs from the paired counts.
fn check_ranks(ranks: &Ranks, lists: [&[Shortlist; 4]; 2], prior: &Value, n: u64) -> Result<()> {
    let cohorts: [[[u64; 4]; 4]; 3] = serde_json::from_value(prior["cohorts"].clone())?;
    for (idx, l) in lists[0].iter().enumerate() {
        let k = l.k as usize;
        // The old archive cross-tabulated the base model with raw confidence.
        for (grid, cohort) in ranks.iter().zip(&cohorts) {
            let counts = cohort[idx];
            let summary = summarize(std::slice::from_ref(grid), k)?;
            ensure!(
                summary.hits[0] == counts[1] + counts[3]
                    && summary.visitors == counts.iter().sum::<u64>(),
                "cohort changed"
            );
        }
        let summary = summarize(ranks, k)?;
        ensure!(summary.visitors == n, "wrong visitor count");
        for (model, report) in lists.iter().enumerate() {
            let result = &report[idx];
            ensure!(
                summary.hits[model] == result.hits
                    && (summary.ndcg[model] - result.ndcg).abs() < 1e-12
                    && (summary.mrr[model] - result.mrr).abs() < 1e-12,
                "wrong paired ranks at {k}"
            );
        }
    }
    Ok(())
}

fn visitors(data: &Value, old: &Value, write: bool) -> Result<[Vec<Group>; 2]> {
    let mut charts = [vec![], vec![]];
    let mut explorer = json!({});
    for (split, name, n, hash, ranked) in [
        (
            "validation",
            "Web · validation",
            3398,
            "f27aa589a26cb6abd0aaed06792b3674f8bd83d6dd49b56d49d6ad49c7e699a3",
            "8592612f0286e941098eddfed201cbb1809a00cc9333e84b5811d4c41135383b",
        ),
        (
            "test",
            "Web · test",
            3453,
            "61f5f4182f1198851e4e1abcc3324186592fa028a8aca24bf6c76a6d074ee829",
            "8f65e59e25159dabc0dd8ab85225e67326f7677587774f9f5ae2516edce3771b",
        ),
    ] {
        let case = &data[split];
        check_peak(&case["runtime"])?;
        ensure!(
            case["sha256"] == hash
                && case["runtime"]["split"] == format!("{split}.csv")
                && case["runtime"]["recipe"] == "msweb/votes.yaml"
                && case["runtime"]["process_scope"] == "msweb"
                && number(&case["runtime"]["elapsed_seconds"])? > 0.
                && case["outputs"]["original"]["ranked_sha256"] == old[split]["ranked_sha256"]
                && case["outputs"]["votes"]["ranked_sha256"] == ranked
                && WEB.iter().all(|&id| case["outputs"][id]["rows"] == 10 * n),
            "wrong {split} exports"
        );
        let methods = &old[split]["methods"];
        let base = web::check_method("ranknet", &methods["ranknet"], n)?;
        let new = web::check_method("ranknet", &case["ranknet"], n)?;
        let conf = web::check_method("confidence", &methods["confidence"], n)?;
        let votes = web::check_method("peer_vote", &case["peer_vote"], n)?;
        let ranks: Ranks = serde_json::from_value(case["ranks"].clone())?;
        check_ranks(&ranks, [&base.0, &new.0], &old[split], n)?;
        explorer[split] = case["ranks"].clone();
        let scores = [
            ("Confidence", &conf),
            ("Peer rule", &votes),
            ("Base net", &base),
            ("Vote net", &new),
        ];
        if split == "validation" {
            let mut table = String::from(
                "| Method | Hits@1 ↑ | Hits@10 ↑ | NDCG@10 ↑ | Areas shown@10 |\n| --- | ---: | ---: | ---: | ---: |\n",
            );
            for (label, (at, areas)) in scores {
                writeln!(
                    table,
                    "| {label} | {} | {} | {:.5} | {areas} |",
                    at[0].hits, at[3].hits, at[3].ndcg
                )?;
            }
            generated("design/peer-lesson.md", &table, write)?;
        }
        charts[0].push(Group {
            title: name,
            bars: scores.map(|(s, (at, _))| (s, at[3].ndcg)).to_vec(),
        });
        charts[1].push(Group {
            title: name,
            bars: scores
                .map(|(s, (at, _))| (s, 100. * at[3].hit_rate))
                .to_vec(),
        });
    }
    generated("design/peer-ranks.json", &format!("{explorer}\n"), write)?;
    Ok(charts)
}

fn buyers(data: &Value, old: &Value) -> Result<[Vec<Group>; 2]> {
    let mut charts = [vec![], vec![]];
    for (i, title) in ["Retail · 128 products", "Retail · 2,877 products"]
        .into_iter()
        .enumerate()
    {
        let prior = &old["studies"][i];
        let report = &prior["results"][1]["report"];
        let case = &data["retail"][i];
        let outputs = &case["outputs"];
        ensure!(
            case["catalog_sha256"] == prior["catalog_sha256"]
                && case["events_sha256"] == prior["events_sha256"]
                && ["graph_sha256", "candidates_sha256", "validation"]
                    .iter()
                    .all(|&key| outputs["sparse"][key] == report[key]),
            "changed cosine retrieval control"
        );
        let width = count(&report["history"]["columns"])?;
        let n = count(&report["history"]["rows"])?;
        let buyers = n - count(&report["validation"]["skipped_zero_gain"])?;
        let purchases = count(&report["validation"]["positive_rows"])?;
        let mut recall = vec![];
        let mut ndcg = vec![];
        for (key, label) in [("sparse", "Cosine"), ("votes", "Peer votes")] {
            let r = &outputs[key];
            ensure!(
                r["method"] == key
                    && r["neighbors"] == 50
                    && r["pool"] == 50
                    && [
                        "history",
                        "validation_days",
                        "graph",
                        "candidates",
                        "min_shared"
                    ]
                    .iter()
                    .all(|&f| r[f] == report[f])
                    && ["graph_sha256", "candidates_sha256"]
                        .iter()
                        .all(|&f| r[f].as_str().is_some_and(valid_hash)),
                "changed retail population or graph budget"
            );
            let scores = &r["validation"];
            related::ranking(scores, n, buyers, purchases, &[10, 50])?;
            let ten = &scores["at_k"][0];
            let pool = &scores["at_k"][1];
            ensure!(
                scores["rows"] == r["candidates"]["nonzero"]
                    && count(&ten["hits"])? <= count(&pool["hits"])?
                    && number(&ten["recall"])? <= number(&pool["recall"])?
                    && number(&ten["hit_rate"])? <= number(&pool["hit_rate"])?,
                "inconsistent top-ten and top-fifty results"
            );
            for (j, k) in [10, 50].into_iter().enumerate() {
                let e = &r["exposure"][j];
                let areas = count(&e["distinct_items"])?;
                ensure!(
                    e["k"] == k
                        && e["lists_shorter_than_k"] == 0
                        && e["returned"] == k * n
                        && areas <= width
                        && e["catalog_coverage"] == areas as f64 / width as f64
                        && scores["at_k"][j]["returned"] == k * buyers,
                    "inconsistent exposure"
                );
            }
            recall.push((label, 100. * number(&pool["recall"])?));
            ndcg.push((label, number(&scores["ndcg_at_10"])?));
        }
        charts[0].push(Group {
            title,
            bars: recall,
        });
        charts[1].push(Group { title, bars: ndcg });
    }
    Ok(charts)
}

pub(super) fn figures(dir: &Path, write: bool) -> Result<Vec<(&'static str, String)>> {
    let (data, table) = archived(dir)?;
    let old = read_json(&dir.join("native-msweb-c91c05c.json"))?;
    ensure!(
        data["cli_sha256"].as_str().is_some_and(valid_hash)
            && data["related_sha256"].as_str().is_some_and(valid_hash),
        "missing workers"
    );
    selection(&data, &old, write)?;
    let [gain, hits] = visitors(&data, &old, write)?;
    let [recall, order] = buyers(&data, &read_json(&dir.join("native-related.json"))?)?;
    generated("design/peer-times.md", &table, write)?;
    let web = "Microsoft Web · one hidden area per visitor";
    let retail = "Validation · 50 links per product at most";
    Ok(vec![
        (
            "peer-web-ndcg",
            scaled_panel("NDCG@10", web, true, 4, &gain, 1.)?,
        ),
        (
            "peer-web-hit",
            scaled_panel("Hit rate@10 (%)", web, true, 2, &hits, 100.)?,
        ),
        (
            "peer-retail-recall",
            scaled_panel("Recall@50 (%)", retail, true, 2, &recall, 100.)?,
        ),
        (
            "peer-retail-ndcg",
            scaled_panel("NDCG@10", retail, true, 4, &order, 1.)?,
        ),
    ])
}
