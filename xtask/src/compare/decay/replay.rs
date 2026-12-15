//! Bind the two cohorts to their locked selection. Recreate effects and the
//! adoption decision directly from the saved lists and raw process records.
use super::*;

const AUDITED: &str = "d1ebdb0bc5ba6fefb311d9fa5f2d7e48a1af90d041e43270d9bfba907c228487";

fn read(dir: &Path, lock: &Lock) -> Result<Study> {
    let source = dir.join(RAW);
    let published = Path::new(RESULTS).join(RAW);
    ensure!(
        digest(&published)? == AUDITED,
        "published October results changed"
    );
    let reference: Study = serde_json::from_value(read_json(&published)?)?;
    let study: Study = serde_json::from_value(read_json(&source)?)?;
    ensure!(
        study.threads == 1
            && study.lock_sha256 == digest(&dir.join(LOCK))?
            && study.worker_sha256 == lock.worker_sha256,
        "different lock, threads or worker"
    );
    for (i, (case, expected)) in study.cases.iter().zip(&reference.cases).enumerate() {
        ensure!(
            case.report == expected.report
                && case.queries_sha256 == expected.queries_sha256
                && case.queries_sha256 == digest(&trace::path(dir, WIDTHS[i]))?,
            "different scores, lists or trace on {} products",
            WIDTHS[i]
        );
    }
    Ok(study)
}

fn passes(checks: &Value) -> bool {
    checks
        .as_object()
        .is_some_and(|m| !m.is_empty() && m.values().all(|v| v == true))
}

fn analyze(dir: &Path, lock: &Lock, study: &Study) -> Result<Value> {
    let mut cases = vec![];
    for (i, case) in study.cases.iter().enumerate() {
        let width = WIDTHS[i];
        let rows = trace::read(&trace::path(dir, width), width, &case.report, lock.weights)?;
        let buyers = scores::verify(&rows, width, &case.report)?;
        let pairs = pairs::analyze(&buyers)?;
        let costs = costs::summarize(case)?;
        let different_lengths = rows
            .iter()
            .filter(|q| q.lists[0].ids.len() != q.lists[1].ids.len())
            .count();
        cases.push(json!({
            "products":width, "shoppers":rows.len(), "buyers":buyers.len(),
            "different_lengths":different_lengths, "pairs":pairs, "costs":costs,
        }));
    }
    let checks = pairs::quality(&cases[1]["pairs"])?;
    let quality = passes(&checks);
    let costs = cases.iter().all(|c| passes(&c["costs"]["checks"]));
    Ok(json!({
        "study_sha256":digest(&dir.join(RAW))?,
        "bootstrap":{"buyers":true,"draws":pairs::DRAWS,"splitmix64_state":pairs::SEED},
        "primary":WIDTHS[1],"checks":checks,"quality_passed":quality,"costs_passed":costs,
        "recommend_decay":quality && costs, "cases":cases,
    }))
}

pub(super) fn verified(dir: &Path) -> Result<(Study, Value)> {
    let lock = Lock::read(dir)?;
    let study = read(dir, &lock)?;
    let summary = analyze(dir, &lock, &study)?;
    let path = dir.join(EFFECTS);
    if dir != Path::new(RESULTS) && !path.try_exists()? {
        save(&path, &summary)?;
    }
    ensure!(
        read_json(&path)? == summary,
        "different paired effects or costs"
    );
    Ok((study, summary))
}

pub(super) fn run(dir: &Path) -> Result<()> {
    let (_, summary) = verified(dir)?;
    for i in [1, 0] {
        let case = &summary["cases"][i];
        let contrast = &case["pairs"]["decay_minus_count"]["all"];
        println!(
            "{} products · {} buyers / {} shoppers · decay − count",
            case["products"], case["buyers"], case["shoppers"]
        );
        for (metric, name) in [("ndcg10", "NDCG@10"), ("recall50", "recall@50")] {
            let m = &contrast[metric];
            let f = |x: &Value| x.as_f64().context("missing change");
            println!(
                "  {name} ↑ {:+.5} · 95% [{:+.5}, {:+.5}] · {} wins, {} ties, {} losses",
                f(&m["mean_delta"])?,
                f(&m["ci95"][0])?,
                f(&m["ci95"][1])?,
                m["wins"],
                m["ties"],
                m["losses"]
            );
        }
        println!(
            "  First-time hit@10 · {} buyers gained, {} lost",
            contrast["gained_first_new"][0], contrast["lost_all_new"][0]
        );
        for (key, label) in [
            ("wall_ms", "Wall ms"),
            ("peak_mib", "Peak MiB"),
            ("p95_us", "Warm p95 µs"),
        ] {
            let cost = &case["costs"][key];
            if cost.is_null() {
                println!("  {label} ↓ unavailable");
                continue;
            }
            let median = |m: &str| cost[m]["median"].as_f64().context("missing median");
            println!(
                "  {label} ↓ {:.3} → {:.3} · paired {:+.3} ({:+.2}%)",
                median("count")?,
                median("decay")?,
                median("paired")?,
                median("paired_pct")?
            );
        }
    }
    println!(
        "Quality passed: {} · costs passed: {} · {}",
        summary["quality_passed"],
        summary["costs_passed"],
        if summary["recommend_decay"] == true {
            "recommend decay"
        } else {
            "keep decay opt-in"
        }
    );
    Ok(())
}
