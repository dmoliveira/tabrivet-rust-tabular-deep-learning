//! Scores and buyer identities are fixed across machines. Only costs and
//! executable hashes can change in a local replay.
use super::*;
use crate::compare::decay;
use purchases::passes;

const AUDITED: &str = "0b047bf82146bce9a6b60b6fd2ca8097c05b2c622669e21b125d4e4fa5ff69d5";

fn read(dir: &Path, lock: &Lock) -> Result<Study> {
    let published = Path::new(RESULTS).join(RAW);
    ensure!(
        digest(&published)? == AUDITED,
        "published hybrid comparison changed"
    );
    let expected: Study = serde_json::from_value(read_json(&published)?)?;
    let study: Study = serde_json::from_value(read_json(&dir.join(RAW))?)?;
    ensure!(
        study.threads == 1
            && study.worker_sha256 == lock.worker_sha256
            && study.lock_sha256 == digest(&dir.join(LOCK))?,
        "different thread count, worker or lock"
    );
    for (case, control) in study.cases.iter().zip(&expected.cases) {
        ensure!(
            case.report == control.report && case.queries_sha256 == control.queries_sha256,
            "different shopper trace or scores"
        );
    }
    Ok(study)
}

fn analyze(dir: &Path, study: &Study, lock: &Lock) -> Result<Value> {
    let mut cases = vec![];
    for (c, width) in WIDTHS.into_iter().enumerate() {
        // This earlier study used a different graph. Reuse only the prefix,
        // purchase-day weights and future purchases, never its predictions.
        let (prior, population) = decay::population(c)?;
        let all = &study.cases[c * 2].report;
        for key in [
            "days",
            "history",
            "history_sha256",
            "decay_sha256",
            "labels",
            "window_sha256",
        ] {
            ensure!(
                prior[key] == all[key],
                "{width} products: different {key} from decay study"
            );
        }
        lock::check_partition(all, &study.cases[c * 2 + 1].report)?;
        for i in [c * 2, c * 2 + 1] {
            let case = &study.cases[i];
            let cohort = CASES[i].1;
            let report = &case.report;
            lock::check_window(report, i, FINAL)?;
            ensure!(
                report["text_sha256"] == lock.rehearsal[i][0]["text_sha256"],
                "changed text catalog"
            );
            let trace = path(dir, i, "json.gz");
            let times = path(dir, i, "u64.gz");
            ensure!(
                digest(&trace)? == case.queries_sha256 && digest(&times)? == case.samples_sha256,
                "changed shopper or duration file for {width} products"
            );
            let methods = RULES.map(Rule::name);
            let rows = purchases::read(&trace, width, report, methods)?;
            let expected = population
                .iter()
                .filter(|q| cohort == Cohort::All || q.shopper % 2 == 1);
            ensure!(
                rows.iter()
                    .map(|q| (q.shopper, q.gap, &q.history, &q.labels))
                    .eq(expected.map(|q| (q.shopper, q.gap, &q.history, &q.labels))),
                "wrong shopper IDs, inactivity, history or labels"
            );
            let costs = costs::summarize(case, &times)?;
            let mut result =
                purchases::analyze(&rows, width, report, methods, &[[1, 0], [2, 0], [3, 0]])?;
            result["cohort"] = json!(cohort.name());
            result["costs"] = costs;
            cases.push(result);
        }
    }
    let primary = &cases[2];
    let mut checks = purchases::quality(&primary["pairs"]["both_minus_count"]["all"])?;
    let incoming = &cases[3]["pairs"]["both_minus_count"]["all"];
    checks["incoming_improves"] = json!(
        incoming["ndcg10"]["mean_delta"]
            .as_f64()
            .context("missing transfer result")?
            > 0.
    );
    let quality = passes(&checks);
    let costs = passes(&primary["costs"]["both"]["checks"]);
    Ok(json!({
        "study_sha256":digest(&dir.join(RAW))?,
        "bootstrap":{"buyers":true,"draws":DRAWS,"splitmix64_state":SEED},
        "primary":{"products":WIDTHS[1],"cohort":"all","contrast":"both_minus_count"},
        "checks":checks,"quality_passed":quality,"costs_passed":costs,
        "recommend_both":quality && costs,"cases":cases,
    }))
}

pub(super) fn verified(dir: &Path) -> Result<(Study, Value)> {
    let lock = Lock::read(dir)?;
    let study = read(dir, &lock)?;
    let summary = analyze(dir, &study, &lock)?;
    let effects = dir.join(EFFECTS);
    if dir != Path::new(RESULTS) && !effects.try_exists()? {
        save(&effects, &summary)?;
    }
    ensure!(
        summary == read_json(&effects)?,
        "changed paired scores, costs or recommendation"
    );
    Ok((study, summary))
}

pub(super) fn run(dir: &Path) -> Result<()> {
    let (_, results) = verified(dir)?;
    for i in [2, 3, 0, 1] {
        let case = &results["cases"][i];
        println!(
            "{} products · {} · {} buyers / {} shoppers",
            case["products"],
            CASES[i].1.name(),
            case["buyers"],
            case["shoppers"]
        );
        for name in RULES.map(Rule::name).into_iter().skip(1) {
            let contrast = &case["pairs"][format!("{name}_minus_count")]["all"];
            let interval = |key: &str| -> Result<String> {
                let metric = &contrast[key];
                let val = |v: &Value| v.as_f64().context("missing effect");
                Ok(format!(
                    "{:+.5} [{:+.5}, {:+.5}]",
                    val(&metric["mean_delta"])?,
                    val(&metric["ci95"][0])?,
                    val(&metric["ci95"][1])?
                ))
            };
            println!(
                "  {name} − count · NDCG@10 ↑ {} · recall@50 ↑ {} · first-time hit@10: {} gained / {} lost",
                interval("ndcg10")?,
                interval("recall50")?,
                contrast["gained_first_new"][0],
                contrast["lost_all_new"][0]
            );
        }
        for (key, title) in [
            ("wall_ms", "Wall ms"),
            ("p95_us", "Warm p95 µs"),
            ("peak_mib", "Peak MiB"),
        ] {
            let m = &case["costs"]["both"][key];
            if m.is_null() {
                println!("  {title} ↓ unavailable");
                continue;
            }
            let mid = |label: &str| m[label]["median"].as_f64().context("missing cost");
            println!(
                "  {title} ↓ {:.3} → {:.3} · paired {:+.4} ({:+.2}%)",
                mid("count")?,
                mid("both")?,
                mid("paired")?,
                mid("paired_pct")?
            );
        }
    }
    println!(
        "Primary · quality passed: {} · costs passed: {} · {}",
        results["quality_passed"],
        results["costs_passed"],
        if results["recommend_both"] == true {
            "recommend Both"
        } else {
            "keep Count"
        }
    );
    Ok(())
}
