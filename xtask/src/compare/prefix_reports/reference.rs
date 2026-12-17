//! Build the expected eight answers from the independently checked
//! score matrices and the October sweep. Only the stored row count changes.
use super::{CALLS, KINDS, MODES, POOLS};
use crate::compare::{
    digest, read_json,
    retail::{FLAGS, HOST, ISOLATION, SPARSE_REPORTS},
    selected_history::ANCHORS,
};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::path::Path;

const PLAN: &str = "3c3efe2446270c9b367f1159b3cd6e950edbc75c453d89d8e0f64d8627c373cc";
const SCORES: &str = "e4b4e14b47f7b7bbd82ba78e530aca5f181c1570ff21c5c158105a72edeb1f5c";
const CUTS: [u64; 4] = [1, 3, 5, 10];

fn expected(anchor: &Value, october: &Value, cases: &mut Vec<Value>) -> Result<()> {
    let graph = &october["graphs"][1];
    let sweep = &graph["pairs"][1];
    ensure!(
        october["days"] == json!([304, 365])
            && graph["method"] == "bm25"
            && sweep["mode"] == "sweep"
    );
    let mut report = sweep["report"].clone();
    for path in [
        "/at_k",
        "/recommendations/ranking/at_k",
        "/recommendations/exposure",
    ] {
        let rows = report
            .pointer_mut(path)
            .and_then(Value::as_array_mut)
            .context("missing archived cutoffs")?;
        ensure!(rows.len() == 50 && rows.iter().enumerate().all(|(i, r)| r["k"] == i + 1));
        rows.retain(|r| r["k"].as_u64().is_some_and(|k| CUTS.contains(&k)));
    }
    let count = |k: &str| anchor[k].as_u64().context("missing prefix anchor");
    let (queries, labeled) = (count("queries")?, count("labeled")?);
    let ranking = &report["recommendations"]["ranking"];
    ensure!(
        ranking["groups"] == queries
            && ranking["skipped_zero_gain"] == queries - labeled
            && report["recommendations"]["exposure"][3]["returned"] == 10 * queries
            && ranking["at_k"][3]["returned"] == 10 * labeled
    );
    for pool in POOLS {
        let value = |k: &str, ten: u64| {
            if pool == "ten" {
                json!(ten)
            } else {
                anchor[k].clone()
            }
        };
        let scores = value("scores", 10 * queries)
            .as_u64()
            .context("missing scores")?;
        report["recommendations"]["ranking"]["rows"] = scores.into();
        let audit = json!({
            "ranked_sha256":anchor["ranked_sha256"],"visits_sha256":anchor["visits_sha256"],
            "visits":labeled*CUTS.len() as u64,"scores":scores,
            "labeled_scores":value("labeled_scores",10*labeled),
            "min":value("min",10),"max":value("max",10),
            "over_10":value("over_10",0),"over_20":value("over_20",0),
            "labeled_over_10":value("labeled_over_10",0),"labeled_over_20":value("labeled_over_20",0)
        });
        for kind in KINDS {
            let metrics = if kind == "ranking" {
                &report["recommendations"]["ranking"]
            } else {
                &report
            };
            cases.push(json!({"audit":audit,"answers":{
                "products":anchor["products"],"pool":pool,"kind":kind,
                "score_bytes":8*(queries+1+scores),"window_sha256":october["window_sha256"],
                "graph_sha256":graph["graph_sha256"],"scores_sha256":anchor[format!("{pool}_sha256")],
                "report":metrics,
            }}));
        }
    }
    Ok(())
}

pub(super) fn design() -> Result<(Value, Vec<Value>)> {
    let root = Path::new("benchmarks");
    let csv = root.join("selected-history-anchors.json");
    let anchors = root.join("prefix-reports-anchors.json");
    ensure!(
        digest(&root.join("prefix-reports-protocol.md"))? == PLAN
            && digest(&root.join("retail-collection.md"))? == HOST
            && digest(&root.join("story-filter-isolation.md"))? == ISOLATION
            && digest(&csv)? == ANCHORS
            && digest(&anchors)? == SCORES,
        "changed prefix report design"
    );
    let data = read_json(&csv)?["catalogs"].take();
    let anchors = read_json(&anchors)?;
    let mut cases = Vec::new();
    for (i, n) in [128, 2877].into_iter().enumerate() {
        let archive = root.join(format!("results/sparse-reports-{n}.json"));
        ensure!(digest(&archive)? == SPARSE_REPORTS[i], "changed reference");
        ensure!(data[i]["products"] == n && anchors[i]["products"] == n);
        expected(&anchors[i], &read_json(&archive)?["cases"][1], &mut cases)?;
    }
    let plan = json!({
        "version":1,"protocol_sha256":PLAN,"guard_sha256":ISOLATION,
        "collection_sha256":HOST,"anchors_sha256":ANCHORS,"scores_sha256":SCORES,
        "sweeps_sha256":SPARSE_REPORTS,"csv_sha256":[&data[0]["csv_sha256"],&data[1]["csv_sha256"]],
        "catalogs":anchors,"days":[304,365],"links":10,"bm25":[1.2,0.75],"max_bytes":64<<20,
        "pools":POOLS,"kinds":KINDS,"cutoffs":CUTS,"sides":MODES,"build":FLAGS,"threads":1,
        "clocks":["throughput","latency"],"warmups":1,"pairs":6,"calls":CALLS,
        "primary":[2877,"full","discovery"]
    });
    Ok((plan, cases))
}
