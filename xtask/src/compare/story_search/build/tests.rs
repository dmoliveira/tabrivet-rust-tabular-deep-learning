use super::*;

#[test]
fn timing_rule_uses_paired_percentages_and_strict_losses() -> Result<()> {
    // Five losses, three small after scaling. Changing one of those to 7%
    // moves the paired median above 5% even though the side medians stay put.
    let mut time = json!({"pairs":[[1,4],[1,4],[100,104],[100,104],[100,104],[100,1]]});
    clock(&mut time)?;
    assert_eq!(time["slower"], 5);
    assert_eq!(time["paired_percent"], 4.);
    assert_eq!(time["regression"], false);
    time["pairs"][2][1] = json!(107);
    clock(&mut time)?;
    assert_eq!(time["regression"], true);
    time["pairs"][4][1] = json!(100);
    clock(&mut time)?;
    assert_eq!(time["slower"], 4);
    assert_eq!(time["regression"], false);
    Ok(())
}

#[test]
fn verify_saved_payloads_probes_warm_queries_and_peak_gaps_before_binding() -> Result<()> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join(RESULTS);
    let mut study: Study = builds::read(&dir, FILE, AUDITED)?;
    let other = study.cases[0].probes[0].index["content_sha256"].clone();
    let case = &mut study.cases[3];
    let saved: Value = builds::read(&dir, "native-story-index.json.gz", index::AUDITED)?;
    let prior = &saved["cases"][3]["observations"];
    let mut info = costs::without_cost(prior[0]["report"].clone())?;
    info.as_object_mut().unwrap().remove("output");
    let full = prior.as_array().unwrap().last().unwrap();
    let reference = Expected {
        split: "test",
        method: "bm25",
        index: info,
        full: Some(json!({
            "queries":full["report"]["queries"],"output_rows":full["report"]["output_rows"],
            "empty_lists":full["report"]["empty_lists"],"csv_sha256":full["output_sha256"]
        })),
    };
    case.report(&reference)?;
    case.observations.swap(4, 5);
    assert!(case.report(&reference).is_err());
    case.observations.swap(4, 5);
    let hash = case.observations[5].report["content_sha256"].take();
    case.observations[5].report["content_sha256"] = other;
    assert!(case.report(&reference).is_err());
    case.observations[5].report["content_sha256"] = hash;
    case.probes[2].events.allocations += 1;
    assert!(case.report(&reference).is_err());
    case.probes[2].events.allocations -= 1;
    let stats = case.probes[0].events;
    for i in [0, 3] {
        case.probes[i].events.allocations = u64::MAX;
    }
    assert!(case.report(&reference).is_err());
    for i in [0, 3] {
        case.probes[i].events = stats;
    }
    let hash = std::mem::take(&mut case.exports[1].input_sha256);
    case.exports[1].input_sha256 = "d".repeat(64);
    assert!(case.report(&reference).is_err());
    case.exports[1].input_sha256 = hash;
    let hash = std::mem::take(&mut case.exports[0].csv_sha256);
    case.exports[0].csv_sha256 = "a".repeat(64);
    assert!(case.report(&reference).is_err());
    case.exports[0].csv_sha256 = hash;

    let mut missing = serde_json::to_value(&case.observations[6])?;
    missing["process"]
        .as_object_mut()
        .unwrap()
        .remove("peak_rss_bytes");
    assert!(serde_json::from_value::<Observation>(missing).is_err());
    case.observations[6].process.peak_rss_bytes = None;
    let report = case.report(&reference)?;
    assert_eq!(report["passed"], false);
    assert_eq!(report["peak_ok"], false);
    assert!(report["costs"]["peak_mib"].is_null());
    assert!(report["costs"]["wall_ms"]["paired_delta"].is_number());
    case.observations.pop();
    assert!(case.report(&reference).is_err());
    Ok(())
}
