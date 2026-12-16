use super::*;

#[test]
fn separate_empty_lists_first_ids_reordering_and_score_rounding() {
    let a = vec![vec![], vec![(2, 5), (4, 4)], vec![(0, 2)], vec![]];
    let b = vec![vec![], vec![(4, 5), (2, 4)], vec![(0, 3)], vec![(3, 1)]];
    let r = agreement(&a, &b);
    assert_eq!(r["both_empty"], 1);
    assert_eq!(r["first_ids"], 1);
    assert_eq!(r["ordered_lists"], 2);
    assert_eq!(r["same_sets"], 3);
    assert_eq!(r["same_id_ranks"], 1);
    assert_eq!(r["same_score_ranks"], 0);
    assert_eq!(r["slots"], 4);
}

#[test]
fn reject_changed_exports_clocks_and_order_separately_from_the_archive_pin() -> Result<()> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join(RESULTS);
    let prior: super::super::Study = builds::read(&dir, super::super::FILE, super::super::AUDITED)?;
    let window = &prior.records[0].window;
    let mut study: Study = builds::read(&dir, FILE, AUDITED)?;
    let case = &mut study.cases[0];
    let batch = case.batches(window, 0)?;
    case.batch_sha256 = QUERIES[1].into();
    assert!(case.batches(window, 0).is_err());
    case.batch_sha256 = QUERIES[0].into();
    case.results[1].report["diagnostics"]["rounded_lengths"] = json!(1);
    assert!(case.batches(window, 0).is_err());
    case.results[1].report["diagnostics"]["rounded_lengths"] = json!(0);
    // A validly sorted change to an external score must still match its CSV.
    case.results[2].answers[0][0].1 += 1;
    assert!(case.batches(window, 0).is_err());
    case.results[2].answers[0][0].1 -= 1;
    case.results[0].answers[0][0].1 += 1;
    assert!(case.batches(window, 0).is_err());
    case.results[0].answers[0][0].1 -= 1;
    let first = case.results[1].answers[0][0].0;
    for invalid in [u32::MAX, case.results[1].answers[0][1].0] {
        case.results[1].answers[0][0].0 = invalid;
        let error = case
            .batches(window, 0)
            .err()
            .context("accepted invalid ID")?;
        assert!(error.to_string().contains("invalid result at query 0"));
    }
    case.results[1].answers[0][0].0 = first;

    let obs = &mut case.observations;
    let good = costs::summary(obs, &batch)?;
    obs.swap(7, 8);
    assert!(costs::summary(obs, &batch).is_err());
    obs.swap(7, 8);
    // Check even the warm-up, then rule out unrepresentable operation times.
    let original = std::mem::replace(&mut obs[1].csv_sha256, batch[2].csv_sha256.clone());
    assert!(costs::summary(obs, &batch).is_err());
    obs[1].csv_sha256 = original;
    let ns = std::mem::replace(&mut obs[9].report.build_ns, u64::MAX);
    assert!(costs::summary(obs, &batch).is_err());
    obs[9].report.build_ns = ns;
    assert!(costs::summary(&obs[1..], &batch).is_err());
    let peak = obs[4]
        .process
        .peak_rss_bytes
        .context("expected archived peak")?;
    obs[4].report.peak_rss_bytes = Some(peak + 1);
    assert!(costs::summary(obs, &batch).is_err());
    obs[4].report.peak_rss_bytes = None;
    for key in ["report", "process"] {
        let mut item = json!(obs[4]);
        item[key]["peak_rss_bytes"] = Value::Null;
        serde_json::from_value::<Observation>(item.clone())?;
        item[key].as_object_mut().unwrap().remove("peak_rss_bytes");
        assert!(serde_json::from_value::<Observation>(item).is_err());
    }
    // A missing counter in one competitor only removes its RAM comparison.
    obs[4].process.peak_rss_bytes = None;
    let partial = costs::summary(obs, &batch)?;
    assert!(partial["tantivy"]["peak_bytes"].is_null());
    assert!(partial["tantivy"]["peak_mib"].is_null());
    assert_eq!(
        partial["tantivy"]["operation_ms"],
        good["tantivy"]["operation_ms"]
    );
    assert_eq!(partial["bm25"], good["bm25"]);
    assert_ne!(study.binding(&study.cases[0])?, study.cases[0].sha256);
    Ok(())
}
