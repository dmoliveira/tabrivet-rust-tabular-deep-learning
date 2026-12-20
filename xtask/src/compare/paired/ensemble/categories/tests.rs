use super::*;

fn archive() -> Result<Study> {
    let dir = Path::new("..").join(RESULTS);
    ensure!(digest(&dir.join(FILE))? == AUDITED);
    builds::read_bounded(&dir, FILE, AUDITED, 128 << 10)
}

#[test]
fn require_whole_passes_and_exact_comparisons_after_rebinding() -> Result<()> {
    let saved = archive()?;
    let report = saved.analyze(true)?;
    assert_eq!(report["qualified"], true);
    assert_eq!(report["calls"], 479_259);
    assert_eq!(report["rows"], 1_206_894);
    assert_eq!(
        report["primary"]["allocated_bytes"],
        json!([32_926_544, 495_136])
    );
    for change in 0..8 {
        let mut altered = archive()?;
        let probe = &mut altered.probes[1][2];
        match change {
            0 => probe.cases.swap(11, 12),
            1 => probe.cases[3].calls -= 1, // missing the short batch
            2 => probe.csv_sha256["top"] = probe.csv_sha256["member"].clone(),
            3 => probe.quality["mean"]["hits"] = json!(25_693),
            4 => probe.cases[5].max_answer_bytes += 8,
            5 => probe.cases[10].events.frees -= 1,
            6 => probe.worker_sha256 = altered.workers[0].clone(),
            _ => probe.columns += 6, // empty training buckets aren't fitted
        }
        altered.binding = altered.binding()?;
        assert!(
            altered.analyze(false).is_err(),
            "accepted mutation {change}"
        );
    }
    Ok(())
}

#[test]
fn changing_one_control_or_an_extra_buffer_vetoes_a_primary_win() -> Result<()> {
    for index in [0, 1, 2] {
        let mut local = archive()?;
        let probe = &mut local.probes[1][index];
        probe.peak_rss_bytes = None;
        let c = &mut probe.cases[2];
        c.events.allocated_bytes += 8;
        c.events.freed_bytes += 8;
        local.binding = local.binding()?;
        let report = local.analyze(false)?;
        assert_eq!(report["inputs"][index]["peak_rss_bytes"][1], Value::Null);
        assert_eq!(report["qualified"], false);
        assert_eq!(report["removed"], if index == 0 { 22 } else { 21 });
        assert_eq!(report["controls"], if index == 0 { 16 } else { 17 });
        assert!(local.analyze(true).is_err());
    }
    Ok(())
}
