use super::*;

fn archive() -> Result<Study> {
    builds::read_bounded(&Path::new("..").join(RESULTS), FILE, AUDITED, 256 << 10)
}

#[test]
fn replay_eight_fixtures_on_a_bounded_stack() -> Result<()> {
    std::thread::Builder::new()
        .stack_size(768 * 1024)
        .spawn(|| -> Result<()> {
            let mut study = archive()?;
            study.analyze(true)?;
            let last = study.probes.pop().unwrap();
            study.binding = json_digest(&study.probes)?;
            assert!(study.analyze(true).is_err());
            study
                .probes
                .extend([last, archive()?.probes.pop().unwrap()]);
            study.binding = json_digest(&study.probes)?;
            assert!(study.analyze(true).is_err());
            Ok(())
        })?
        .join()
        .unwrap()
}

#[test]
fn check_layout_even_when_the_binding_is_recomputed() -> Result<()> {
    let study = archive()?;
    let report = study.analyze(true)?;
    assert_eq!(report["qualified"], true);
    assert_eq!(report["scores"], 2_301_990);
    let primary = &report["primary"];
    assert_eq!(primary["allocated_bytes"], json!([40_017_240, 876]));
    assert_eq!(primary["requests"], json!([407_583, 9]));
    for index in 0..12 {
        let mut changed = archive()?;
        let p = &mut changed.probes[5];
        match index {
            0 => p.input.model_sha256.swap(0, 2),
            1 => p.cases.swap(5, 6),
            2 => p.input.top_sha256 = p.input.full_sha256.clone(),
            3 => p.cases[9].calls -= 1,
            4 => p.cases[0].owned[0].reallocations += 1,
            5 => {
                let e = &mut p.cases[5].owned[1];
                e.freed_bytes += 4;
                e.allocated_bytes += 4;
            }
            6 => p.cases[3].session[0] = p.cases[3].owned[0],
            7 => p.cases[1].drop.frees = 0,
            8 => {
                for c in &mut p.cases {
                    c.buffer_bytes += 8;
                    c.setup.allocated_bytes += 8;
                    c.drop.freed_bytes += 8;
                }
            }
            9 => changed.probes[6].input.sidecar_sha256 = Some("0".repeat(64)),
            10 => changed.probes[2].cases[1].owned[0].reallocations = u64::MAX,
            _ => p.worker_sha256 = "a".repeat(64),
        }
        changed.binding = json_digest(&changed.probes)?;
        assert!(changed.analyze(true).is_err(), "accepted mutation {index}");
    }
    Ok(())
}

#[test]
fn local_builds_keep_null_peaks_and_report_cold_and_warm_regressions() -> Result<()> {
    let mut study = archive()?;
    for p in &mut study.probes {
        p.worker_sha256 = "b".repeat(64);
        p.peak_rss_bytes = None;
    }
    let first = &mut study.probes[0].cases[2];
    first.session[0] = first.owned[0];
    study.binding = json_digest(&study.probes)?;
    assert!(study.analyze(true).is_err());
    let report = study.analyze(false)?;
    assert_eq!(report["inputs"][0]["peak_rss_bytes"], Value::Null);
    assert_eq!(report["qualified"], false);
    assert_eq!(report["quiet"], false);
    assert_eq!(report["no_increase"], true);
    let main = &mut study.probes[5].cases[0];
    main.session[1] = main.owned[1];
    study.binding = json_digest(&study.probes)?;
    let report = study.analyze(false)?;
    assert_eq!(report["primary_passed"], false);
    assert_eq!(report["no_increase"], false);
    assert_eq!(report["primary"]["requests"][1], 407_592);
    Ok(())
}
