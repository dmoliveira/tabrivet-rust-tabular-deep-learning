use super::*;

fn archive() -> Result<Study> {
    let dir = Path::new("..").join(RESULTS);
    builds::read_bounded(&dir, FILE, AUDITED, 4 << 20)
}

#[test]
fn restore_every_label_on_a_small_stack() -> Result<()> {
    std::thread::Builder::new()
        .stack_size(768 * 1024)
        .spawn(|| -> Result<()> {
            let report = archive()?.analyze(true)?;
            assert_eq!(report["calls"], 10_328);
            assert_eq!(report["delivered"], 928_728);
            assert_eq!(report["scored"], 734_168);
            assert_eq!(report["qualified"], 1);
            assert_eq!(report["primary_passed"], true);
            assert_eq!(report["inputs"][2]["hits"], 32_322);
            let primary = &report["primary"];
            assert_eq!(primary["grouping"]["conflicts"], 1_954);
            assert_eq!(primary["grouping"]["affected"], 29_672);
            assert_eq!(primary["grouping"]["changed_if_first_label"], 12_731);
            assert_eq!(primary["grouping"]["hits_if_first_label"], 30_873);
            assert_eq!(
                primary["warm"]["retained_bytes"],
                json!([2_667_816, 936_584])
            );
            let small = &report["cases"][13];
            assert_eq!(small["warm"]["retained_bytes"], json!([2304, 2736]));
            assert_eq!(small["tail"], json!([29, 25]));
            let control = &report["cases"][7];
            assert_eq!(control["grouping"]["fallback_calls"], 25);
            assert_eq!(
                control["first"]["allocated_bytes"],
                json!([269_968, 320_972])
            );
            Ok(())
        })?
        .join()
        .unwrap()
}

#[test]
fn detect_forged_costs_and_ranks_even_after_rebinding() -> Result<()> {
    for index in 0..12 {
        let mut study = archive()?;
        let p = &mut study.probes[0];
        match index {
            0 => p.input.model_sha256.swap(0, 1),
            1 => p.cases.swap(2, 3),
            2 => p.fitted_sha256 = p.cases[1].mapping_sha256.clone(),
            3 => p.cases[0].mapping_sha256 = p.cases[2].mapping_sha256.clone(),
            4 => p.distinct[7][0].1 = p.distinct[7][0].1.next_up(),
            5 => p.cases[0].grouped[0][27].retained_bytes += 16,
            6 => p.cases[3].grouped[1][1].input_bytes -= 8,
            7 => p.cases[0].all[1][0].events.reallocations = u64::MAX,
            8 => {
                let e = &mut p.cases[2].grouped[0][0].events;
                e.allocated_bytes += 8;
                e.freed_bytes += 8;
            }
            9 => p.cases[4].all[0].clear(),
            10 => study.probes[1].cases[1].grouped[1][24].scored = 32,
            _ => study.probes[1].distinct[0].swap(0, 1),
        }
        study.binding = json_digest(&study.probes)?;
        assert!(study.analyze(true).is_err(), "accepted mutation {index}");
    }
    Ok(())
}

#[test]
fn only_warm_costs_decide_and_unavailable_rss_stays_null() -> Result<()> {
    let mut study = archive()?;
    for p in &mut study.probes {
        p.worker_sha256 = "a".repeat(64);
        p.peak_rss_bytes = None;
    }
    let change = |c: &mut Call| {
        c.events.allocated_bytes = 7_633_431;
        c.events.freed_bytes = 7_633_431;
    };
    change(&mut study.probes[2].cases[5].grouped[0][0]);
    assert!(study.analyze(false).is_err());
    study.binding = json_digest(&study.probes)?;
    assert!(study.analyze(true).is_err());
    let first = study.analyze(false)?;
    assert!(first["inputs"][2]["peak_rss_bytes"].is_null());
    assert_eq!(first["primary_passed"], true);
    change(&mut study.probes[2].cases[5].grouped[1][0]);
    study.binding = json_digest(&study.probes)?;
    assert_eq!(study.analyze(false)?["primary_passed"], false);
    Ok(())
}
