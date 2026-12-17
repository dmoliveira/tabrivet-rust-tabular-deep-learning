use super::*;

fn archive() -> Result<Study> {
    builds::read_bounded(&Path::new("..").join(RESULTS), FILE, AUDITED, 256 << 10)
}

#[test]
fn answer_and_allocation_checks_are_independent_of_the_binding() -> Result<()> {
    let saved = archive()?;
    let report = saved.analyze(true)?;
    assert_eq!(report["qualified"], true);
    assert_eq!(report["cases"].as_array().unwrap().len(), 55);
    let primary = &report["primary"];
    assert_eq!(primary["allocated_bytes"], json!([528700, 20400]));
    assert_eq!(primary["requests"], json!([5100, 850]));
    assert_eq!(primary["max_answer_bytes"], json!([48, 48]));
    for change in 0..9 {
        let mut copy = archive()?;
        let spam = &mut copy.probes[1][1];
        match change {
            0 => spam.cases.swap(1, 2),
            1 => spam.cases[1].csv_sha256 = spam.cases[12].csv_sha256.clone(),
            2 => spam.input.temperature = Some(1.),
            3 => spam.memory.peak_rss_bytes = None,
            4 => spam.cases[4].calls -= 1,
            5 => {
                let e = &mut spam.cases[18].events;
                e.allocated_bytes += 8;
                e.freed_bytes += 8;
            }
            6 => copy.probes[0][2].cases[11].events.reallocations -= 1,
            7 => copy.probes[0][2].cases[10].max_answer_bytes -= 24,
            _ => copy.probes[1][0].cases[0].max_answer_bytes = 1,
        }
        copy.binding = copy.binding()?;
        assert!(copy.analyze(true).is_err(), "accepted mutation {change}");
    }
    Ok(())
}

#[test]
fn local_pairs_keep_unavailable_peaks_and_report_failed_gates() -> Result<()> {
    let mut study = archive()?;
    study.workers[1] = "a".repeat(64);
    for probe in &mut study.probes[1] {
        probe.worker_sha256 = study.workers[1].clone();
        probe.memory = Memory {
            peak_rss_bytes: None,
            peak_rss_mib: None,
        };
    }
    let spam = &mut study.probes[1][1];
    let dense = spam
        .cases
        .iter_mut()
        .find(|c| c.scaled && c.route == "dense" && c.batch == 1)
        .unwrap();
    dense.events.allocations = 1275;
    dense.events.frees = 1275;
    dense.events.allocated_bytes += 425;
    dense.events.freed_bytes += 425;
    study.binding = study.binding()?;
    let report = study.analyze(false)?;
    assert_eq!(report["inputs"][1]["peak_rss_bytes"][1], Value::Null);
    assert_eq!(report["qualified"], true);
    assert!(study.analyze(true).is_err());
    let previous = study.probes[0][0].cases[0].events;
    let row = &mut study.probes[1][0].cases[0];
    row.events = previous;
    row.events.reallocations += 1;
    study.binding = study.binding()?;
    let report = study.analyze(false)?;
    assert_eq!(report["qualified"], false);
    assert_eq!(report["no_increase"], false);
    Ok(())
}

#[test]
fn local_peak_and_extra_requests_cannot_spend_the_same_bytes() -> Result<()> {
    let mut study = archive()?;
    let row = &mut study.probes[1][0].cases[1];
    // A single extra 32-byte slot can belong to one returned Vec or
    // fund additional allocations, but it cannot do both.
    row.events.allocated_bytes += 32;
    row.events.freed_bytes += 32;
    row.max_answer_bytes += 32;
    row.check_counts(Dataset::Airfoil, 307, None)?;
    row.events.allocations += 1;
    row.events.frees += 1;
    assert!(row.check_counts(Dataset::Airfoil, 307, None).is_err());
    row.max_answer_bytes -= 32;
    row.check_counts(Dataset::Airfoil, 307, None)
}
