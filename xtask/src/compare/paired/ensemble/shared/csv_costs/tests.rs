use super::*;

fn archive() -> Result<(Inputs, Archive)> {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let root = repo.join(RESULTS);
    ensure!(digest(&root.join(FILE))? == AUDITED);
    Ok((references(repo)?, builds::read(&root, FILE, AUDITED)?))
}

#[test]
fn verify_probes_retries_and_warmups_before_using_any_clocks() -> Result<()> {
    let (inputs, archive) = archive()?;
    let published = archive.verify(&inputs.jobs, None)?;
    assert_eq!(published["adopt"], true);
    assert_eq!(published["primary"]["requests"], json!([74516, 549]));
    let check = |i: usize, change: fn(&mut Workload)| -> Result<()> {
        let mut w: Workload = serde_json::from_value(json!(archive.workloads[i]))?;
        change(&mut w);
        assert!(inputs.jobs[i].replay(&w, &archive.workers).is_err());
        Ok(())
    };
    check(0, |w| w.job.input_sha256.clear())?;
    check(0, |w| w.probes[0].member_sha256.swap(0, 1))?;
    check(1, |w| w.probes[1].events.freed_bytes += 1)?;
    check(2, |w| w.probes[1].result["metrics"]["accuracy"] = json!(0.))?;
    check(3, |w| {
        w.attempts[0].samples[0].as_mut().unwrap().report["csv_sha256"] = json!("wrong")
    })?;
    check(4, |w| {
        w.attempts[0].samples[0]
            .as_mut()
            .unwrap()
            .request_sha256
            .clear()
    })?;
    check(5, |w| {
        w.attempts[0].samples[0].as_mut().unwrap().report["predict_seconds"] = json!(1000.)
    })?;
    check(6, |w| w.attempts[0].samples.swap(0, 1))?;
    check(7, |w| {
        w.attempts.pop();
    })?;

    // Simulate an interrupted first side, including its serial number.
    // It is validated but never contributes to the six measured pairs.
    let mut w: Workload = serde_json::from_value(json!(archive.workloads[10]))?;
    let reference = &inputs.jobs[10];
    let mut retry: Attempt = serde_json::from_value(json!(w.attempts[0]))?;
    retry.busy = vec!["cargo".into()];
    retry.accepted = false;
    retry.samples[1] = None;
    for attempt in &mut w.attempts {
        for sample in attempt.samples.iter_mut().flatten() {
            sample.serial += 1;
        }
    }
    w.attempts.insert(0, retry);
    let observed = reference.replay(&w, &archive.workers)?;
    for key in ["operation_ms", "wall_ms", "peak_bytes", "faster"] {
        assert_eq!(observed[key], published["primary"][key]);
    }
    w.attempts[0].busy[0] = "slow".into();
    assert!(reference.replay(&w, &archive.workers).is_err());
    w.attempts[0].busy[0] = "rustc".into();
    w.attempts[0].samples[0].as_mut().unwrap().report["member_sha256"][0] = json!("changed");
    assert!(reference.replay(&w, &archive.workers).is_err());
    Ok(())
}

#[test]
fn missing_peak_and_a_single_heap_regression_are_not_hidden_by_medians() -> Result<()> {
    let (inputs, mut archive) = archive()?;
    let previous = archive.verify(&inputs.jobs, None)?;
    let w = &mut archive.workloads[10];
    let measured = w
        .attempts
        .iter_mut()
        .find(|a| a.round == 1 && a.accepted)
        .unwrap();
    measured.samples[0].as_mut().unwrap().process.peak_rss_bytes = None;
    let result = inputs.jobs[10].replay(w, &archive.workers)?;
    assert_eq!(result["operation_ms"], previous["primary"]["operation_ms"]);
    assert!(
        result["peak_mib"].is_null()
            && result["peak_bytes"].is_null()
            && result["peak_flag"].is_null()
    );

    let [a, b] = &mut w.probes;
    let threshold = a.events.allocations + a.events.reallocations - 2 * w.job.rows as u64;
    b.events.reallocations = threshold - b.events.allocations;
    assert_eq!(
        inputs.jobs[10].replay(w, &archive.workers)?["heap_ok"],
        true
    );
    w.probes[1].events.reallocations += 1;
    assert_eq!(archive.verify(&inputs.jobs, None)?["adopt"], false);
    let [a, b] = &mut archive.workloads[15].probes;
    b.events.allocated_bytes = a.events.allocated_bytes + 1;
    b.events.freed_bytes = b.events.allocated_bytes;
    assert_eq!(
        inputs.jobs[15].replay(&archive.workloads[15], &archive.workers)?["heap_ok"],
        false
    );
    Ok(())
}
