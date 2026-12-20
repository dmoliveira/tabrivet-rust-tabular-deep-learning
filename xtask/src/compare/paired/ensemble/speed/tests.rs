use super::*;
use crate::compare::calls::Ledger;

#[test]
fn fixed_projection_rejects_rebound_clock_or_heap_records() -> Result<()> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join(RESULTS);
    let (study, build) = residual_build::load(&dir)?;
    let experiment = Experiment::Residual;
    let file = experiment.file();
    assert_eq!(digest(&dir.join(file))?, build["files"][file]);
    let lock = &study.lock;
    let timing = &lock.probes;
    let heap = lock.heap.as_ref().context("heap")?;
    let intact = heap.owned_report(timing)?;
    let case = &intact["cases"][29];
    // 13 full batches and one of nine; 24 B per list and 16 B per choice.
    assert_eq!(case["calls"], 14);
    assert_eq!(case["allocated_bytes"], json!([17000, 17000]));
    assert_eq!(case["requests"], json!([439, 439]));
    let primary = Request {
        dataset: Dataset::Spam,
        rows: 425,
        route: "rows",
        batch: 32,
        scaled: true,
        k: 1,
        passes: 128,
        calls_per_pass: 14,
        csv_sha256: timing[29][0]["csv_sha256"].as_str().unwrap().to_owned(),
        model: 1,
    };
    assert!(experiment.primary(&primary));
    primary.replay(experiment, &study.runs[23], &timing[29])?;
    let attempts = serde_json::to_value(&study.runs[23].attempts)?;
    // Rebind a clock with the same scores but a different input route,
    // including the excluded first round on the individual clock.
    for histogram in [false, true] {
        let mut altered = attempts.clone();
        let warmup = altered
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|a| a["histogram"] == histogram && a["round"] == 0)
            .unwrap();
        assert_eq!(timing[29][0]["csv_sha256"], timing[30][0]["csv_sha256"]);
        warmup["samples"][0]["output"] = timing[30][0].clone();
        let ledger: Ledger = serde_json::from_value(altered)?;
        let changed = ledger.bind(&lock.plan, &study.binding, &timing[29])?;
        assert!(primary.replay(experiment, &changed, &timing[29]).is_err());
    }
    for edit in 0..4 {
        let mut data = serde_json::to_value(heap)?;
        // Change both builds together. Equality alone would miss the edit.
        for side in 0..2 {
            let spam = &mut data["probes"][side][1];
            let events = &mut spam["cases"][22]["events"];
            match edit {
                0 => {
                    events["allocated_bytes"] = 17008.into();
                    events["freed_bytes"] = 17008.into();
                }
                1 => events["reallocations"] = 1.into(),
                2 => spam["input"]["content_sha256"] = "a".repeat(64).into(),
                _ => spam["input"]["temperature"] = 1.5.into(),
            }
        }
        data["binding"] = json_digest(&json!([data["workers"], data["probes"]]))?.into();
        let changed: scratch::Study = serde_json::from_value(data)?;
        assert!(
            changed.owned_report(timing).is_err(),
            "accepted edit {edit}"
        );
    }
    Ok(())
}

#[test]
fn residual_adoption_requires_the_primary_and_twelve_affected_wins_without_flags() {
    let experiment = Experiment::Residual;
    let mut work = Vec::new();
    for i in 0..26 {
        let dataset = match i {
            0 => "airfoil",
            25 => "digits",
            _ => "spam",
        };
        work.push(
            json!({"dataset":dataset, "qualified":i < 12 || i == 23 || i == 25,
            "metrics":{"peak_mib":{}, "flags":{"warm":false,"p99":false,"peak":false}}}),
        );
    }
    let decision = |work: &[Value]| experiment.decision(work, 23);
    assert_eq!(decision(&work)["adopt"], true);
    // Even when both controls qualify, they cannot make up for a miss.
    work[1]["qualified"] = false.into();
    assert_eq!(decision(&work)["qualified"], 13);
    assert_eq!(decision(&work)["adopt"], false);
    work[1]["qualified"] = true.into();
    work[23]["qualified"] = false.into();
    work[24]["qualified"] = true.into();
    assert_eq!(decision(&work)["affected_qualified"], 12);
    assert_eq!(decision(&work)["adopt"], false);
    work[23]["qualified"] = true.into();
    for path in ["/flags/warm", "/flags/p99", "/flags/peak", "/peak_mib"] {
        let mut changed = work.clone();
        changed[0]["qualified"] = false.into();
        *changed[0]["metrics"].pointer_mut(path).unwrap() = if path == "/peak_mib" {
            Value::Null
        } else {
            true.into()
        };
        assert_eq!(decision(&changed)["adopt"], false, "{path}");
    }
}

#[test]
fn clock_pairs_cannot_move_between_requests_or_skip_excluded_samples() -> Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join(RESULTS);
    ensure!(digest(&root.join(FILE))? == AUDITED);
    let study: Study = builds::read_bounded(&root, FILE, AUDITED, 256 << 20)?;
    let lock = &study.lock;
    let i = 21; // Scaled Spambase, Dense 1
    let run = &study.runs[i];
    let check = |probes| run.check_binding(&lock.plan, &study.binding, probes, None);
    check(&lock.probes[i])?;
    // Same calls, inputs, answers and workers. Only the public API changed.
    assert_eq!(
        lock.probes[i][0]["csv_sha256"],
        lock.probes[i + 1][0]["csv_sha256"]
    );
    assert!(check(&lock.probes[i + 1]).is_err());
    let mut changed = lock.probes[i].clone();
    changed[1]["fitted_sha256"] = lock.probes[0][1]["fitted_sha256"].clone();
    assert!(check(&changed).is_err());

    // Test schedule checks separately, even after an edit is rebound.
    let attempts = serde_json::to_value(&run.attempts)?;
    let replay = |v: Value| -> Result<Value> {
        let ledger: Ledger = serde_json::from_value(v)?;
        let bound = ledger.bind(&lock.plan, &study.binding, &lock.probes[i])?;
        bound.check_binding(&lock.plan, &study.binding, &lock.probes[i], None)?;
        Ok(bound.attempts.verify(&SIDES, 425 * 64, [None; 2])?.1)
    };
    assert_eq!(replay(attempts.clone())?["accepted_pairs"], 14);
    let mut clear = attempts.as_array().unwrap().clone();
    clear.retain(|a| a["accepted"] == true);
    for edit in 0..6 {
        let mut v = clear.clone();
        match edit {
            0 => v[0]["samples"][1]["timing"]["calls"] = json!(0),
            1 => v[7]["samples"][0]["timing"]["bins"][0][1] = json!(0),
            2 => v[2]["samples"].as_array_mut().unwrap().swap(0, 1),
            3 => v[8]["histogram"] = json!(false),
            4 => v[12]["samples"][1]["trial"]["peak_at_exit_bytes"] = json!(0),
            _ => v[9]["accepted"] = json!(false),
        }
        assert!(
            replay(Value::Array(v)).is_err(),
            "accepted clock edit {edit}"
        );
    }
    Ok(())
}
