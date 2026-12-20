use super::*;
use crate::compare::calls::Ledger;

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
