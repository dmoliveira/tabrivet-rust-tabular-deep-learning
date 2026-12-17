use super::*;

fn archive() -> Result<Study> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join(RESULTS);
    ensure!(digest(&root.join(FILE))? == AUDITED);
    builds::read_bounded(&root, FILE, AUDITED, 8 << 20)
}

#[test]
fn selection_excludes_test_answers_and_binds_each_calibration_to_one_model() -> Result<()> {
    let mut study = archive()?;
    let lock = study.lock()?;
    assert_eq!(sha256(lock.as_slice())?, study.lock_sha256);
    study.cases[0].test = None;
    assert_eq!(study.lock()?, lock);
    assert_ne!(study.binding()?, study.binding);
    let id = &study.plan["datasets"][0]["calibration"]["sha256"];
    let id = id.as_str().unwrap();
    study.cases[0].check_temperature(id, 450)?;
    let selection = &study.plan["datasets"][0]["inputs"]["validation"]["sha256"];
    assert!(
        study.cases[0]
            .check_temperature(selection.as_str().unwrap(), 450)
            .is_err()
    );
    // Both sidecars are valid and fitted on the same rows. Swapping them
    // still fails, independently of the prior lock check.
    let (first, rest) = study.cases.split_at_mut(1);
    std::mem::swap(&mut first[0].temperature, &mut rest[0].temperature);
    assert!(first[0].check_temperature(id, 450).is_err());
    assert_ne!(study.lock()?, lock);
    Ok(())
}

#[test]
fn only_complete_measured_pairs_count_but_all_attempts_must_match() -> Result<()> {
    let mut study = archive()?;
    let case = &study.cases[0];
    let input = &study.plan["datasets"][0]["inputs"]["validation"];
    let replay = |w: &serving::Workload| w.verify(case, input, 1, None);
    let original = replay(&study.workloads[0])?;
    let mut rounds = json!(study.workloads[0])["rounds"].take();
    let mut prefix = rounds[1][0].clone();
    prefix["accepted"] = json!(false);
    prefix["busy"] = json!(["rustc"]);
    prefix["samples"][1] = Value::Null;
    for round in &mut rounds.as_array_mut().unwrap()[1..] {
        for sample in round[0]["samples"].as_array_mut().unwrap() {
            sample["serial"] = json!(sample["serial"].as_u64().unwrap() + 1);
        }
    }
    rounds[1].as_array_mut().unwrap().insert(0, prefix);
    let run = |r: &Value| replay(&serde_json::from_value(json!({"rounds":r}))?);
    let retried = run(&rounds)?;
    assert_eq!(retried["discarded_commands"], 1);
    assert_eq!(retried["p99_us"], original["p99_us"]);
    assert_eq!(retried["flags"], original["flags"]);
    // Missing exit counters in the warm-up and discarded prefix are fine.
    for round in [0, 1] {
        rounds[round][0]["samples"][0]["process"]["peak_rss_bytes"] = Value::Null;
    }
    assert_eq!(run(&rounds)?, retried);
    rounds[1][1]["samples"][0]["process"]["peak_rss_bytes"] = Value::Null;
    let partial = run(&rounds)?;
    assert!(partial["peak_mib"].is_null() && partial["flags"]["peak"].is_null());
    assert_eq!(partial["p99_us"], original["p99_us"]);
    rounds[1][0]["samples"][0]["model_sha256"] = json!(study.cases[1].training.model_sha256);
    assert!(run(&rounds).is_err());
    study.workloads.swap(0, 1);
    assert!(replay(&study.workloads[0]).is_err());
    Ok(())
}
