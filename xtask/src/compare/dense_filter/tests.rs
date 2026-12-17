use super::*;
use crate::compare::{calls::Ledger, trials};
use std::fs;

// At the strict flag boundaries, with a fresh pair for every slot.
fn schedule(over: u64) -> Vec<Value> {
    let mut attempts = Vec::new();
    let schedule = trials::schedule(&MODES).collect::<Vec<_>>();
    for histogram in [false, true] {
        for pair in schedule.as_chunks::<2>().0 {
            let samples = pair.map(|(round, mode)| {
                let side = usize::from(mode == "within");
                let delta = if side == 0 { 0 } else { over };
                let ns = [100, 105][side] + delta;
                let peak = [1 << 20, 2 << 20][side] + delta;
                json!({
                    "trial":{"round":round,"mode":mode,"wall_seconds":1.0,"peak_at_exit_bytes":peak},
                    "timing":{"calls":3602,"load_ns":1,"setup_ns":1,"first_ns":1,
                        "elapsed_ns":ns*3602,"buffer_bytes":ID_BYTES[side],
                        "bins":if histogram { vec![[ns,3602]] } else { vec![] }}
                })
            });
            attempts.push(
                json!({"histogram":histogram, "accepted":true,"round":pair[0].0,
                "samples":samples,"busy":[],"waits":0}),
            );
        }
    }
    attempts
}

#[test]
fn flags_require_strict_increases_and_complete_peak_observations() -> Result<()> {
    let analyze = |rows: &[Value]| -> Result<_> {
        let attempts: Ledger = serde_json::from_value(json!(rows))?;
        let (stats, _) = attempts.verify(&MODES, 3602, ID_BYTES.map(Some))?;
        Ok(stats.shopper_costs(ID_BYTES))
    };
    for (over, flag) in [(0, false), (1, true)] {
        let mut rows = schedule(over);
        assert_eq!(
            analyze(&rows)?["flags"],
            json!({"warm":flag,"p99":flag,"peak":flag})
        );
        rows[2]["samples"][0]["trial"]["peak_at_exit_bytes"] = Value::Null;
        let partial = analyze(&rows)?;
        assert_eq!(partial["flags"]["peak"], Value::Null);
        assert_eq!(partial["peak_mib"], Value::Null);
        assert_eq!(partial["peak_bytes"][1], json!([1048576, null]));
    }
    Ok(())
}

#[test]
fn bind_both_answers_worker_plan_warmups_and_raw_log() -> Result<()> {
    let plan = json!({"k":50});
    let worker = "0".repeat(64);
    let outputs = [json!("after"), json!("within")];
    let mut rows = schedule(0);
    let dir = tempfile::tempdir()?;
    let log = ledger(dir.path(), 0);
    let save = |rows: &[Value]| {
        fs::write(
            &log,
            rows.iter().map(|r| format!("{r}\n")).collect::<String>(),
        )
    };
    save(&rows)?;
    let attempts = Ledger::read(&log)?;
    let mut run = attempts.bind(&plan, &worker, &outputs)?;
    run.check_binding(&plan, &worker, &outputs, Some(log.clone()))?;
    // A killed collector can leave a syntactically valid but unfinished line.
    let file = fs::OpenOptions::new().write(true).open(&log)?;
    file.set_len(file.metadata()?.len() - 1)?;
    assert!(Ledger::read(&log).is_err());
    file.set_len((32 << 20) + 1)?;
    assert!(Ledger::read(&log).is_err());
    drop(file);
    assert!(
        run.check_binding(&json!({"k":5}), &worker, &outputs, None)
            .is_err()
    );
    assert!(
        run.check_binding(&plan, &"1".repeat(64), &outputs, None)
            .is_err()
    );
    let mut swapped = outputs.clone();
    swapped.swap(0, 1);
    assert!(run.check_binding(&plan, &worker, &swapped, None).is_err());
    rows[0]["samples"][1]["timing"]["first_ns"] = json!(2);
    save(&rows)?;
    assert!(
        run.check_binding(&plan, &worker, &outputs, Some(log.clone()))
            .is_err()
    );
    run.attempts = Ledger::read(&log)?;
    assert!(run.check_binding(&plan, &worker, &outputs, None).is_err());
    Ok(())
}

#[test]
fn guard_replay_includes_failed_attempts_in_the_slot_deadline() -> Result<()> {
    let check = |rows: &[Value]| -> Result<_> {
        let log: Ledger = serde_json::from_value(json!(rows))?;
        let (_, report) = log.verify(&MODES, 3602, ID_BYTES.map(Some))?;
        Ok(report)
    };
    let mut rows = schedule(0);
    // The last throughput pair is rejected after both sides. A second
    // attempt loses only its first side. All three processes count.
    for busy in ["cargo", "rustc"] {
        let mut overlap = rows[6].clone();
        overlap["busy"] = json!([busy]);
        overlap["accepted"] = false.into();
        rows.insert(6, overlap);
    }
    rows[7]["samples"][1] = Value::Null;
    rows[6]["waits"] = json!(2000);
    rows[7]["waits"] = json!(1500);
    rows[8]["waits"] = json!(96);
    rows[9]["waits"] = json!(3599);
    let report = check(&rows)?;
    assert_eq!(
        report,
        json!({"waits":7195,"processes":31,"accepted_pairs":14,"rejected_attempts":2})
    );
    for (index, key, value) in [
        (8, "waits", json!(97)),
        (7, "waits", json!(usize::MAX)),
        (7, "busy", json!([])),
        (6, "busy", json!(["unknown"])),
        (6, "accepted", json!(true)),
        (8, "histogram", json!(true)),
        (9, "round", json!(1)),
    ] {
        let mut broken = rows.clone();
        broken[index][key] = value;
        assert!(check(&broken).is_err(), "attempt {index}, {key}");
    }
    for index in [0, 6, 7, 8, 9, 15] {
        let mut broken = rows.clone();
        broken[index]["samples"][0]["timing"]["calls"] = json!(3601);
        assert!(check(&broken).is_err(), "wrong call count at {index}");
        let mut broken = rows.clone();
        broken[index]["samples"][0]["trial"]["mode"] = json!("other");
        assert!(check(&broken).is_err(), "wrong mode at {index}");
    }
    assert!(check(&rows[1..]).is_err());
    assert!(check(&rows[..15]).is_err());
    rows.push(rows[15].clone());
    assert!(check(&rows).is_err());
    Ok(())
}
