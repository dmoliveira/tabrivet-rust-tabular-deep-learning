use super::*;
use crate::compare::calls::Ledger;

#[test]
fn keep_the_short_batch_and_match_capacities_to_the_original_allocation_study() -> Result<()> {
    let archive = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join(RESULTS);
    let allocations = class_session::verified(&archive)?;
    let cases = allocations["cases"].as_array().unwrap();
    let work = schedule();
    assert_eq!(work.len(), cases.len());
    let (mut calls, mut rows) = (0, 0);
    for (w, c) in work.iter().zip(cases) {
        let spec = serde_json::to_value(w)?;
        for key in [
            "dataset",
            "mode",
            "rows",
            "k",
            "route",
            "batch",
            "buffer_bytes",
        ] {
            assert_eq!(spec[key], c[key], "{key}");
        }
        assert_eq!(w.calls_per_pass, c["calls"].as_u64().unwrap() as usize);
        assert!(w.passes * w.calls_per_pass >= 512);
        calls += 12 * w.passes * w.calls_per_pass;
        rows += 12 * w.passes * w.rows;
    }
    assert_eq!((calls, rows), (10_442_880, 90_735_984));
    Ok(())
}

#[test]
fn no_owned_setup_and_never_infer_a_missing_peak_or_a_zero_tick_percentage() -> Result<()> {
    let w = &schedule()[79]; // Scaled Digits has only 364 rows at a cap of 512.
    let probes = SIDES.map(|api| json!({"output":{"api":api,"top_sha256":"same"}}));
    let mut entries = vec![];
    for histogram in [false, true] {
        for round in 0..=6 {
            let mut samples = SIDES.map(|mode| {
                let session = mode == "session";
                let bins = if histogram {
                    vec![[0, 507], [200, 5]]
                } else {
                    vec![]
                };
                json!({"output":probes[usize::from(session)]["output"],
                    "trial":{"round":round,"mode":mode,"wall_seconds":0.1,
                    "peak_at_exit_bytes":if session {3<<20} else {2<<20}},
                    "timing":{"load_ns":21,"first_ns":8,"setup_ns":session.then_some(100+round),
                    "buffer_bytes":session.then_some(1608),"calls":512,
                    "elapsed_ns":if session {900_000} else {1_000_000},"bins":bins}})
            });
            if round != 0 && round % 2 == 0 {
                samples.reverse();
            }
            entries.push(json!({"round":round,"histogram":histogram,"waits":0,
                "busy":[],"accepted":true,"samples":samples}));
        }
    }
    let replay = |data: &[Value]| -> Result<Value> {
        let ledger: Ledger = serde_json::from_value(json!(data))?;
        let bound = ledger.bind(&Value::Null, "test", &probes)?;
        w.replay(&bound, &probes)
    };
    let r = replay(&entries)?;
    assert_eq!(r["qualified"], true);
    let m = &r["metrics"];
    assert_eq!(m["rows_per_second"]["previous"], 186_368_000.);
    assert_eq!(m["session_setup_ns"]["median"], 103.5);
    assert_eq!(m["zero_ticks"], json!([3042, 3042]));
    assert_eq!(m["p99_change_percent"], Value::Null);
    let mut retry = entries.clone();
    retry.insert(0, entries[0].clone());
    retry[0]["accepted"] = false.into();
    retry[0]["busy"] = json!(["rustc"]);
    retry[0]["samples"][1] = Value::Null;
    assert_eq!(replay(&retry)?["guard"]["processes"], 29);
    for i in [0, 1, 14] {
        // rejected, warm-up, measured
        let mut bad = retry.clone();
        bad[i]["samples"][0]["output"]["top_sha256"] = "changed".into();
        assert!(replay(&bad).is_err());
    }
    for (side, key, value) in [
        (0, "setup_ns", json!(1)),
        (1, "setup_ns", Value::Null),
        (0, "buffer_bytes", json!(1608)),
        (1, "buffer_bytes", json!(1632)),
    ] {
        let mut bad = entries.clone();
        bad[0]["samples"][side]["timing"][key] = value;
        assert!(replay(&bad).is_err());
    }
    entries[3]["samples"][1]["trial"]["peak_at_exit_bytes"] = Value::Null;
    let r = replay(&entries)?;
    assert_eq!(r["qualified"], false);
    assert_eq!(r["metrics"]["flags"]["peak"], Value::Null);
    assert_eq!(calls::batch_decision(&[r], 0)["peak_unavailable"], 1);
    Ok(())
}
