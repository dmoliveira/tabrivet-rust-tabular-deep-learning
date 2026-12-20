use super::*;
use serde_json::Value;
use std::process::Command;

#[test]
fn delayed_labels_accept_integer_ticks_and_a_portable_csv() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("arrivals.csv");
    let cli = || {
        Command::new(env!("CARGO_BIN_EXE_tabrivet"))
            .env("TABRIVET_DATA_ROOT", dir.path())
            .args([
                "audit-labels",
                "@data/arrivals.csv",
                "--origin",
                "purchased",
                "--available",
                "arrived",
                "--target",
                "late",
                "--time-order",
                "integer",
                "--validation-start",
                "-2",
                "--test-start",
                "10",
            ])
            .output()
    };
    fs::write(
        &input,
        "late,purchased,arrived\n1,-3,-2\n0,-2,9\n1,9,010\n1,10,10\n,8,\n",
    )?;
    let result = cli()?;
    assert!(result.status.success(), "{result:?}");
    let report: Value = serde_json::from_slice(&result.stdout)?;
    assert_eq!(report["fit"]["excluded"]["positives"], 1);
    assert_eq!(report["validation"]["visible"]["positive_rate"], 0.);
    assert_eq!(report["validation"]["eventual"]["positive_rate"], 0.5);
    assert_eq!(report["validation"]["unobserved"], 1);
    assert_eq!(report["test"]["visible"]["rows"], 1);
    assert!(report["test"]["excluded"]["positive_rate"].is_null());
    fs::write(&input, "late,purchased,arrived\n0,1,2\n1,3,2\n")?;
    let rejected = cli()?;
    assert!(!rejected.status.success() && rejected.stdout.is_empty());
    assert!(String::from_utf8_lossy(&rejected.stderr).contains("data row 2"));
    Ok(())
}
