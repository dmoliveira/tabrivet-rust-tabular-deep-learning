use anyhow::Result;
use std::{
    fs::File,
    io::{BufWriter, Write},
};
use tabrivet::data::{CsvFolds, MissingLink};

#[test]
fn distinct_key_and_byte_limits_apply_to_shared_spaces_and_audits() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("limits.csv");
    {
        let mut out = BufWriter::new(File::create(&path)?);
        writeln!(out, "src,dst")?;
        for i in 0..=262_144 {
            writeln!(out, "{},k{i}", if i % 2 == 0 { "A" } else { "B" })?;
        }
        out.flush()?;
    }
    let plan = CsvFolds::from_csv(&path, "src", 2, 0)?;
    assert!(
        plan.audit_shared_links(&[&["dst"]], MissingLink::Reject)
            .unwrap_err()
            .to_string()
            .contains("linked index exceeds")
    );
    assert!(
        CsvFolds::from_linked_csv_with_spaces(
            &path, "src", &[&["dst"]], MissingLink::Reject, 2, 0,
        )
        .unwrap_err()
        .to_string()
        .contains("linked index exceeds")
    );
    {
        let mut out = BufWriter::new(File::create(&path)?);
        writeln!(out, "src,dst")?;
        let suffix = "x".repeat(251);
        for i in 0..=65_536 {
            writeln!(
                out,
                "{},{i:05x}{suffix}",
                if i % 2 == 0 { "A" } else { "B" }
            )?;
        }
        out.flush()?;
    }
    let plan = CsvFolds::from_csv(&path, "src", 2, 0)?;
    assert!(
        plan.audit_shared_links(&[&["dst"]], MissingLink::Reject)
            .unwrap_err()
            .to_string()
            .contains("linked index exceeds")
    );
    assert!(
        CsvFolds::from_linked_csv_with_spaces(
            &path, "src", &[&["dst"]], MissingLink::Reject, 2, 0,
        )
        .unwrap_err()
        .to_string()
        .contains("linked index exceeds")
    );
    Ok(())
}
