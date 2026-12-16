use super::*;
use crate::Task;
use std::fs;

const UNIT: Scale = Scale { mean: 0., std: 1. };

#[test]
fn interleaved_pages_use_record_positions_and_their_own_fold() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let input = tmp.path().join("data.csv");
    // The quoted newline is not another record. Both groups span several
    // pages and an incomplete final page for each output width.
    let n = 1501;
    fs::write(
        &input,
        format!("id,note\r\n{}", "\"a,b\",\"1\n2\"\r\nz,3\r\n".repeat(n)),
    )?;
    let plan = CsvFolds::from_csv(&input, "id", 2, 42)?;
    let first = plan.plan().fold("a,b").unwrap();
    for classes in [3, 256] {
        let mut schema = Schema::new(Task::Multiclass, "y", vec!["x".into()]);
        schema.classes = Some(classes);
        let mut spool = Spool::new(tmp.path(), &schema)?;
        for fold in 0..2 {
            let mut logits = vec![0.; classes];
            for i in 0..n {
                let best = (2 * i + usize::from(fold != first)) % classes;
                logits[best] = 8.;
                spool.append(&logits)?;
                logits[best] = 0.;
            }
            spool.seal(n as u64, UNIT)?;
        }
        let out = spool.publish(tmp.path(), &plan, &schema, || Ok(()))?;
        let mut reader = csv::Reader::from_path(&out.path)?;
        let mut count = 0;
        for (i, row) in reader.records().enumerate() {
            let row = row?;
            assert_eq!(row.len(), classes + 3);
            assert_eq!(row[0].parse::<usize>()?, i + 1);
            assert_eq!(row[1].parse::<usize>()?, first ^ (i % 2));
            assert_eq!(row[2].parse::<usize>()?, i % classes);
            assert!(row[3 + i % classes].parse::<f64>()? > 0.9);
            count += 1;
        }
        assert_eq!(count, 2 * n);
        drop(reader);
        fs::remove_file(out.path)?;
    }
    Ok(())
}

#[test]
fn changed_source_cancellation_and_short_folds_cannot_publish() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let path = tmp.path();
    let input = path.join("data.csv");
    let output = path.join("out-of-fold.csv");
    let original = "id,x\na,1\nb,2\n";
    fs::write(&input, original)?;
    let plan = CsvFolds::from_csv(&input, "id", 2, 42)?;
    let schema = Schema::new(Task::Regression, "y", vec!["x".into()]);
    let make = || -> Result<_> {
        let mut spool = Spool::new(path, &schema)?;
        for value in [5., 8.] {
            spool.append(&[value])?;
            spool.seal(1, UNIT)?;
        }
        Ok(spool)
    };
    let mut short = Spool::new(path, &schema)?;
    short.append(&[0.])?;
    assert!(short.seal(2, UNIT).is_err());
    drop(short);
    fs::write(&input, "id,x\na,2\nb,1\n")?;
    let error = make()?
        .publish(path, &plan, &schema, || Ok(()))
        .unwrap_err();
    assert!(error.to_string().contains("changed since planning"));
    fs::write(&input, original)?;
    let result = make()?.publish(path, &plan, &schema, || anyhow::bail!("stop"));
    assert_eq!(result.unwrap_err().to_string(), "stop");
    assert!(!output.exists());
    assert_eq!(fs::read_dir(path)?.count(), 1);
    fs::write(&output, "previous")?;
    assert!(make()?.publish(path, &plan, &schema, || Ok(())).is_err());
    assert_eq!(fs::read_to_string(output)?, "previous");
    Ok(())
}
