use super::*;
use crate::config::{Data, FORMAT, Training};
use proptest::prelude::*;
use std::fs;

fn example(dir: &Path, rows: impl AsRef<[u8]>) -> Config {
    let data = Data {
        train: dir.join("a.csv"),
        validation: dir.join("b.csv"),
    };
    fs::write(&data.train, rows).unwrap();
    fs::write(&data.validation, "y,x\n99,999999\n").unwrap();
    Config {
        version: FORMAT,
        data,
        schema: Schema::new(Task::Regression, "y", vec!["x".into()]),
        model: Model::default(),
        training: Training::default(),
    }
}

#[test]
fn training_statistics_ignore_validation_and_keep_missing_indicators() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let c = example(dir.path(), "x,y\n1,7\n3,7\n,7\nNA,7\nnull,7");
    let scan = inspect(&c)?;
    assert_eq!(scan.profile.columns[0], Scale { mean: 2., std: 1. });
    assert_eq!(scan.profile.target.std, 1.);
    let mut xs = vec![];
    batches(&c.data.train, &scan.profile, true, 2, |b| {
        xs.extend_from_slice(&b.x);
        Ok(())
    })?;
    assert_eq!(xs, [-1., 0., 1., 0., 0., 1., 0., 1., 0., 1.]);
    scan.inputs.verify(&c, |_| Ok(()))?;
    fs::write(&c.data.validation, "x,y\n3,5\n")?;
    assert!(scan.inputs.verify(&c, |_| Ok(())).is_err());
    Ok(())
}

#[test]
fn rejects_invalid_rows_and_oversized_records() -> Result<()> {
    let dir = tempfile::tempdir()?;
    for bad in [
        "x,x,y\n1,2,3",
        "x,y\n1",
        "x,y\n10,NaN",
        "x,y\ninf,1",
        "x,y\n,1",
        "x,y\n1,",
        "x,y",
        "z,y\n1,2",
        "x,y\n1,2,3",
    ] {
        assert!(inspect(&example(dir.path(), bad)).is_err(), "{bad}");
    }
    assert!(inspect(&example(dir.path(), b"x,y\n\xc2,\xa1")).is_err());
    let long = format!("x,y\n{},1", "2".repeat(1024 * 1024 + 1));
    assert!(inspect(&example(dir.path(), long)).is_err());
    let mut config = example(dir.path(), "x,y\n1,2.0000000001\n0,0\n1,1");
    config.schema.task = Task::Binary;
    assert!(inspect(&config).is_err());
    Ok(())
}

#[test]
fn counts_must_be_nonnegative_integers_before_float32_conversion() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut c = example(dir.path(), "x,y\n2,0\n3,16777216\n");
    c.schema.task = Task::Poisson;
    assert_eq!(inspect(&c)?.profile.target.mean, 8_388_608.);
    for value in ["-1", "0.1", "2.000000001", "16777217", "NaN", "inf", ""] {
        fs::write(&c.data.validation, format!("x,y\n0,{value}\n"))?;
        assert!(inspect(&c).is_err(), "{value}");
    }
    Ok(())
}

#[test]
fn field_across_buffers_keeps_offsets() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let rows = format!(
        "x,notes,y\r\n1,\"{},more\nwords\",2\r\n4,ok,3",
        "a".repeat(200_000)
    );
    let c = example(dir.path(), rows);
    let scan = inspect(&c)?;
    scan.inputs.verify(&c, |_| Ok(()))?;
    assert_eq!(scan.inputs.train.rows, 2);
    assert_eq!(scan.profile.columns[0].mean, 2.5);
    Ok(())
}

#[test]
fn categorical_levels_are_training_only_and_encoded_as_one_projection() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut c = example(dir.path(), "x,city,y\n1,Lima,1\n2,Lima,2\n3,東京,3\n4,,4\n");
    c.schema.categorical.push("city".into());
    c.schema.min_frequency = Some(2);
    fs::write(&c.data.validation, "city,x,y\nOther,3,2\n東京,2,4\n,1,1\n")?;
    let p = inspect(&c)?.profile;
    let vocab = &p.vocabularies[0];
    assert_eq!(vocab.id(Some("Other")), None);
    assert_eq!(vocab.id(Some("東京")), Some(1));
    assert_eq!(vocab.id(Some("Lima")), Some(2));
    assert_eq!(vocab.id(None), Some(0));
    let mut encoded = vec![];
    batches(&c.data.validation, &p, true, 2, |batch| {
        for row in batch.x.chunks_exact(p.inputs()) {
            encoded.push(row[2..].to_vec());
        }
        Ok(())
    })?;
    assert_eq!(encoded, [[0., 0., 0.], [0., 1., 0.], [1., 0., 0.]]);
    c.schema.categorical.push("y".into());
    assert!(c.validate().is_err());
    Ok(())
}

#[test]
fn sorted_query_merge_rejects_leakage_no_signal_and_oversized_groups() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut c = example(dir.path(), "q,x,y\nb,1,0\nb,3,1\nd,4,2\nd,6,3\n");
    c.schema.task = Task::Ranking;
    c.schema.group = Some("q".into());
    for bad in [
        "a,1,1\nc,2,2\nd,1,3\n", // late shared ID
        "c,1,1\na,1,0\n",
        ",1,1\n",
        "z,1,0\n",
        "a,1,1.5\n",
        "a,1,32\n",
    ] {
        fs::write(&c.data.validation, format!("q,x,y\n{bad}"))?;
        assert!(inspect(&c).is_err(), "{bad}");
    }
    fs::write(&c.data.validation, "q,x,y\na,1,1\nc,2,0\ne,3,1\n")?;
    assert_eq!(inspect(&c)?.inputs.validation.groups, Some(3));
    c.training.batch_size = 1;
    assert!(inspect(&c).is_err());
    c.training.batch_size = 5;
    fs::write(&c.data.train, "q,x,y\nb,1,1\nb,3,1\n")?;
    assert!(inspect(&c).is_err());
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]
    #[test]
    fn every_record_appears_once_and_restart_preserves_order(
        n in 1usize..120, size in 1usize..20, blocks in 1usize..12, stop in 0usize..50, seed in any::<u64>()
    ) {
        use std::fmt::Write;
        let dir = tempfile::tempdir().unwrap();
        let mut csv = String::from("x,y");
        for i in 0..n { write!(csv, "\r\n\"{}\",{i}", 3*i).unwrap(); }
        let c = example(dir.path(),csv);
        let scan = inspect(&c).unwrap();
        let settings = Training {batch_size:size,shuffle_batches:blocks,seed,..c.training};
        let mut shuffle = Batch::default();
        let mut collect = |cursor| {
            let mut epoch = Epoch::new(&c.data.train,&scan.profile,&settings,3,cursor,&mut shuffle).unwrap();
            let mut results = vec![];
            while let Some((b,cursor)) = epoch.next().unwrap() {
                results.push((b.y.clone(),cursor));
            }
            results
        };
        let full = collect(Cursor::default());
        let split = stop % (full.len()+1);
        let cursor = if split==0 {Cursor::default()} else {full[split-1].1};
        prop_assert_eq!(cursor.rows(), (split*size).min(n) as u64);
        prop_assert_eq!(collect(cursor), full[split..].to_vec());
        let mut ids: Vec<_> = full.iter().flat_map(|b| b.0.iter().map(|x| *x as usize)).collect();
        ids.sort_unstable();
        prop_assert_eq!(ids, (0..n).collect::<Vec<_>>());
    }
}

#[test]
#[ignore = "requires the pinned Lean toolchain"]
fn lean_cursor_spec_matches_rust() -> Result<()> {
    let out = std::process::Command::new("lean")
        .current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("proofs"))
        .args(["--run", "Batch.lean"])
        .output()
        .context("install Lean or put lean on PATH")?;
    ensure!(
        out.status.success(),
        "Lean failed\n{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let text = std::str::from_utf8(&out.stdout)?;
    ensure!(text.lines().count() == 2256, "incomplete proof fixture");
    for line in text.lines() {
        let values: Vec<u64> = line
            .split_ascii_whitespace()
            .map(str::parse)
            .collect::<Result<_, _>>()?;
        let [base, used, width, n, want_base, want_used] = values[..] else {
            anyhow::bail!("malformed Lean row")
        };
        let c = Cursor {
            offset: 99,
            block_start: base,
            consumed: used.try_into()?,
        };
        let (end, next) = c.advance(width.try_into()?, n.try_into()?, 127);
        assert_eq!(next.rows(), base + end as u64);
        assert_eq!(next.block_start, want_base);
        assert_eq!(next.consumed as u64, want_used);
        assert_eq!(next.offset, if want_used == 0 { 127 } else { 99 });
    }
    Ok(())
}
