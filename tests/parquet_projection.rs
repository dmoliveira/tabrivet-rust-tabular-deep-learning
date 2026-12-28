#![cfg(feature = "parquet")]

#[path = "../benchmarks/native/parquet_projection/fixture.rs"]
mod fixture;

use anyhow::Result;
use parquet::file::reader::{FileReader, SerializedFileReader};
use std::{
    fs::{self, File},
    io::{Read, Seek, SeekFrom},
    path::Path,
};
use tabrivet::{
    Config,
    data::{inspect, parquet::Projection},
};

// Independently sum the footer and the selected byte ranges from the
// standard unprojected file reader. Include both four-byte magic markers.
fn expected_bytes(path: &Path, width: usize) -> Result<u64> {
    let mut file = File::open(path)?;
    file.seek(SeekFrom::End(-8))?;
    let mut size = [0; 4];
    file.read_exact(&mut size)?;
    let reader = SerializedFileReader::new(file)?;
    assert_eq!(reader.num_row_groups(), 2);
    let mut bytes = u64::from(u32::from_le_bytes(size)) + 12;
    for group in reader.metadata().row_groups() {
        for chunk in &group.columns()[..width] {
            bytes += chunk.byte_range().1;
        }
    }
    Ok(bytes)
}

#[test]
fn projection_matches_csv_ids_labels_missing_values_and_actual_column_ranges() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let dir = tmp.path().join("example");
    fixture::generate(&dir, 273)?;
    let mut sizes = vec![];
    for (prefix, wide) in [("", false), ("wide-", true)] {
        let mut input = Projection::open(dir.join(format!("{prefix}train.parquet.toml")))?;
        let names = fixture::names(wide);
        assert_eq!(input.columns(), names);
        let mut csv = csv::Reader::from_path(dir.join("train.csv"))?;
        let mut rows = 0;
        for record in csv.records() {
            let expected = record?;
            let got = input.read()?.unwrap();
            assert_eq!(got.len(), names.len());
            assert!(
                got.iter().eq(expected.iter().take(names.len())),
                "row {rows}"
            );
            rows += 1;
        }
        assert_eq!(rows, 1092);
        assert!(input.read()?.is_none());
        assert!(input.read()?.is_none());
        let bytes = expected_bytes(&dir.join("train-0.parquet"), names.len())?
            + expected_bytes(&dir.join("train-1.parquet"), names.len())?;
        assert_eq!(input.bytes_fetched(), bytes);
        sizes.push(bytes);
    }
    assert!(sizes[0] < sizes[1]);
    let csv = inspect(&Config::load(&dir.join("model-csv.yaml"))?)?;
    let parquet = inspect(&Config::load(&dir.join("model-parquet.yaml"))?)?;
    assert_eq!(parquet.profile, csv.profile);
    assert_eq!(parquet.inputs.train.rows, csv.inputs.train.rows);
    assert_eq!(parquet.inputs.validation.rows, csv.inputs.validation.rows);
    Ok(())
}

#[test]
fn named_projection_preserves_order_and_rejects_invalid_layouts() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let dir = tmp.path().join("example");
    fixture::generate(&dir, 7)?;
    let path = dir.join("train.parquet.toml");
    let original = fs::read_to_string(&path)?;
    fs::write(
        &path,
        "columns = ['site', 'id', 'x']\nshards = ['train-0.parquet']\n",
    )?;
    let mut reader = Projection::open(&path)?;
    assert!(reader.read()?.unwrap().iter().eq(["", "0", ""]));
    assert!(
        reader
            .read()?
            .unwrap()
            .iter()
            .eq(["east,west", "1", "0.25"])
    );
    drop(reader);
    for bad in [
        original.replace("\"id\"", "\"absent\""),
        original.replace("\"id\"", "\"x\""),
        original.replace("train-1.parquet", "./train-0.parquet"),
        original.replace("train-1.parquet", "missing.parquet"),
        format!("{original}unknown = 2\n"),
        "columns = []\nshards = ['train-0.parquet']".into(),
        "columns = ['x']\nshards = []".into(),
    ] {
        fs::write(&path, bad)?;
        assert!(Projection::open(&path).is_err());
    }
    fs::write(
        &path,
        original.replace("train-1.parquet", "valid-0.parquet"),
    )?;
    let config = Config::load(&dir.join("model-parquet.yaml"))?;
    assert!(inspect(&config).is_err());
    fs::copy(dir.join("valid-0.parquet"), dir.join("copy.parquet"))?;
    fs::write(&path, original.replace("train-1.parquet", "copy.parquet"))?;
    assert!(
        inspect(&config)
            .unwrap_err()
            .to_string()
            .contains("duplicate Parquet shard")
    );
    fs::write(&path, &original)?;
    for bad in [
        &b"oops"[..],
        b"PAR1\xff\xff\xff\xffPAR1",
        b"PAR1\0\0\0\0PAR1",
    ] {
        fs::write(dir.join("train-0.parquet"), bad)?;
        assert!(Projection::open(&path).is_err());
    }
    Ok(())
}

#[test]
fn signed_annotations_are_numbers_but_dates_and_unsigned_ids_are_not() -> Result<()> {
    use parquet::{
        data_type::{BoolType, FloatType, Int32Type, Int64Type},
        file::writer::SerializedFileWriter,
        schema::parser::parse_message_type,
    };
    let tmp = tempfile::tempdir()?;
    let manifest = tmp.path().join("data.parquet.toml");
    let schema = parse_message_type(
        "message sample {
        REQUIRED INT64 id (INT_64);
        REQUIRED INT32 value (INTEGER(32,true));
        REQUIRED BOOLEAN flag;
        REQUIRED FLOAT amount;
        REQUIRED INT32 day (DATE);
        REQUIRED INT32 raw (UINT_32);
    }",
    )?;
    let file = File::create(tmp.path().join("sample.parquet"))?;
    let mut writer = SerializedFileWriter::new(file, schema.into(), Default::default())?;
    let mut group = writer.next_row_group()?;
    macro_rules! emit {
        ($kind:ty, $value:expr) => {{
            let mut column = group.next_column()?.unwrap();
            column.typed::<$kind>().write_batch(&[$value], None, None)?;
            column.close()?;
        }};
    }
    emit!(Int64Type, i64::MAX);
    emit!(Int32Type, -17);
    emit!(BoolType, true);
    emit!(FloatType, 0.125);
    emit!(Int32Type, 1024);
    emit!(Int32Type, -1);
    group.close()?;
    writer.close()?;
    fs::write(
        &manifest,
        "columns = ['id', 'flag', 'value', 'amount']\nshards = ['sample.parquet']\n",
    )?;
    let mut reader = Projection::open(&manifest)?;
    assert!(
        reader
            .read()?
            .unwrap()
            .iter()
            .eq(["9223372036854775807", "1", "-17", "0.125"])
    );
    for name in ["day", "raw"] {
        fs::write(
            &manifest,
            format!("columns = ['{name}']\nshards = ['sample.parquet']\n"),
        )?;
        assert!(Projection::open(&manifest).is_err());
    }
    Ok(())
}

#[test]
fn expansion_limits_reject_large_dictionary_values_without_returning_partial_rows() -> Result<()> {
    use parquet::{
        data_type::{ByteArray, ByteArrayType},
        file::writer::SerializedFileWriter,
        schema::parser::parse_message_type,
    };
    let tmp = tempfile::tempdir()?;
    let manifest = tmp.path().join("data.parquet.toml");
    fs::write(&manifest, "columns = ['s']\nshards = ['values.parquet']\n")?;
    for (size, count, message) in [
        (1024 * 1024 + 1, 1, "record exceeds"),
        (64 * 1024, 129, "batch exceeds"),
    ] {
        let file = File::create(tmp.path().join("values.parquet"))?;
        let schema = parse_message_type("message strings { REQUIRED BINARY s (UTF8); }")?;
        let mut writer = SerializedFileWriter::new(file, schema.into(), Default::default())?;
        let mut group = writer.next_row_group()?;
        let mut column = group.next_column()?.unwrap();
        let values = vec![ByteArray::from(vec![b'x'; size]); count];
        column
            .typed::<ByteArrayType>()
            .write_batch(&values, None, None)?;
        column.close()?;
        group.close()?;
        writer.close()?;
        let mut reader = Projection::open(&manifest)?;
        assert!(reader.read().unwrap_err().to_string().contains(message));
        assert!(reader.read().is_err());
    }
    Ok(())
}

#[cfg(all(feature = "train", not(feature = "torch")))]
mod recovery {
    use super::*;
    use serde_json::Value;
    use tabrivet::{
        Backend, Predictor,
        train::{Options, Status, resume, train},
    };

    fn parts(path: &Path) -> Result<(Value, Vec<u8>)> {
        let raw = fs::read(path)?;
        let start = u64::from_le_bytes(raw[..8].try_into()?) as usize + 8;
        Ok((
            serde_json::from_slice(&raw[8..start])?,
            raw[start..].to_vec(),
        ))
    }

    #[test]
    fn batches_cross_groups_and_resume_at_the_correct_shuffled_prefix() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let root = tmp.path();
        let dir = root.join("example");
        fixture::generate(&dir, 7)?;
        let csv = Config::load(&dir.join("model-csv.yaml"))?;
        let config = Config::load(&dir.join("model-parquet.yaml"))?;
        let reference_order = inspect(&csv)?;
        let projected = inspect(&config)?;
        let mut crossing = [false; 3];
        for epoch in 1..=3 {
            for batch in 1..=10 {
                let order = projected.preview_batch(&config.training, epoch, batch)?;
                assert_eq!(
                    order,
                    reference_order.preview_batch(&csv.training, epoch, batch)?
                );
                for (flag, boundary) in crossing.iter_mut().zip([7, 14, 21]) {
                    *flag |= order.row_ids.iter().any(|&id| id < boundary)
                        && order.row_ids.iter().any(|&id| id >= boundary);
                }
            }
        }
        assert_eq!(crossing, [true; 3]);
        let baseline = train(&csv, &root.join("csv"), None, Default::default())?;
        let full = train(&config, &root.join("full"), None, Default::default())?;
        assert_eq!(full.best, baseline.best);
        assert_eq!(full.last, baseline.last);
        // Input identities differ between formats. Every parameter and
        // optimizer byte, including the selected network, must agree.
        let expected = parts(&full.checkpoint)?;
        assert_eq!(expected.1, parts(&baseline.checkpoint)?.1);
        let predictions = |model: &Path, input: &Path, name: &str| -> Result<Vec<u8>> {
            let out = root.join(name);
            let model = Predictor::load(model, Backend::Cpu)?;
            assert_eq!(model.predict_csv(input, &out, 5)?, 14);
            Ok(fs::read(out)?)
        };
        let reference = predictions(
            &baseline.best_model.unwrap(),
            &csv.data.validation,
            "predicted.csv",
        )?;
        assert_eq!(
            reference,
            predictions(
                &full.best_model.unwrap(),
                &config.data.validation,
                "full.csv"
            )?
        );
        // Groups have seven rows. Blocks contain two three-row batches.
        // Restore within blocks straddling each group and shard boundary.
        for (step, shard, group, row) in [
            (1, 0, 0, 0),
            (3, 0, 0, 6),
            (5, 0, 1, 5),
            (7, 1, 0, 4),
            (9, 1, 1, 3),
        ] {
            let run = root.join(format!("stop-{step}"));
            let pause = train(
                &config,
                &run,
                None,
                Options {
                    max_steps: Some(step),
                    ..Default::default()
                },
            )?;
            assert_eq!(pause.status, Status::Paused);
            assert_eq!(pause.rows_in_epoch, step * 3);
            let head = parts(&pause.checkpoint)?.0;
            let meta: Value =
                serde_json::from_str(head["__metadata__"]["tabrivet"].as_str().unwrap())?;
            let cursor = &meta["progress"]["cursor"];
            let offset = cursor["offset"].as_u64().unwrap();
            assert_eq!(
                (offset >> 48, (offset >> 32) & 65535, offset as u32),
                (shard + 1, group, row)
            );
            assert_eq!(cursor["consumed"], 3);
            let end = resume(&run, None, Default::default())?;
            assert_eq!(end.rows_this_invocation, 84 - step * 3);
            assert_eq!(end.best, full.best);
            assert_eq!(parts(&end.checkpoint)?, expected);
            assert_eq!(
                reference,
                predictions(
                    &end.best_model.unwrap(),
                    &config.data.validation,
                    &format!("{step}.csv")
                )?
            );
        }
        Ok(())
    }

    #[test]
    fn reordered_replaced_and_changed_unprojected_bytes_fail_before_writes() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path().join("example");
        fixture::generate(&dir, 7)?;
        let config = Config::load(&dir.join("model-parquet.yaml"))?;
        let run = tmp.path().join("run");
        let report = train(
            &config,
            &run,
            None,
            Options {
                max_steps: Some(7),
                ..Default::default()
            },
        )?;
        let snapshot = || -> Result<_> {
            fs::read_dir(&run)?
                .map(|f| {
                    let f = f?;
                    Ok((f.file_name(), fs::read(f.path())?))
                })
                .collect::<Result<std::collections::BTreeMap<_, _>>>()
        };
        let prior = snapshot()?;
        let reject = || -> Result<()> {
            let error = resume(&run, None, Default::default()).unwrap_err();
            assert!(
                format!("{error:#}").contains("changed since checkpoint"),
                "{error:#}"
            );
            assert_eq!(snapshot()?, prior);
            Ok(())
        };
        let path = &config.data.train;
        let original = fs::read_to_string(path)?;
        fs::write(
            path,
            original
                .replace("train-0", "swap")
                .replace("train-1", "train-0")
                .replace("swap", "train-1"),
        )?;
        reject()?;
        fs::write(path, original.replace("\"id\"", "\"unused1\""))?;
        reject()?;
        fs::write(path, original)?;
        for name in ["train-0.parquet", "valid-0.parquet"] {
            let path = dir.join(name);
            let good = fs::read(&path)?;
            fs::copy(dir.join("train-1.parquet"), &path)?;
            assert!(resume(&run, None, Default::default()).is_err());
            assert_eq!(snapshot()?, prior);
            fs::write(&path, &good)?;
            let reader = SerializedFileReader::new(File::open(&path)?)?;
            let offset = reader.metadata().row_group(0).column(7).byte_range().0;
            drop(reader);
            let mut changed = good.clone();
            changed[offset as usize] ^= 1;
            fs::write(&path, changed)?;
            reject()?;
            fs::write(&path, good)?;
        }
        assert!(report.checkpoint.exists());
        assert_eq!(
            resume(&run, None, Default::default())?.status,
            Status::Completed
        );
        Ok(())
    }
}
