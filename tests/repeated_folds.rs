//! Invented, interleaved readings. No model files or training feature required.
use anyhow::Result;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeSet,
    fs,
    path::{Path, PathBuf},
};
use tabrivet::{
    FoldExport,
    data::repeated::{Export, Plan},
};

const IDS: &[u8] = b"abcdefghbcdghbdd";
const MODELS: [&str; 4] = ["base", "A", "B", "C"];
const LOSERS: [&[u8]; 4] = [b"", b"h", b"ab", b"cde"];

fn plan(repeats: &[u64]) -> Plan<'_> {
    Plan {
        group: "item",
        target: "y",
        reference: "base",
        candidates: &["C", "A", "B"],
        repeats,
    }
}

fn sha(text: &str) -> String {
    hex::encode(Sha256::digest(text.as_bytes()))
}

fn write(dir: &Path, mut meta: Value, rows: &[String]) -> Result<()> {
    let text = format!("source_row,fold,prediction\n{}\n", rows.join("\n"));
    meta["out_of_fold"] =
        json!({"path":"historic/out-of-fold.csv","rows":16,"bytes":text.len(),"sha256":sha(&text)});
    fs::write(dir.join("out-of-fold.csv"), text)?;
    fs::write(dir.join("report.json"), serde_json::to_vec(&meta)?)?;
    Ok(())
}

fn save(root: &Path, repeat: usize, model: usize, different_split: bool) -> Result<PathBuf> {
    let dir = root.join(format!("{}-{repeat}", MODELS[model]));
    fs::create_dir_all(&dir)?;
    let mut source = "item,y,note\n".to_owned();
    let mut parts = vec![source.clone(); 4];
    let mut groups = vec![BTreeSet::new(); 4];
    let mut counts = [0; 4];
    let mut rows = Vec::new();
    for (i, &item) in IDS.iter().enumerate() {
        let j = (item - b'a') as usize;
        let part = match (repeat + usize::from(different_split)) % 3 {
            0 => j % 4,
            1 => j / 2,
            _ => (j ^ (j / 4)) % 4,
        };
        let y = 100 + i as i32;
        let line = format!("{},{y},\"two\nlines\"\n", char::from(item));
        source.push_str(&line);
        parts[part].push_str(&line);
        groups[part].insert(item);
        counts[part] += 1;
        let sign = if model == 0 {
            0
        } else if LOSERS[model].contains(&item) {
            -1
        } else {
            1
        };
        // Alternate signs within each row across repeats: taking the error
        // of a mean prediction would give a different answer.
        let err = (3 - sign * (repeat % 3) as i32)
            * if (repeat + i).is_multiple_of(2) {
                1
            } else {
                -1
            };
        rows.push(format!("{},{part},{}", i + 1, y + err));
    }
    fs::write(root.join("input.csv"), &source)?;
    let folds: Vec<_> = (0..4)
        .map(|i| {
            json!({"fold":i, "outer":{
        "rows": counts[i], "groups":groups[i].len(), "sha256":sha(&parts[i])}})
        })
        .collect();
    let meta = json!({
        "group":"item","split_seed":repeat%3,"training_seed":90+model,
        "source":{"rows":16,"groups":8,"sha256":sha(&source)},
        "folds":folds, "pooled":{"kind":"regression","rows":16,"rmse":3.,"mae":3.,"r2":null}
    });
    rows.rotate_left(2 * model + 1);
    if model.is_multiple_of(2) {
        rows.reverse();
    }
    write(&dir, meta, &rows)?;
    Ok(dir)
}

fn bindings(dirs: &[PathBuf]) -> Vec<Export<'_>> {
    dirs.iter()
        .enumerate()
        .map(|(i, run)| Export {
            model: MODELS[i % 4],
            repeat: (i / 4) as u64,
            target: "y",
            run,
        })
        .collect()
}

fn fixture(root: &Path, n: usize) -> Result<Vec<PathBuf>> {
    (0..4 * n)
        .map(|i| save(root, i / 4, i % 4, false))
        .collect()
}

fn read(dir: &Path) -> Result<(Value, Vec<String>)> {
    let meta = serde_json::from_slice(&fs::read(dir.join("report.json"))?)?;
    let rows = fs::read_to_string(dir.join("out-of-fold.csv"))?
        .lines()
        .skip(1)
        .map(str::to_owned)
        .collect();
    Ok((meta, rows))
}

#[test]
fn average_losses_within_readings_then_items() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path();
    let dirs = fixture(root, 9)?;
    let input = root.join("input.csv");
    let mut first = None;
    for n in [3, 6, 9] {
        let mut exports = bindings(&dirs[..n * 4]);
        let repeats: Vec<_> = (0..n as u64).rev().collect();
        let p = plan(&repeats);
        let result = p.compare(&input, &exports)?;
        assert_eq!(
            (result.items.len(), result.source.rows, result.folds),
            (8, 16, 4)
        );
        assert_eq!(result.forecasts_per_model, 16 * n as u64);
        assert_eq!(result.repeats[&1].training_seeds["C"], 93);
        assert_eq!(
            result.mean_per_item.values().copied().collect::<Vec<_>>(),
            [0.75, 0.5, 0.25]
        );
        assert_eq!(result.mean_per_reading["C"], 0.125);
        for (id, item) in &result.items {
            for i in 1..4 {
                assert_eq!(
                    item.gains[MODELS[i]],
                    if LOSERS[i].contains(&id.as_bytes()[0]) {
                        -1.
                    } else {
                        1.
                    }
                );
            }
        }
        assert_eq!(
            first.get_or_insert_with(|| result.items.clone()),
            &result.items
        );
        exports.reverse();
        assert_eq!(result, p.compare(&input, &exports)?);
    }
    let (meta, mut rows) = read(&dirs[5])?;
    let row = rows.iter_mut().find(|x| x.starts_with("2,")).unwrap();
    assert_eq!(row, "2,0,103");
    *row = "2,0,104".into();
    write(&dirs[5], meta, &rows)?;
    let result = plan(&[0, 1, 2]).compare(&input, &bindings(&dirs[..12]))?;
    assert_eq!(result.items["b"].readings, 3);
    assert!((result.items["b"].gains["A"] - 8. / 9.).abs() < 1e-14);
    assert_eq!(result.items["a"].gains["A"], 1.);
    Ok(())
}

#[test]
fn reject_rebound_csv_errors_mismatched_plans_and_missing_models() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path();
    let dirs = fixture(root, 2)?;
    let input = root.join("input.csv");
    let p = plan(&[0, 1]);
    let files = bindings(&dirs);
    let compare = || p.compare(&input, &files);
    compare()?;
    assert!(p.compare(&input, &files[1..]).is_err());
    assert!(p.compare(&input, &files[..4]).is_err());
    assert!(plan(&[0, 0]).compare(&input, &files).is_err());
    let mut invalid = files.clone();
    invalid[1] = files[0];
    assert!(p.compare(&input, &invalid).is_err());
    invalid[1] = Export {
        target: "other",
        ..files[1]
    };
    assert!(p.compare(&input, &invalid).is_err());
    invalid[1] = Export {
        repeat: 99,
        ..files[1]
    };
    assert!(p.compare(&input, &invalid).is_err());
    let dir = &dirs[1];
    let (meta, rows) = read(dir)?;
    // The ordinary reader continues to enforce its source-order contract.
    assert!(
        FoldExport::open(dir)?
            .score_predictions(&input, "y", None)
            .is_err()
    );
    let mut ordered = rows.clone();
    ordered.sort_by_key(|r| r.split(',').next().unwrap().parse::<u64>().unwrap());
    write(dir, meta.clone(), &ordered)?;
    FoldExport::open(dir)?.score_predictions(&input, "y", None)?;
    compare()?;
    fs::write(
        dir.join("out-of-fold.csv"),
        format!("source_row,fold,prediction\n{}\n", rows.join("\n")),
    )?;
    assert!(compare().is_err());
    for bad in [
        &rows[1], "1,1,103", "1,0,NaN", "1,0,inf", "0,0,103", "17,0,103", "1,4,103", "1,0,",
    ] {
        let mut broken = ordered.clone();
        broken[0] = bad.to_string();
        write(dir, meta.clone(), &broken)?;
        assert!(compare().is_err(), "{bad}");
    }
    write(dir, meta.clone(), &ordered[..15])?;
    assert!(compare().is_err());
    for (pointer, replacement) in [
        ("/group", json!("note")),
        ("/source/sha256", json!("0".repeat(64))),
        ("/split_seed", json!(57)),
        ("/folds/1/outer/rows", json!(0)),
        ("/folds/0/outer/sha256", json!("1".repeat(64))),
        ("/folds/0/outer/groups", json!(1)),
    ] {
        let mut bad = meta.clone();
        *bad.pointer_mut(pointer).unwrap() = replacement;
        write(dir, bad, &ordered)?;
        assert!(compare().is_err(), "{pointer}");
    }
    let mut bad = meta.clone();
    bad["target"] = json!("other");
    write(dir, bad, &ordered)?;
    assert!(compare().is_err());
    write(dir, meta, &ordered)?;
    fs::write(
        &input,
        fs::read_to_string(&input)?.replace("a,100", "a,101"),
    )?;
    assert!(compare().is_err());
    // Internally consistent alternative assignment, including all four
    // held-out hashes and the same declared split seed.
    save(root, 0, 1, true)?;
    let err = compare().unwrap_err();
    assert!(format!("{err:#}").contains("different fold assignment"));
    Ok(())
}

#[test]
fn even_the_reference_must_keep_items_together() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path();
    let dirs = fixture(root, 1)?;
    let (meta, mut rows) = read(&dirs[0])?;
    let b = rows.iter_mut().find(|r| r.starts_with("2,")).unwrap();
    *b = b.replacen("2,1,", "2,2,", 1);
    write(&dirs[0], meta, &rows)?;
    let error = plan(&[0])
        .compare(root.join("input.csv"), &bindings(&dirs))
        .unwrap_err();
    assert!(
        format!("{error:#}").contains("group b spans folds"),
        "{error:#}"
    );
    Ok(())
}

#[cfg(all(feature = "train", not(feature = "torch")))]
#[test]
fn real_exports_without_checkpoints_match_independent_reading_errors() -> Result<()> {
    use tabrivet::{
        Config,
        cross_validation::{FoldOptions, FoldOutputs},
    };
    let temp = tempfile::tempdir()?;
    let root = temp.path();
    let input = root.join("train.csv");
    let mut source = "item,x,y\n".to_owned();
    for (i, &item) in IDS.iter().enumerate() {
        source.push_str(&format!("{},{i},{}\n", char::from(item), 100 + i));
    }
    fs::write(&input, source)?;
    fs::write(
        root.join("select.csv"),
        "item,x,y\nother,8,108\nlast,6,106\n",
    )?;
    let recipe = root.join("model.yaml");
    fs::write(
        &recipe,
        "version: 1
data: {train: train.csv, validation: select.csv}
schema: {task: regression, target: y, features: [x]}
model: {width: 4, blocks: 1}
training: {epochs: 1, batch_size: 4}
",
    )?;
    let mut config = Config::load(&recipe)?;
    let mut dirs = Vec::new();
    let mut expected = 0.;
    for split_seed in [101, 123] {
        let options = FoldOptions {
            group: Some("item"),
            folds: 2,
            split_seed,
            weight_column: None,
        };
        for seed in [8, 42] {
            config.training.seed = seed;
            let run = root.join(format!("{split_seed}-{seed}"));
            options.run_with(
                &config,
                &run,
                FoldOutputs {
                    out_of_fold: true,
                    ..Default::default()
                },
                None,
            )?;
            let dir = root.join(format!("moved-{}", dirs.len()));
            fs::create_dir(&dir)?;
            for file in ["report.json", "out-of-fold.csv"] {
                fs::rename(run.join(file), dir.join(file))?;
            }
            for (i, row) in csv::Reader::from_path(dir.join("out-of-fold.csv"))?
                .records()
                .enumerate()
            {
                let error = (row?[2].parse::<f64>()? - (100 + i) as f64).abs();
                expected += if seed == 8 { error } else { -error };
            }
            dirs.push(dir);
        }
    }
    let p = Plan {
        candidates: &["A"],
        ..plan(&[0, 1])
    };
    let files = dirs
        .iter()
        .enumerate()
        .map(|(i, run)| Export {
            model: MODELS[i % 2],
            repeat: (i / 2) as u64,
            run,
            target: &config.schema.target,
        })
        .collect::<Vec<_>>();
    let result = p.compare(input, &files)?;
    assert_eq!(result.repeats[&1].split_seed, 123);
    assert_eq!(result.repeats[&0].training_seeds["A"], 42);
    assert!((result.mean_per_reading["A"] - expected / 32.).abs() < 1e-12);
    Ok(())
}
