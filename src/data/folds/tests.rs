use super::*;
use crate::{Config, Schema, Task, data::inspect};
use std::{fs, path::Path};

#[test]
fn split_recipes_resolve_only_the_source_and_create_portable_two_file_fits() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path();
    let file = root.join("source.toml");
    let source = root.join("observed.csv");
    fs::write(
        &source,
        "t,id,x,y\n01,a,1,0\n02,b,2,1\n03,c,3,2\n04,a,4,3\n05,b,5,4\n06,c,6,5\n",
    )?;
    let template = r#"
version = 1
schema = { task = "regression", target = "y", features = ["x"] }
model = { width = 12 }
training = { seed = 19, batch_size = 3 }
[data]
train = "observed.csv"
"#;
    let time = || {
        CsvTimeFolds::from_recipe(
            &file,
            TimeAxis::new("t"),
            TimeSplit {
                folds: 2,
                selection_rows: 1,
                test_rows: Some(1),
                ..Default::default()
            },
        )
    };
    let groups = || CsvFolds::from_recipe(&file, Some("id"), 3, 42);
    let mut fingerprint = None;
    for validation in [
        "",
        "validation = 'absent.csv'",
        "validation = '.'",
        "validation = './observed.csv'",
    ] {
        fs::write(&file, format!("{template}{validation}"))?;
        assert!(Config::load(&file).is_err());
        for digest in [
            &time()?.summary().input.sha256,
            &groups()?.summary().input.sha256,
        ] {
            assert_eq!(fingerprint.get_or_insert_with(|| digest.clone()), digest);
        }
    }
    fs::write(&file, template)?;
    let output = root.join("time");
    time()?.write(0, &output)?;
    groups()?.write(1, &root.join("group"))?;
    for (name, train, validation) in [("time", 3, 1), ("group", 4, 2)] {
        let saved = Config::load(&root.join(name).join("config.yaml"))?;
        assert_eq!(saved.model.width, 12);
        assert_eq!((saved.training.seed, saved.training.batch_size), (19, 3));
        let checked = inspect(&saved)?;
        assert_eq!(checked.inputs.train.rows, train);
        assert_eq!(checked.inputs.validation.rows, validation);
    }
    for bad in [
        template.replace("observed.csv", "."),
        template.replace("observed.csv", "absent.csv"),
        template.replace("version = 1", "version = 2"),
        template.replace("seed = 19", "epochs = 0"),
        template.replace("width = 12", "widht = 12"),
        format!("{template}validaton = 'typo.csv'"),
        format!("{template}validation = 22"),
        format!("extra = 'unused'\n{template}"),
    ] {
        fs::write(&file, &bad)?;
        assert!(time().is_err() && groups().is_err(), "{bad}");
    }
    Ok(())
}

#[test]
fn placement_is_seeded_only_for_equal_sizes_and_independent_of_input_order() -> Result<()> {
    let counts = [(0, 2), (1, 9), (2, 4), (3, 5), (4, 8), (5, 3)];
    let plan = GroupFolds::from_counts(counts, 3, 0)?;
    assert_eq!(
        counts.map(|(k, _)| plan.fold(&k).unwrap()),
        [0, 0, 2, 2, 1, 1]
    );
    assert_eq!(
        plan,
        GroupFolds::from_counts(counts.into_iter().rev(), 3, u64::MAX)?
    );

    let mut tied = [(40, 7), (10, 7), (30, 7), (20, 7)];
    let plan = GroupFolds::from_counts(tied, 2, 0)?;
    assert_eq!(plan.fold(&30), Some(0));
    assert_eq!(plan.fold(&20), Some(1));
    assert_ne!(plan, GroupFolds::from_counts(tied, 2, 1)?);
    for _ in 0..4 {
        tied.rotate_left(1);
        assert_eq!(plan, GroupFolds::from_counts(tied, 2, 0)?);
        assert_eq!(plan, GroupFolds::from_counts(tied.into_iter().rev(), 2, 0)?);
    }
    Ok(())
}

#[test]
fn counts_reject_overflow_duplicates_and_empty_folds() -> Result<()> {
    for k in [0, 1, 3, usize::MAX] {
        assert!(GroupFolds::from_counts([(1, 2), (2, 1)], k, 0).is_err());
    }
    for counts in [[(1, 2), (1, 3)], [(0, 0), (1, 1)], [(0, u64::MAX), (1, 1)]] {
        assert!(GroupFolds::from_counts(counts, 2, 0).is_err());
    }
    let boundary = GroupFolds::from_counts([(0, u64::MAX - 1), (1, 1)], 2, u64::MAX)?;
    assert_eq!(boundary.sizes()[0].rows, u64::MAX - 1);
    Ok(())
}

#[test]
fn skewed_groups_are_conserved_and_the_gap_is_bounded() -> Result<()> {
    for bits in 0..1024usize {
        let counts = std::array::from_fn::<_, 5, _>(|i| (i, [1, 2, 7, 1000][bits >> (2 * i) & 3]));
        for k in 2..=5 {
            let plan = GroupFolds::from_counts(counts, k, 7)?;
            let mut actual = vec![FoldSize::default(); k];
            for (id, n) in counts {
                let size = &mut actual[plan.fold(&id).unwrap()];
                size.rows += n;
                size.groups += 1;
            }
            assert_eq!(plan.sizes(), actual);
            assert!(actual.iter().all(|s| s.groups > 0));
            let min = actual.iter().map(|s| s.rows).min().unwrap();
            let max = actual.iter().map(|s| s.rows).max().unwrap();
            assert_eq!(
                plan.largest_group(),
                counts.iter().map(|x| x.1).max().unwrap()
            );
            assert!(max - min <= plan.largest_group());
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the pinned Lean toolchain"]
fn lean_fold_balance_matches_placements_and_final_loads() -> Result<()> {
    let out = std::process::Command::new("lean")
        .current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("proofs"))
        .args(["-j1", "--run", "FoldBalance.lean"])
        .output()?;
    ensure!(out.status.success(), "{out:?}");
    let cases = std::str::from_utf8(&out.stdout)?;
    assert_eq!(cases.lines().count(), 323);
    for line in cases.lines() {
        let values = line
            .split_whitespace()
            .map(str::parse::<usize>)
            .collect::<Result<Vec<_>, _>>()?;
        let (k, n) = (values[0], values[1]);
        let (sizes, rest) = values[2..].split_at(n);
        let (expected, loads) = rest.split_at(n);
        let plan = GroupFolds::from_counts(sizes.iter().map(|&v| v as u64).enumerate(), k, 42)?;
        // Lean consumes groups in processing order. The seeded tie ordering
        // is tested separately; Lean assigns the lowest-ID lightest fold.
        let mut keys: Vec<_> = (0..n).collect();
        keys.sort_unstable_by_key(|&i| (Reverse(sizes[i]), tie(42, i)));
        assert!(
            keys.iter()
                .map(|id| plan.fold(id).unwrap())
                .eq(expected.iter().copied())
        );
        assert!(
            plan.sizes()
                .iter()
                .map(|s| s.rows as usize)
                .eq(loads.iter().copied())
        );
    }
    Ok(())
}

#[test]
fn every_raw_row_is_held_out_once_with_its_exact_id_in_source_order() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let input = tmp.path().join("rows.csv");
    let data = concat!(
        " id ,\" 文,字 \",x\r\n01,\"first\nline\",0\r\n1,\" a \"\"quote\"\" \",1\r\né,,2\r\n",
        "01,\"a,b\",3\r\ne\u{301}, ,4\r\n\"a,b\",last,5\r\n1,,6"
    );
    fs::write(&input, data)?;
    let csv = CsvFolds::from_csv(&input, "id", 3, 42)?;
    assert_eq!(csv.summary().input.groups, Some(5));
    assert_eq!(csv.plan().fold("001"), None);
    assert_eq!(csv.plan().assignments().len(), 5);
    let records = |path: &Path| -> Result<Vec<csv::StringRecord>> {
        let mut reader = csv::Reader::from_path(path)?;
        assert!(reader.headers()?.iter().eq([" id ", " 文,字 ", "x"]));
        Ok(reader.records().collect::<csv::Result<_>>()?)
    };
    let source = records(&input)?;
    let mut seen = vec![0; source.len()];
    for id in 0..3 {
        let path = tmp.path().join(id.to_string());
        csv.write(id, &path)?;
        assert!(!path.join("config.yaml").exists());
        assert!(csv.write(id, &path).is_err());
        for (file, held) in [("train.csv", false), ("validation.csv", true)] {
            let rows = records(&path.join(file))?;
            assert!(
                rows.iter().eq(source
                    .iter()
                    .filter(|r| (csv.plan().fold(&r[0]) == Some(id)) == held))
            );
            if held {
                assert_eq!(rows.len() as u64, csv.summary().folds[id].rows);
                for r in rows {
                    seen[r[2].parse::<usize>()?] += 1;
                }
            }
        }
    }
    assert_eq!(seen, vec![1; 7]);
    let mut reversed = csv::Writer::from_path(&input)?;
    reversed.write_record(["id", "text", "x"])?;
    for row in source.iter().rev() {
        reversed.write_record(row)?;
    }
    drop(reversed.into_inner()?);
    let other = CsvFolds::from_csv(&input, "id", 3, 42)?;
    assert_eq!(csv.plan(), other.plan());
    assert_ne!(csv.summary().input.sha256, other.summary().input.sha256);
    Ok(())
}

#[test]
fn malformed_input_and_late_edits_cannot_publish_a_split() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("raw.csv");
    for bad in [
        "",
        "id,id\na,1\nb,2\n",
        "id,x\na,1\nb,2,3",
        "id,x\na,1\nb,\"2",
        "id,x\na,1\n,2",
        "id,x\na,1\n a,2",
        "id,x\na,1\nb\tc,2",
    ] {
        fs::write(&input, bad)?;
        assert!(CsvFolds::from_csv(&input, "id", 2, 0).is_err(), "{bad:?}");
    }
    fs::write(&input, "id,x\na,1\nb,2")?;
    let plan = CsvFolds::from_csv(&input, "id", 2, 0)?;
    let out = dir.path().join("output");
    assert!(plan.write(2, &out).is_err());
    for changed in ["id,x\na,1\nb,3", "id,x\na,1\nc,2", "id,x\na,1\nb,\"2"] {
        fs::write(&input, changed)?;
        assert!(plan.write(0, &out).is_err());
        assert!(!out.exists());
        assert_eq!(fs::read_dir(dir.path())?.count(), 1);
    }
    Ok(())
}

#[test]
fn recipe_preflight_sees_only_fold_training_rows_and_rejects_missing_classes() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let train = dir.path().join("source.csv");
    fs::write(&train, "id,x,y\na,1,0\nb,100,1\na,3,0\nb,200,1")?;
    let mut config = Config::new(
        Schema::new(Task::Binary, "y", vec!["x".into()]),
        train,
        dir.path().join("never-opened.csv"),
    );
    for id in [None, Some("x"), Some("y"), Some("missing")] {
        assert!(CsvFolds::from_config(&config, id, 2, 7).is_err());
    }
    let plan = CsvFolds::from_config(&config, Some("id"), 2, 7)?;
    let held = plan.plan().fold("b").unwrap();
    let out = dir.path().join("fold");
    let err = plan.write(held, &out).unwrap_err();
    assert!(format!("{err:#}").contains("every declared class"));
    assert!(!out.exists());
    config.schema.task = Task::Regression;
    config.schema.piecewise_bins.insert("x".into(), 2);
    CsvFolds::from_config(&config, Some("id"), 2, 7)?.write(held, &out)?;
    let profile = inspect(&Config::load(&out.join("config.yaml"))?)?.profile;
    assert_eq!(profile.columns[0].mean, 2.);
    assert_eq!(profile.piecewise_edges[0].edges, [1., 2., 3.]);
    assert_eq!(profile.target.mean, 0.);
    Ok(())
}
