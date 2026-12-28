#![cfg(feature = "train")]

use anyhow::Result;
use sha2::{Digest, Sha256};
use std::{fs, path::Path, sync::atomic::AtomicBool};
use tabrivet::{
    Config, FoldExport, FoldOptions, FoldOutputs, Schema, Task,
    cross_validation::nested::{LabelUse, Plan, Role, Split},
    data::GroupFolds,
};

const SPLIT: Split = Split {
    outer_folds: 3,
    inner_folds: 4,
    outer_seed: 4,
    inner_seed: 17,
};

fn source(delta: usize) -> String {
    let mut s = String::from("sensor,x,y\n");
    for j in 0..2 {
        for i in 0..6 {
            let label = if i < 4 { i } else { i + delta };
            s += &format!("private-{i},{},{label}\n", i * 2 + j);
        }
    }
    s
}

fn recipe(root: &Path) -> Result<Config> {
    let mut c = Config::new(
        Schema::new(Task::Regression, "y", vec!["x".into()]),
        root.join("source.csv"),
        root.join("fixed.csv"),
    );
    c.training.threads = 1;
    c.training.epochs = 2;
    c.training.batch_size = 4;
    c.model.width = 8;
    c.model.blocks = 1;
    fs::write(&c.data.train, source(0))?;
    fs::write(&c.data.validation, "sensor,x,y\nfixed-a,1,0\nfixed-b,5,2\n")?;
    Ok(c)
}

#[test]
fn held_out_labels_can_move_global_features_but_not_nested_ones() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let c = recipe(tmp.path())?;
    let plan = Plan::new(&c, Some("sensor"), SPLIT)?;
    let outer = plan.outer(0)?;
    let global = GroupFolds::from_counts((0..6).map(|i| (i, 2)), 6, 17)?;
    let id = |i| format!("private-{i}");
    let feature = |i: usize, delta: usize, nested: bool| {
        let role = outer.assignment(&id(i)).unwrap();
        let train = (0..6).filter(|j| {
            if nested {
                outer.check_label(role, LabelUse::Training, &id(*j)).is_ok()
            } else {
                global.fold(j) != global.fold(&i)
            }
        });
        let mut total = 0;
        let mut n = 0;
        let mut leaked = 0;
        for j in train {
            assert_ne!(j, i);
            leaked += usize::from(j >= 4);
            total += if j >= 4 { j + delta } else { j };
            n += 1;
        }
        (total as f64 / n as f64, leaked)
    };
    let mut crossed = 0;
    for (i, expected) in [2., 5. / 3., 4. / 3., 1.].into_iter().enumerate() {
        let (all, leaks) = feature(i, 0, false);
        crossed += leaks;
        assert_eq!(all, [3., 2.8, 2.6, 2.4][i]);
        assert!((feature(i, 10, false).0 - all - 4.).abs() < 1e-12);
        assert_eq!(feature(i, 0, true), (expected, 0));
        assert_eq!(feature(i, 10, true), (expected, 0));
    }
    assert_eq!(crossed, 8);
    for i in [4, 5] {
        assert_eq!(outer.assignment(&id(i)), Some(Role::OuterEvaluation));
        assert_eq!(feature(i, 10, true), (1.5, 0));
    }
    Ok(())
}

#[test]
fn every_group_is_scored_in_order_and_all_label_paths_are_checked() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let c = recipe(tmp.path())?;
    let plan = Plan::new(&c, Some("sensor"), SPLIT)?;
    let mut seen = [0; 12];
    for k in 0..3 {
        let outer = plan.outer(k)?;
        let mut n = 0;
        outer.visit(|row, role| {
            n += 1;
            assert_eq!(row, n);
            let id = format!("private-{}", (row - 1) % 6);
            assert_eq!(outer.assignment(&id), Some(role));
            for usage in [
                LabelUse::Training,
                LabelUse::Preprocessing,
                LabelUse::Checkpoint,
            ] {
                assert!(outer.check_label(role, usage, &id).is_err());
                assert!(outer.check_label(role, usage, "unknown").is_err());
                assert_eq!(
                    outer.check_label(role, usage, "fixed-a").is_ok(),
                    usage == LabelUse::Checkpoint
                );
                if role == Role::OuterEvaluation {
                    for inner in 0..4 {
                        assert!(
                            outer
                                .check_label(Role::InnerTraining { inner }, usage, &id)
                                .is_err()
                        );
                    }
                }
            }
            if role == Role::OuterEvaluation {
                seen[row as usize - 1] += 1;
            }
            Ok(())
        })?;
        assert_eq!(n, 12);
        assert!(
            outer
                .check_label(
                    Role::InnerTraining { inner: 4 },
                    LabelUse::Checkpoint,
                    "fixed-a"
                )
                .is_err()
        );
    }
    assert_eq!(seen, [1; 12]);
    assert!(plan.outer(3).is_err());
    Ok(())
}

#[test]
fn reject_empty_partitions_unavailable_labels_and_checkpoint_overlap() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let c = recipe(tmp.path())?;
    for (outer_folds, inner_folds) in [(0, 2), (2, 1), (7, 2), (3, 5), (2, usize::MAX)] {
        assert!(
            Plan::new(
                &c,
                Some("sensor"),
                Split {
                    outer_folds,
                    inner_folds,
                    ..SPLIT
                }
            )
            .is_err()
        );
    }
    for fixed in [
        "sensor,x,y\n",
        "sensor,x,y\nprivate-5,5,1\n",
        "sensor,x,y\nfixed,5,\n",
    ] {
        fs::write(&c.data.validation, fixed)?;
        assert!(Plan::new(&c, Some("sensor"), SPLIT).is_err());
    }
    let c = recipe(tmp.path())?;
    for csv in [
        "sensor,x,y\n".into(),
        source(0).replace(",0,0\n", ",0,\n"),
        source(0).replace(",0,0\n", ",0,NaN\n"),
        source(0).replace(",0,0\n", ",0,1e100\n"),
    ] {
        fs::write(&c.data.train, csv)?;
        assert!(Plan::new(&c, Some("sensor"), SPLIT).is_err());
    }
    Ok(())
}

#[test]
fn interleaved_classification_export_tracks_roles_and_recipe_after_a_move() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let mut c = recipe(tmp.path())?;
    c.schema = Schema::new(Task::Binary, "y", vec!["x".into()]);
    let mut csv = String::from("sensor,x,y,note\n");
    for j in 0..2 {
        for id in 0..7 {
            csv += &format!("probe-{id},{id},{j},\"line one\nline two\"\n");
        }
    }
    csv += "probe-0,9,1,extra\n";
    fs::write(&c.data.train, csv)?;
    fs::write(&c.data.validation, "sensor,x,y\nfixed-a,7,1\nfixed-a,1,0\n")?;
    let split = Split {
        inner_folds: 2,
        ..SPLIT
    };
    let plan = Plan::new(&c, Some("sensor"), split)?;
    let outer = plan.outer(1)?;
    let dir = tmp.path().join("nested");
    let record = outer.run(&dir, None)?;
    assert_eq!(
        (
            record.checkpoint_groups.groups,
            record.checkpoint_groups.rows
        ),
        (1, 2)
    );
    let moved = tmp.path().join("moved");
    fs::rename(dir, &moved)?;
    assert_eq!(record, outer.verify(&moved)?);
    let mut scores = csv::Reader::from_path(moved.join("out-of-fold.csv"))?;
    let mut rows = scores.records();
    outer.visit(|row, role| {
        let values = rows.next().unwrap()?;
        assert_eq!(values[0].parse::<u64>()?, row);
        assert_eq!(record.fits[values[1].parse::<usize>()?].predictions, role);
        assert!((values[3].parse::<f64>()? + values[4].parse::<f64>()? - 1.).abs() < 1e-6);
        Ok(())
    })?;
    assert!(rows.next().is_none());
    c.model.width += 1;
    let changed = Plan::new(&c, Some("sensor"), split)?;
    assert!(changed.outer(1)?.verify(&moved).is_err());
    Ok(())
}

#[test]
fn real_refits_ignore_outer_labels_and_match_the_single_stage_outer_fit() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let c = recipe(tmp.path())?;
    let plan = Plan::new(&c, Some("sensor"), SPLIT)?;
    let outer = plan.outer(0)?;
    let dir = tmp.path().join("nested");
    let record = outer.run(&dir, None)?;
    assert_eq!(record, outer.verify(&dir)?);
    assert_eq!(fs::read_dir(&dir)?.count(), 2);
    assert_eq!(record.fits.len(), 5);
    for (i, fit) in record.fits.iter().enumerate() {
        let (train, held) = if i == 4 { (8, 4) } else { (6, 2) };
        assert_eq!(fit.training_and_preprocessing.rows, train);
        assert_eq!(fit.held_out.rows, held);
        assert_eq!(
            fit.predictions,
            if i == 4 {
                Role::OuterEvaluation
            } else {
                Role::InnerTraining { inner: i }
            }
        );
    }
    let text = fs::read_to_string(dir.join("lineage.json"))?;
    for private in ["private-", "fixed-a", "source.csv", "sensor", "fixed.csv"] {
        assert!(!text.contains(private));
    }
    let global = tmp.path().join("global");
    FoldOptions {
        group: Some("sensor"),
        folds: 3,
        split_seed: 4,
        weight_column: None,
    }
    .run_with(
        &c,
        &global,
        FoldOutputs {
            out_of_fold: true,
            equal_groups: false,
        },
        None,
    )?;
    let old = FoldExport::open(&global)?;
    assert_eq!(
        old.score_predictions(&c.data.train, "y", None)?
            .report
            .metrics
            .rows(),
        12
    );
    assert!(
        outer
            .verify(&global)
            .unwrap_err()
            .to_string()
            .contains("global")
    );
    let csv = dir.join("out-of-fold.csv");
    let predictions = fs::read_to_string(&csv)?;
    let baseline = fs::read_to_string(global.join("out-of-fold.csv"))?;
    let mut test = 0;
    for (new, old) in predictions.lines().skip(1).zip(baseline.lines().skip(1)) {
        let a: Vec<_> = new.split(',').collect();
        let b: Vec<_> = old.split(',').collect();
        assert_eq!(a[0], b[0]);
        if b[1] == "0" {
            assert_eq!(a[1], "4");
            assert_eq!(a[2], b[2]);
            test += 1;
        }
    }
    assert_eq!(test, 4);
    fs::write(&c.data.train, source(10))?;
    assert!(outer.verify(&dir).is_err());
    let changed = Plan::new(&c, Some("sensor"), SPLIT)?;
    let other = tmp.path().join("perturbed");
    let after = changed.outer(0)?.run(&other, None)?;
    assert_ne!(record.source.sha256, after.source.sha256);
    assert_eq!(record.fits, after.fits);
    assert_eq!(
        predictions,
        fs::read_to_string(other.join("out-of-fold.csv"))?
    );
    Ok(())
}

#[test]
fn refuse_mismatched_membership_source_order_legacy_and_partial_exports() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let c = recipe(tmp.path())?;
    let plan = Plan::new(&c, Some("sensor"), SPLIT)?;
    let outer = plan.outer(0)?;
    let dir = tmp.path().join("export");
    assert!(outer.run(&dir, Some(&AtomicBool::new(true))).is_err());
    assert!(!dir.exists());
    let mut record = outer.run(&dir, None)?;
    assert!(outer.run(&dir, None).is_err());
    assert!(plan.outer(1)?.verify(&dir).is_err());
    let other = Plan::new(
        &c,
        Some("sensor"),
        Split {
            outer_seed: 12,
            ..SPLIT
        },
    )?;
    assert!(other.outer(0)?.verify(&dir).is_err());
    let sidecar = dir.join("lineage.json");
    let original = fs::read(&sidecar)?;
    fs::remove_file(&sidecar)?;
    assert!(
        outer
            .verify(&dir)
            .unwrap_err()
            .to_string()
            .contains("unverified")
    );
    let correct = std::mem::replace(
        &mut record.fits[0].training_and_preprocessing.sha256,
        "0".repeat(64),
    );
    fs::write(&sidecar, serde_json::to_vec(&record)?)?;
    assert!(outer.verify(&dir).is_err());
    record.fits[0].training_and_preprocessing.sha256 = correct;
    let path = dir.join("out-of-fold.csv");
    let csv = fs::read_to_string(&path)?;
    // A matching file digest alone does not prove source coverage or roles.
    for changed in [
        csv.lines().take(12).collect::<Vec<_>>().join("\n"),
        format!("{csv}13,0,42\n"),
        csv.replacen("\n1,", "\n2,", 1),
        csv.replacen("\n5,4,", "\n5,2,", 1),
        csv.replacen("prediction", "target", 1),
    ] {
        assert_ne!(changed, csv);
        record.predictions_sha256 = hex::encode(Sha256::digest(changed.as_bytes()));
        fs::write(&sidecar, serde_json::to_vec(&record)?)?;
        fs::write(&path, changed)?;
        assert!(outer.verify(&dir).is_err());
    }
    fs::write(&sidecar, original)?;
    fs::write(&path, csv.replacen("\n5,4,", "\n5,4,7", 1))?;
    assert!(outer.verify(&dir).is_err());
    fs::write(&path, csv)?;
    outer.verify(&dir)?;
    let input = source(0);
    let mut rows: Vec<_> = input.lines().collect();
    rows.swap(1, 7); // same group and label, different source records
    fs::write(&c.data.train, rows.join("\n") + "\n")?;
    assert!(outer.verify(&dir).is_err());
    let failed = tmp.path().join("changed");
    assert!(outer.run(&failed, None).is_err());
    assert!(!failed.exists());
    fs::write(&c.data.train, input)?;
    fs::write(&c.data.validation, "sensor,x,y\nprivate-4,5,0\n")?;
    assert!(outer.run(&failed, None).is_err());
    assert!(outer.verify(&dir).is_err());
    assert!(!failed.exists());
    Ok(())
}
