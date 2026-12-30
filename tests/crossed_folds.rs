use anyhow::Result;
use std::{collections::BTreeMap, fs};
use tabrivet::data::{CrossedRole, CrossedSplit, CsvFolds, GroupFolds};

type Row<'a> = (&'a str, &'a str);

fn fixture() -> Vec<Row<'static>> {
    vec![
        ("A", "X"),
        ("A", "X"),
        ("A", "Y"),
        ("B", "X"),
        ("B", "Y"),
        ("B", "Z"),
        ("C", "Y"),
        ("C", "Z"),
        ("C", "Z"),
    ]
}

fn plans(
    rows: &[Row<'_>],
    left_folds: usize,
    right_folds: usize,
) -> Result<(GroupFolds<String>, GroupFolds<String>)> {
    let mut left = BTreeMap::<String, u64>::new();
    let mut right = BTreeMap::<String, u64>::new();
    for &(a, b) in rows {
        *left.entry(a.to_owned()).or_default() += 1;
        *right.entry(b.to_owned()).or_default() += 1;
    }
    Ok((
        GroupFolds::from_counts(left, left_folds, 42)?,
        GroupFolds::from_counts(right, right_folds, 42)?,
    ))
}

fn budget(rows: usize, left: &GroupFolds<String>, right: &GroupFolds<String>) -> Result<usize> {
    CrossedSplit::bytes(rows, left.assignments().len(), right.assignments().len())
}

#[test]
fn sparse_crossed_fixture_accounts_for_every_row_and_fold_pair() -> Result<()> {
    use CrossedRole::{Both, LeftOnly, RightOnly, Train};
    let rows = fixture();
    let (left, right) = plans(&rows, 3, 3)?;
    let bytes = budget(rows.len(), &left, &right)?;
    let split = CrossedSplit::from_rows(
        &left,
        &right,
        left.fold("B").unwrap(),
        right.fold("Y").unwrap(),
        &rows,
        bytes,
    )?;
    assert_eq!(
        split.roles().collect::<Vec<_>>(),
        [
            Train, Train, RightOnly, LeftOnly, Both, LeftOnly, RightOnly, Train, Train
        ]
    );
    let s = split.summary();
    assert_eq!(
        [
            s.train_rows,
            s.left_only_rows,
            s.right_only_rows,
            s.both_rows
        ],
        [4, 2, 2, 1]
    );
    assert_eq!(
        (s.unsupported_left_groups, s.unsupported_right_groups),
        (0, 0)
    );

    let empty = CrossedSplit::from_rows(
        &left,
        &right,
        left.fold("A").unwrap(),
        right.fold("Z").unwrap(),
        &rows,
        bytes,
    )?;
    let s = empty.summary();
    assert_eq!(
        [
            s.train_rows,
            s.left_only_rows,
            s.right_only_rows,
            s.both_rows
        ],
        [3, 3, 3, 0]
    );
    let other_empty = CrossedSplit::from_rows(
        &left,
        &right,
        left.fold("C").unwrap(),
        right.fold("X").unwrap(),
        &rows,
        bytes,
    )?;
    let s = other_empty.summary();
    assert_eq!(
        [
            s.train_rows,
            s.left_only_rows,
            s.right_only_rows,
            s.both_rows
        ],
        [3, 3, 3, 0]
    );

    let mut totals = [0_u64; 4];
    let mut joint = vec![0; rows.len()];
    for a in 0..left.sizes().len() {
        for b in 0..right.sizes().len() {
            let split = CrossedSplit::from_rows(&left, &right, a, b, &rows, bytes)?;
            let s = split.summary();
            for (sum, count) in totals.iter_mut().zip([
                s.train_rows,
                s.left_only_rows,
                s.right_only_rows,
                s.both_rows,
            ]) {
                *sum += count;
            }
            for (i, role) in split.roles().enumerate() {
                joint[i] += usize::from(role == Both);
            }
        }
    }
    assert_eq!(totals, [36, 18, 18, 9]);
    assert!(joint.into_iter().all(|count| count == 1));
    Ok(())
}

#[test]
fn audit_reports_nominally_familiar_groups_without_training_support() -> Result<()> {
    let rows = fixture()
        .into_iter()
        .filter(|row| *row != ("A", "X"))
        .collect::<Vec<_>>();
    let (left, right) = plans(&rows, 3, 3)?;
    let split = CrossedSplit::from_rows(
        &left,
        &right,
        left.fold("B").unwrap(),
        right.fold("Y").unwrap(),
        &rows,
        budget(rows.len(), &left, &right)?,
    )?;
    let s = split.summary();
    assert_eq!((s.unsupported_left_groups, s.unsupported_left_rows), (1, 1));
    assert_eq!(
        (s.unsupported_right_groups, s.unsupported_right_rows),
        (1, 1)
    );
    assert_eq!(
        split.roles().collect::<Vec<_>>(),
        [
            CrossedRole::RightOnly,
            CrossedRole::LeftOnly,
            CrossedRole::Both,
            CrossedRole::LeftOnly,
            CrossedRole::RightOnly,
            CrossedRole::Train,
            CrossedRole::Train,
        ]
    );
    Ok(())
}

#[test]
fn empty_training_and_joint_test_are_reported_without_relabeling_rows() -> Result<()> {
    let rows = [("A", "X"), ("B", "Y")];
    let (left, right) = plans(&rows, 2, 2)?;
    let split = CrossedSplit::from_rows(
        &left,
        &right,
        left.fold("A").unwrap(),
        right.fold("Y").unwrap(),
        &rows,
        budget(rows.len(), &left, &right)?,
    )?;
    let s = split.summary();
    assert_eq!(
        [
            s.train_rows,
            s.left_only_rows,
            s.right_only_rows,
            s.both_rows
        ],
        [0, 1, 1, 0]
    );
    assert_eq!((s.unsupported_left_groups, s.unsupported_left_rows), (1, 1));
    assert_eq!(
        (s.unsupported_right_groups, s.unsupported_right_rows),
        (1, 1)
    );
    Ok(())
}

#[test]
fn fixed_plans_survive_row_shuffle_and_keep_namespaces_separate() -> Result<()> {
    let rows = fixture();
    let (left, right) = plans(&rows, 3, 2)?;
    let bytes = budget(rows.len(), &left, &right)?;
    let original = CrossedSplit::from_rows(&left, &right, 1, 0, &rows, bytes)?
        .roles()
        .collect::<Vec<_>>();
    let order = [8, 0, 6, 2, 3, 7, 1, 5, 4];
    let shuffled = order.iter().map(|&i| rows[i]).collect::<Vec<_>>();
    let result = CrossedSplit::from_rows(&left, &right, 1, 0, &shuffled, bytes)?;
    assert_eq!(
        result.roles().collect::<Vec<_>>(),
        order.map(|i| original[i])
    );

    let same_names = [
        ("same", "same"),
        ("same", "other"),
        ("other", "same"),
        ("other", "other"),
    ];
    let (left, right) = plans(&same_names, 2, 2)?;
    let split = CrossedSplit::from_rows(
        &left,
        &right,
        left.fold("same").unwrap(),
        right.fold("same").unwrap(),
        &same_names,
        budget(same_names.len(), &left, &right)?,
    )?;
    assert_eq!(
        split.roles().collect::<Vec<_>>(),
        [
            CrossedRole::Both,
            CrossedRole::LeftOnly,
            CrossedRole::RightOnly,
            CrossedRole::Train
        ]
    );
    Ok(())
}

#[test]
fn rejects_invalid_folds_rows_sources_and_budgets() -> Result<()> {
    let rows = fixture();
    let (left, right) = plans(&rows, 3, 3)?;
    let bytes = budget(rows.len(), &left, &right)?;
    assert!(CrossedSplit::bytes(usize::MAX, 1, 1).is_err());
    assert!(CrossedSplit::from_rows(&left, &right, 3, 0, &rows, bytes).is_err());
    assert!(CrossedSplit::from_rows(&left, &right, 0, 3, &rows, bytes).is_err());
    assert!(CrossedSplit::from_rows(&left, &right, 0, 0, &rows, bytes - 1).is_err());
    let mut unknown = rows.clone();
    unknown[0].0 = "unknown";
    assert!(CrossedSplit::from_rows(&left, &right, 0, 0, &unknown, bytes).is_err());
    let mut wrong_counts = rows.clone();
    wrong_counts[0].0 = "B";
    assert!(CrossedSplit::from_rows(&left, &right, 0, 0, &wrong_counts, bytes).is_err());
    assert!(CrossedSplit::from_rows(&left, &right, 0, 0, &rows[..8], bytes).is_err());
    Ok(())
}

#[test]
fn csv_plans_require_the_same_unchanged_source() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let path = temp.path().join("rows.csv");
    let csv = "row,depot,family\n0,A,X\n1,A,X\n2,A,Y\n3,B,X\n4,B,Y\n5,B,Z\n6,C,Y\n7,C,Z\n8,C,Z\n";
    fs::write(&path, csv)?;
    let left = CsvFolds::from_csv(&path, "depot", 3, 42)?;
    let right = CsvFolds::from_csv(&path, "family", 3, 42)?;
    let bytes = budget(9, left.plan(), right.plan())?;
    let split = left.crossed(
        &right,
        left.plan().fold("B").unwrap(),
        right.plan().fold("Y").unwrap(),
        bytes,
    )?;
    assert_eq!(
        [split.summary().train_rows, split.summary().both_rows],
        [4, 1]
    );
    assert_eq!(split.roles().count(), 9);
    let other_path = temp.path().join("copy.csv");
    fs::write(&other_path, csv)?;
    let other = CsvFolds::from_csv(&other_path, "family", 3, 42)?;
    assert!(left.crossed(&other, 0, 0, bytes).is_err());
    // Preserve both axes' counts while changing which pairs occur.
    let changed = csv.replace("0,A,X", "0,A,Z").replace("5,B,Z", "5,B,X");
    fs::write(&path, changed)?;
    let changed_right = CsvFolds::from_csv(&path, "family", 3, 42)?;
    assert!(left.crossed(&changed_right, 0, 0, bytes).is_err());
    assert!(left.crossed(&right, 0, 0, bytes).is_err());
    fs::write(&path, "row,depot,family\n0,A,\n1,B,X\n")?;
    assert!(CsvFolds::from_csv(&path, "family", 2, 42).is_err());
    Ok(())
}

#[test]
fn changing_targets_does_not_change_fresh_group_roles() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let first = temp.path().join("first.csv");
    let second = temp.path().join("second.csv");
    fs::write(&first, "depot,family,target\nA,X,0\nA,Y,1\nB,X,0\nB,Y,1\n")?;
    fs::write(&second, "depot,family,target\nA,X,9\nA,Y,8\nB,X,7\nB,Y,6\n")?;
    let left1 = CsvFolds::from_csv(&first, "depot", 2, 42)?;
    let right1 = CsvFolds::from_csv(&first, "family", 2, 42)?;
    let left2 = CsvFolds::from_csv(&second, "depot", 2, 42)?;
    let right2 = CsvFolds::from_csv(&second, "family", 2, 42)?;
    let bytes = budget(4, left1.plan(), right1.plan())?;
    let a = left1.crossed(
        &right1,
        left1.plan().fold("A").unwrap(),
        right1.plan().fold("X").unwrap(),
        bytes,
    )?;
    let b = left2.crossed(
        &right2,
        left2.plan().fold("A").unwrap(),
        right2.plan().fold("X").unwrap(),
        bytes,
    )?;
    assert_eq!(a.roles().collect::<Vec<_>>(), b.roles().collect::<Vec<_>>());
    Ok(())
}
