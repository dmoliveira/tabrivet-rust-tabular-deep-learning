use anyhow::Result;
use std::fs;
use tabrivet::{
    ClassificationScores,
    data::{CsvFolds, GroupFolds},
};

#[test]
fn binary_groups_cover_both_sides_without_changing_size_only_plans() -> Result<()> {
    let counts = (0..20).map(|g| (g, if g < 5 { [3, 1] } else { [4, 0] }));
    let mut missed = 0;
    for seed in 0..64 {
        let old = GroupFolds::from_counts((0..20).map(|g| (g, 4)), 5, seed)?;
        missed += usize::from((0..5).any(|i| (0..5).all(|g| old.fold(&g) != Some(i))));
        let split = GroupFolds::from_binary_counts(counts.clone(), 5, seed)?;
        assert_eq!(
            split,
            GroupFolds::from_binary_counts(counts.clone().rev(), 5, seed)?
        );
        for (i, c) in split.coverage.iter().enumerate() {
            assert!(c.validation.auc_defined() && c.train.auc_defined());
            assert_eq!(
                (
                    c.validation.positive,
                    c.validation.negative,
                    c.train.positive,
                    c.train.negative
                ),
                (1, 15, 4, 60)
            );
            let size = split.plan.sizes()[i];
            assert_eq!((size.rows, size.groups), (16, 4));
            let mut scores = ClassificationScores::new(2)?;
            for (g, counts) in counts.clone() {
                if split.plan.fold(&g) == Some(i) {
                    for (y, n) in counts.into_iter().enumerate() {
                        for _ in 0..n {
                            scores.push_probabilities_f64(y, &[0.5; 2])?;
                        }
                    }
                }
            }
            assert_eq!(scores.finish()?.roc_auc, Some(0.5));
        }
    }
    assert_eq!(missed, 58);
    Ok(())
}

#[test]
fn carrier_shortfalls_and_skew_are_explicit() -> Result<()> {
    for (minority, name) in [(0, "negative"), (1, "positive")] {
        let mut counts = vec![[1, 1]; 20];
        for pair in &mut counts[4..] {
            pair[minority] = 0;
        }
        let error =
            GroupFolds::from_binary_counts(counts.into_iter().enumerate(), 5, 3).unwrap_err();
        assert!(error.to_string().contains(&format!("4 {name}-bearing")));
    }
    for counts in [
        vec![(0, [0, 0])],
        vec![(1, [1, 1]), (1, [1, 1])],
        vec![(1, [u64::MAX, 1])],
        vec![(0, [1, u64::MAX - 1]), (1, [1, 1])],
        vec![(1, [1000, 1]), (2, [0, 1])],
    ] {
        assert!(GroupFolds::from_binary_counts(counts, 2, 0).is_err());
    }
    let skew = GroupFolds::from_binary_counts(
        [(1, [1000, 0]), (2, [0, 2]), (3, [0, 1]), (4, [1, 0])],
        2,
        0,
    )?;
    assert!(skew.coverage.iter().all(|c| c.validation.auc_defined()));
    assert_eq!(skew.plan.largest_group(), 1000);
    assert_ne!(skew.plan.sizes()[0].rows, skew.plan.sizes()[1].rows);
    Ok(())
}

#[test]
fn csv_matches_counts_and_checks_the_input_before_publication() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("source.csv");
    let mut input = String::from("id,y,row\n");
    for i in 0..80 {
        input += &format!("{:02},{},{}\n", i % 20, usize::from(i < 5), i);
    }
    fs::write(&path, &input)?;
    let old = CsvFolds::from_csv(&path, "id", 5, 42)?;
    assert!(!old.binary_coverage("y")?[1].validation.auc_defined());
    let split = CsvFolds::from_binary_csv(&path, "id", "y", 5, 42)?;
    let expected = GroupFolds::from_binary_counts(
        (0..20).map(|i| (format!("{i:02}"), if i < 5 { [3, 1] } else { [4, 0] })),
        5,
        42,
    )?;
    assert_eq!(split.plan.plan(), &expected.plan);
    assert_eq!(expected.coverage, split.plan.binary_coverage("y")?);
    let mut held = vec![];
    for i in 0..5 {
        let out = tmp.path().join(i.to_string());
        split.plan.write(i, &out)?;
        let validation = fs::read_to_string(out.join("validation.csv"))?;
        let rows = validation
            .lines()
            .skip(1)
            .map(|s| s.rsplit(',').next().unwrap().parse::<usize>().unwrap())
            .collect::<Vec<_>>();
        assert!(rows.is_sorted());
        held.extend(rows);
    }
    held.sort_unstable();
    assert_eq!(held, (0..80).collect::<Vec<_>>());
    fs::write(&path, input.replace("00,1,0", "00,0,0"))?;
    assert!(split.plan.binary_coverage("y").is_err());
    assert!(split.plan.write(0, &tmp.path().join("changed")).is_err());
    Ok(())
}
