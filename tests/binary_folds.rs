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
#[test]
fn balanced_support_across_seeds_orders_and_pools() -> anyhow::Result<()> {
    use tabrivet::data::{BinaryBalance, ClassCounts};
    let pools = [1, 4].map(|n| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap()
    });
    let counts = |i: usize| (i, if i < 65 { [1, 1] } else { [2, 0] });
    let mut extremes = (usize::MAX, 0);
    for seed in 0..64 {
        let original = GroupFolds::from_binary_counts((0..500).map(counts), 5, seed)?;
        assert_eq!(
            original,
            GroupFolds::from_binary_counts_with(
                (0..500).map(counts),
                5,
                seed,
                BinaryBalance::Rows
            )?
        );
        for side in &original.coverage {
            let n = side.validation.positive as usize;
            extremes = (extremes.0.min(n), extremes.1.max(n));
        }
        let plan = pools[0].install(|| {
            GroupFolds::from_binary_counts_with(
                (0..500).map(counts),
                5,
                seed,
                BinaryBalance::Classes,
            )
        })?;
        assert_eq!(
            plan,
            pools[1].install(|| GroupFolds::from_binary_counts_with(
                (0..500).rev().map(counts),
                5,
                seed,
                BinaryBalance::Classes
            ))?
        );
        assert_eq!(original.plan.sizes(), plan.plan.sizes());
        let mut seen = [false; 500];
        let mut actual = [[0u64; 2]; 5];
        for (&i, fold) in plan.plan.assignments() {
            assert!(!std::mem::replace(&mut seen[i], true));
            for (total, n) in actual[fold].iter_mut().zip(counts(i).1) {
                *total += n;
            }
        }
        assert!(seen.into_iter().all(|x| x));
        assert_eq!(plan.class_spread(), ClassCounts::default());
        for (pair, side) in actual.into_iter().zip(plan.coverage) {
            assert_eq!(pair, [187, 13]);
            assert_eq!(
                side.validation,
                ClassCounts {
                    negative: 187,
                    positive: 13
                }
            );
            assert_eq!(side.validation.rows(), 200);
            assert_eq!(side.validation.pairs(), 2431);
            assert_eq!(
                side.train,
                ClassCounts {
                    negative: 748,
                    positive: 52
                }
            );
            assert_eq!(side.train.rows(), 800);
            assert_eq!(side.train.pairs(), 748 * 52);
        }
    }
    assert_eq!(extremes, (4, 23));
    Ok(())
}

#[test]
fn class_refinement_keeps_coverage_and_reports_residuals() -> anyhow::Result<()> {
    use tabrivet::data::BinaryBalance::Classes;
    let plan = |v: Vec<[u64; 2]>| {
        GroupFolds::from_binary_counts_with(v.into_iter().enumerate(), 5, 42, Classes)
    };
    assert_eq!(plan(vec![[1, 1]; 5])?.class_spread().positive, 0);
    let bad = plan(vec![[1, 1], [1, 1], [1, 1], [1, 1], [2, 0]]).unwrap_err();
    assert!(
        bad.to_string()
            .contains("only 4 positive-bearing groups for 5 folds")
    );
    let n = (u64::MAX - 9) / 2;
    let uneven = plan(vec![[n, n], [1, 1], [1, 1], [1, 1], [1, 1], [1, 0]])?;
    assert_eq!(uneven.class_spread().positive, n - 1);
    assert!(
        uneven
            .coverage
            .iter()
            .all(|s| s.train.auc_defined() && s.validation.auc_defined())
    );
    assert_eq!(uneven.coverage[0].validation.pairs(), u128::from(n).pow(2));
    assert!(plan(vec![[u64::MAX, 1]]).is_err());
    assert!(plan(vec![[u64::MAX, 0], [0, 1]]).is_err());
    assert!(
        GroupFolds::from_binary_counts_with([(1, [1, 1]); 5], 5, 0, Classes)
            .unwrap_err()
            .to_string()
            .contains("duplicate")
    );
    let tmp = tempfile::tempdir()?;
    let file = tmp.path().join("rows.csv");
    let mut csv = String::from("id,y\n");
    for i in (0..500).rev() {
        csv.push_str(&format!("{i:03},0\n{i:03},{}\n", usize::from(i < 65)));
    }
    std::fs::write(&file, csv)?;
    let from_csv = CsvFolds::from_binary_csv_with(&file, "id", "y", 5, 42, Classes)?;
    let from_counts = plan(
        (0..500)
            .map(|i| if i < 65 { [1, 1] } else { [2, 0] })
            .collect(),
    )?;
    assert_eq!(from_csv.coverage, from_counts.coverage);
    assert_eq!(from_csv.plan.binary_coverage("y")?, from_counts.coverage);
    for (i, k) in from_counts.plan.assignments() {
        assert_eq!(
            from_csv.plan.plan().fold(format!("{i:03}").as_str()),
            Some(k)
        );
    }
    Ok(())
}

#[test]
fn different_size_buckets_preserve_sizes_and_never_raise_joint_cost() -> Result<()> {
    use tabrivet::data::{BinaryBalance, BinaryCoverage};
    let cost = |sides: &[BinaryCoverage]| -> u128 {
        sides
            .iter()
            .map(|s| {
                u128::from(s.validation.negative).pow(2) + u128::from(s.validation.positive).pow(2)
            })
            .sum()
    };
    for seed in 0..24 {
        for folds in 2..=7 {
            let counts = (0u64..100)
                .map(|i| {
                    let rows = 1 + (i * 13 + seed) % 9;
                    let positives = if seed % 2 == 0 {
                        (i * 3 + 1) % (rows + 1)
                    } else {
                        rows * (i % 2)
                    };
                    (i, [rows - positives, positives])
                })
                .collect::<Vec<_>>();
            let base = GroupFolds::from_binary_counts(counts.iter().copied(), folds, seed)?;
            let refined = GroupFolds::from_binary_counts_with(
                counts.iter().copied().rev(),
                folds,
                seed,
                BinaryBalance::Classes,
            )?;
            assert_eq!(base.plan.sizes(), refined.plan.sizes());
            assert!(cost(&refined.coverage) <= cost(&base.coverage));
            let mut actual = vec![[0, 0]; folds];
            for (id, pair) in counts {
                let fold = refined.plan.fold(&id).unwrap();
                for (sum, value) in actual[fold].iter_mut().zip(pair) {
                    *sum += value;
                }
            }
            for (s, pair) in refined.coverage.iter().zip(actual) {
                assert!(s.validation.auc_defined() && s.train.auc_defined());
                assert_eq!([s.validation.negative, s.validation.positive], pair);
            }
        }
    }
    Ok(())
}
