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
    assert!(scan.ranking_pairs.is_none());
    assert!(scan.preview_query(&c, 1, 1).is_err());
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
fn piecewise_training_only_pools_ties_ignores_weights_and_freezes_knots() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut c = example(
        dir.path(),
        "x,z,w,y\n0,4,1,0\n0,4,1,1\n2,4,0,2\n6,4,1,3\n10,4,1,4\n,NA,1,5\n",
    );
    c.schema.features.push("z".into());
    c.schema.piecewise_bins = [("z".into(), 8), ("x".into(), 4)].into();
    c.schema.target_scaling = TargetScaling::Robust;
    c.training.weight_column = Some("w".into());
    fs::write(&c.data.validation, "x,z,y\n-9,7,2\n4,,3\n22,4,4\nNA,2,5\n")?;
    let scan = inspect(&c)?;
    assert_eq!(scan.piecewise_spill_bytes, Some(0));
    assert_eq!(scan.target_quartiles.unwrap().median, 2.5);
    let p = &scan.profile;
    assert_eq!(p.piecewise_edges[0].edges, [0., 2., 6., 10.]);
    assert_eq!(p.piecewise_edges[1].edges, [4.]);
    assert_eq!(p.numeric_width(), 6);
    assert_eq!(
        scan.buffers.batch_bytes,
        4 * (6 + 2) * c.training.batch_size
    );
    let mut xs = Vec::new();
    batches(&c.data.validation, p, true, 3, |batch| {
        xs.extend_from_slice(&batch.x);
        Ok(())
    })?;
    assert_eq!(
        xs.as_chunks::<6>().0,
        [
            [0., 0., 0., 0., 0., 0.],
            [1., 0.5, 0., 0., 0., 1.],
            [1., 1., 1., 0., 0., 0.],
            [0., 0., 0., 0., 1., 0.],
        ]
    );
    // A window may have no observed x. A fresh fit cannot infer its range.
    fs::write(&c.data.train, "x,z,w,y\n,4,1,0\nNA,2,2,1\n")?;
    let warm = inspect_from(&c, p)?;
    assert_eq!(&warm.profile, p);
    assert!(warm.piecewise_spill_bytes.is_none());
    assert!(inspect(&c).unwrap_err().to_string().contains("no observed"));
    Ok(())
}

#[test]
fn piecewise_extremes_clip_before_unused_normalization_can_overflow() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut c = example(dir.path(), "x,y\n0,0\n1e-40,1\n");
    c.schema.piecewise_bins.insert("x".into(), 2);
    let p = inspect(&c)?.profile;
    fs::write(&c.data.train, "x,y\n-3e38,0\n3e38,1\n")?;
    assert!(!p.columns[0].normalize(3e38).is_finite());
    inspect_from(&c, &p)?;
    batches(&c.data.train, &p, true, 2, |b| {
        assert_eq!(b.x, [0., 0., 0., 1., 1., 0.]);
        Ok(())
    })?;
    Ok(())
}

#[test]
fn piecewise_budgets_follow_fitted_width_but_shuffle_keeps_raw_numbers() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut c = example(dir.path(), "x,b,c,d,y,w\n0,0,0,0,0,1\n1,1,1,1,1,2\n");
    fs::write(&c.data.validation, "x,b,c,d,y\n1,2,3,4,5\n")?;
    c.schema.features = ["x", "b", "c", "d"].map(String::from).to_vec();
    c.training.batch_size = 65_536;
    c.training.shuffle_batches = 1;
    let scalar = inspect(&c)?;
    c.schema.piecewise_bins = [
        ("x".into(), 64),
        ("b".into(), 64),
        ("c".into(), 64),
        ("d".into(), 59),
    ]
    .into();
    let scan = inspect(&c)?;
    assert_eq!(scan.profile.inputs(), 255);
    assert_eq!(scan.buffers.batch_bytes, MAX_BATCH_BYTES);
    assert_eq!(scan.buffers.shuffle_bytes, scalar.buffers.shuffle_bytes);
    c.training.weight_column = Some("w".into());
    assert!(
        inspect(&c)
            .unwrap_err()
            .to_string()
            .contains("encoded batch")
    );
    c.training.weight_column = None;
    c.schema.piecewise_bins.insert("d".into(), 64);
    assert!(
        inspect(&c)
            .unwrap_err()
            .to_string()
            .contains("encoded batch")
    );
    // All four requested 64-interval columns now collapse to one channel each.
    fs::write(&c.data.train, "x,b,c,d,y\n0,0,0,0,0\n0,0,0,0,1\n")?;
    assert_eq!(inspect(&c)?.buffers, scalar.buffers);
    Ok(())
}

#[test]
fn row_weights_are_training_only_and_keep_physical_statistics() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut c = example(dir.path(), "kind,x,w,y\nA,0,1,0\nB,2,3,2\nC,10,0,4\n");
    c.schema.categorical.push("kind".into());
    fs::write(&c.data.validation, "x,kind,y,w\n1,C,1,unused\n")?;
    for name in ["", " w", "w\nx", "x", "kind", "y"] {
        c.training.weight_column = Some(name.into());
        assert!(c.validate().is_err(), "{name:?}");
    }
    c.training.weight_column = None;
    let plain = inspect(&c)?;
    c.training.weight_column = Some("w".into());
    for mode in [TargetScaling::Standard, TargetScaling::Robust] {
        c.schema.target_scaling = mode;
        let scan = inspect(&c)?;
        let weights = scan.row_weights.unwrap();
        assert_eq!((weights.positive_rows, weights.zero_rows), (2, 1));
        assert_eq!((weights.sum, weights.effective_rows), (4., 1.6));
        assert_eq!(scan.profile.target.mean, 2.);
        assert_eq!(scan.profile.columns[0].mean, 4.);
        assert_eq!(scan.profile.vocabularies, plain.profile.vocabularies);
        assert!(scan.profile.vocabularies[0].id(Some("C")).is_some());
        assert_eq!(
            scan.buffers.batch_bytes,
            plain.buffers.batch_bytes + 4 * c.training.batch_size
        );
        assert_eq!(
            scan.buffers.shuffle_bytes,
            plain.buffers.shuffle_bytes + 4 * plain.buffers.shuffle_rows
        );
    }
    c.schema.target_scaling = TargetScaling::Standard;
    c.schema.task = Task::Binary;
    fs::write(
        &c.data.train,
        "x,y,w,kind\n0,0,1e-6,A\n1,1,0e-50,A\n2,0,1E6,B\n",
    )?;
    let scan = inspect(&c)?;
    let weights = scan.row_weights.unwrap();
    assert_eq!(weights.positive_by_class.unwrap(), [2, 0]);
    assert_eq!((weights.min_positive, weights.max), (1e-6, 1e6));
    fs::write(&c.data.train, "x,y,w,kind\n0,1,0,A\n1,1,2,Z\n")?;
    assert!(inspect(&c).is_err());
    let frozen = inspect_from(&c, &scan.profile)?;
    assert_eq!(frozen.profile, scan.profile);
    assert_eq!(
        frozen.row_weights.unwrap().positive_by_class.unwrap(),
        [0, 1]
    );
    Ok(())
}

#[test]
fn bad_row_weights_never_become_missing_values_or_zero() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut c = example(dir.path(), "x,y\n1,2");
    c.training.weight_column = Some("cost".into());
    assert!(format!("{:#}", inspect(&c).unwrap_err()).contains("missing CSV column cost"));
    for bad in [
        "",
        "NA",
        "NaN",
        "inf",
        "-1",
        "1e-400",
        "-1e-400",
        "0.00000099999999",
        "1000000.001",
    ] {
        fs::write(&c.data.train, format!("cost,x,y\n1,0,1\n{bad},2,4"))?;
        let error = format!("{:#}", inspect(&c).unwrap_err());
        assert!(error.contains("row 2") && error.contains("cost"), "{error}");
    }
    fs::write(&c.data.train, "cost,x,y\n0,1,0\n0,1,2")?;
    assert!(
        inspect(&c)
            .unwrap_err()
            .to_string()
            .contains("positive weight")
    );
    c.schema.task = Task::Ranking;
    c.schema.group = Some("q".into());
    assert!(c.validate().unwrap_err().to_string().contains("ranking"));
    Ok(())
}

#[test]
fn row_weights_fit_both_input_budgets_before_and_after_encoding() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut csv = String::from("x,y,city,cost\n");
    for i in 0..251 {
        csv.push_str(&format!("0,0,{i},1\n"));
    }
    let mut c = example(dir.path(), csv);
    fs::write(&c.data.validation, "x,y,city\n1,2,0\n")?;
    c.schema.categorical = vec!["city".into()];
    c.training.batch_size = 65_536;
    c.training.shuffle_batches = 1;
    let plain = inspect(&c)?;
    assert_eq!(plain.buffers.batch_bytes, MAX_BATCH_BYTES);
    c.training.weight_column = Some("cost".into());
    assert!(
        inspect(&c)
            .unwrap_err()
            .to_string()
            .contains("encoded batch")
    );
    assert!(inspect_from(&c, &plain.profile).is_err());
    c.schema.categorical.clear();
    c.training.shuffle_batches = 64;
    let weighted = inspect(&c)?;
    assert_eq!(weighted.buffers.shuffle_bytes, MAX_BATCH_BYTES);
    c.training.shuffle_batches = 65;
    assert!(c.validate().is_err());
    c.training.shuffle_batches = 1;
    c.schema.features = (0..128).map(|i| format!("x{i}")).collect();
    c.training.batch_size = 65_280;
    assert!(c.validate().is_err());
    c.training.weight_column = None;
    c.validate()
}

#[test]
fn ranking_work_counts_distinct_grades_and_caps_each_query_independently() -> Result<()> {
    let dir = tempfile::tempdir()?;
    // Four unequal pairs for one high and four low, exactly 4096 for 64×64,
    // then 4160 for 64×65. The final query has three grades (2×2 + 4×1).
    let mut csv = String::from("group,x,y\n");
    for (key, low, high) in [("a", 4, 1), ("b", 64, 64), ("c", 64, 65), ("d", 2, 2)] {
        csv.push_str(&format!("{key},1,0\n").repeat(low));
        csv.push_str(&format!("{key},2,6\n").repeat(high));
    }
    csv.push_str("d,3,31\n");
    let mut c = example(dir.path(), &csv);
    c.schema.task = Task::Ranking;
    c.schema.group = Some("group".into());
    c.training.batch_size = 129;
    fs::write(&c.data.validation, "group,x,y\ne,1,0\ne,2,1\n")?;
    let scan = inspect(&c)?;
    assert_eq!(
        scan.ranking_pairs,
        Some(RankingPairs {
            queries: 4,
            longest_query: 129,
            unequal_pairs: 8268,
            pairs_per_epoch: 8204,
            sampled_queries: 1,
        })
    );
    assert_eq!(
        inspect_from(&c, &scan.profile)?.ranking_pairs,
        scan.ranking_pairs
    );
    c.training.shuffle_batches = 1;
    c.training.seed = u64::MAX;
    let sampled = scan.preview_query(&c, 2, 3)?;
    assert_eq!(sampled.group, "c");
    assert_eq!(sampled.pair_seed, 5);
    assert_eq!(sampled.unequal_pairs, 4160);
    assert_eq!(sampled.pairs.len(), 4096);
    assert_eq!(
        sampled
            .pairs
            .iter()
            .collect::<std::collections::BTreeSet<_>>()
            .len(),
        4096
    );
    assert!(
        sampled
            .pairs
            .iter()
            .all(|[hi, lo]| (197..262).contains(hi) && (133..197).contains(lo))
    );
    assert_ne!(scan.preview_query(&c, 1, 3)?.pairs, sampled.pairs);
    for (epoch, query) in [(0, 1), (c.training.epochs + 1, 1), (1, 0), (1, 5)] {
        assert!(scan.preview_query(&c, epoch, query).is_err());
    }
    c.training.batch_size -= 1;
    assert!(scan.preview_query(&c, 1, 1).is_err());
    assert!(
        inspect(&c)
            .unwrap_err()
            .to_string()
            .contains("exceeds batch_size")
    );
    c.training.batch_size += 1;
    // A replacement outside the requested block must also invalidate the preview.
    fs::write(&c.data.train, csv.replace("d,3,31", "d,4,31"))?;
    assert!(scan.preview_query(&c, 1, 1).is_err());
    fs::write(&c.data.train, csv + "f,1,1\nf,2,1\n")?;
    assert!(
        inspect(&c)
            .unwrap_err()
            .to_string()
            .contains("two relevance levels")
    );
    Ok(())
}

#[test]
fn ranking_preview_compares_fitted_inputs_including_pooled_and_missing_values() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut c = example(
        dir.path(),
        "q,x,city,y\na,0,R,1\na,-0,S,0\na,,S,0\na,1,T,0\na,-1,T,0\n",
    );
    c.schema.task = Task::Ranking;
    c.schema.group = Some("q".into());
    c.schema.categorical = vec!["city".into()];
    c.schema.min_frequency = Some(3);
    fs::write(&c.data.validation, "q,x,city,y\nv,1,T,1\n")?;
    let scan = inspect(&c)?;
    // All three cities are pooled. The missing x has the same normalized
    // value as 0, but the flag distinguishes it. Signed zero does not.
    let view = scan.preview_query(&c, 1, 1)?;
    assert_eq!(view.input_differences, [0, 1, 1, 1]);
    fs::write(
        &c.data.train,
        "q,x,city,y\na,0,U,1\na,0,V,0\na,0,,0\na,1,R,0\n",
    )?;
    // Frozen vocabulary: U and V are both unseen (no slot), while a missing
    // city has a dedicated slot. Two different one-hot bits are one input.
    let warm = inspect_from(&c, &scan.profile)?;
    assert_eq!(warm.preview_query(&c, 1, 1)?.input_differences, [0, 1, 2]);
    // A forced collision makes U and V indistinguishable even without pooling.
    c.schema.min_frequency = None;
    c.schema.hash_buckets.insert("city".into(), 1);
    let hashed = inspect(&c)?;
    assert_eq!(hashed.preview_query(&c, 1, 1)?.input_differences, [0, 1, 1]);
    c.schema.piecewise_bins.insert("x".into(), 4);
    let ramps = inspect(&c)?;
    // The missing flag is separate from a zero ramp at the observed minimum.
    // Crossing several intervals still changes only one raw feature.
    fs::write(
        &c.data.train,
        "q,x,city,y\na,0,U,1\na,-1,V,0\na,,S,0\na,1,,0\n",
    )?;
    let warm = inspect_from(&c, &ramps.profile)?;
    assert_eq!(warm.preview_query(&c, 1, 1)?.input_differences, [0, 1, 2]);
    Ok(())
}

#[test]
fn robust_target_uses_only_training_quartiles_and_is_frozen_on_warm_start() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut c = example(dir.path(), "x,y\n1,-10\n2,9\n3,1\n4,10000\n5,0\n");
    let standard = inspect(&c)?;
    assert!(standard.target_quartiles.is_none());
    c.schema.target_scaling = TargetScaling::Robust;
    let fit = inspect(&c)?;
    assert_eq!(fit.inputs, standard.inputs);
    assert_eq!(fit.profile.columns, standard.profile.columns);
    assert_eq!(
        fit.target_quartiles,
        Some(TargetQuartiles {
            q1: 0.,
            median: 1.,
            q3: 9.,
            spill_bytes: 0
        })
    );
    assert_eq!(fit.profile.target.mean, 1.);
    assert_eq!(fit.profile.target.std, 9. / 1.3489795003921634);
    fs::write(&c.data.validation, "x,y\n0,-100000\n")?;
    assert_eq!(inspect(&c)?.profile, fit.profile);
    fs::write(&c.data.train, "x,y\n1,60\n2,60\n3,60\n4,60\n5,99999\n")?;
    assert_eq!(inspect(&c)?.profile.target, Scale { mean: 60., std: 1. });
    let frozen = inspect_from(&c, &fit.profile)?;
    assert_eq!(frozen.profile, fit.profile);
    assert!(frozen.target_quartiles.is_none());
    assert!(inspect_from(&c, &standard.profile).is_err());
    fs::write(&c.data.train, "x,y\n1,0\n2,0\n3,1e-20\n4,1e-20\n5,3e38\n")?;
    assert!(
        inspect(&c)
            .unwrap_err()
            .to_string()
            .contains("target overflow")
    );
    Ok(())
}

#[test]
fn validate_huber_bounds_on_the_fitted_scale() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut c = example(dir.path(), "x,y\n1,16\n2,24\n"); // center 20, divisor 4
    for delta in [1e-6, 0.5, 1e6] {
        let cutoff = 4. * delta;
        c.training.huber_cutoff = Some(cutoff);
        let raw = inspect(&c)?;
        assert_eq!(raw.huber, Some(HuberThreshold { delta, cutoff }));
        c.training.huber_cutoff = None;
        c.training.huber_delta = Some(delta);
        assert_eq!(inspect(&c)?.huber, raw.huber);
        c.training.huber_delta = None;
    }
    for cutoff in [1e-6, 4_000_001.] {
        c.training.huber_cutoff = Some(cutoff);
        c.validate()?;
        assert!(
            inspect(&c)
                .unwrap_err()
                .to_string()
                .contains("target divisor")
        );
    }
    c.schema.target_scaling = TargetScaling::Robust;
    c.training.huber_cutoff = Some(0.125);
    fs::write(&c.data.train, "x,y\n1,3\n2,3\n3,3\n4,3\n5,10000\n")?;
    let flat = inspect(&c)?;
    assert_eq!(flat.huber.unwrap().delta, 0.125);
    Ok(())
}

#[test]
fn describe_distinguishes_missing_constant_and_shifted_columns() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut c = example(
        dir.path(),
        "x,flat,empty,y\n0,5,,8\n2,5,NA,4\n,5,null,100\n",
    );
    c.schema.features.extend(["flat".into(), "empty".into()]);
    fs::write(
        &c.data.validation,
        "empty,x,flat\n9,-1,NA\n,2,5\n,5,6\n,,\n",
    )?;
    let report = describe(&c, &["y", "x", "flat", "empty"])?;
    assert_eq!(
        report.row_shift,
        RowShift {
            outside_numeric_range: 2, // x and flat are both above range on the third row
            no_numeric_reference: 1,
            unseen_category: 0,
            novel_input: 2,
            missing_input: 4,
        }
    );
    let x = &report.numeric[0];
    assert_eq!(
        (x.train.zeros, x.train.missing, x.train.observed),
        (1, 1, 2)
    );
    assert_eq!((x.train.mean, x.train.std), (Some(1.), Some(1.)));
    assert_eq!((x.comparison.mean, x.mean_shift_std), (Some(2.), Some(1.)));
    assert_eq!((x.below_train_min, x.above_train_max), (Some(1), Some(1)));
    let flat = &report.numeric[1];
    assert_eq!((flat.train.std, flat.mean_shift_std), (Some(0.), None));
    assert_eq!(flat.above_train_max, Some(1));
    let empty = &report.numeric[2];
    assert_eq!(
        (empty.train.mean, empty.train.std, empty.above_train_max),
        (None, None, None)
    );
    assert_eq!(report.target.numeric.unwrap().max, Some(100.));
    assert_eq!(report.correlations.len(), 6);
    assert_eq!(report.correlations[0].pairs, 2);
    assert_eq!(report.correlations[0].pearson, Some(-1.));
    assert!(report.correlations[1..].iter().all(|p| p.pearson.is_none()));
    for names in [&["x"][..], &["x", "x"], &["other", "x"], &["x"; 33]] {
        assert!(describe(&c, names).is_err());
    }
    Ok(())
}

#[test]
fn describe_counts_overlapping_input_changes_once_per_row() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut c = example(dir.path(), "x,a,b,z,y\n1,k,r,,0\n2,k,s,,1\n");
    c.schema.features.push("z".into());
    c.schema.categorical = vec!["a".into(), "b".into()];
    c.schema.min_frequency = Some(2);
    fs::write(
        &c.data.validation,
        "a,b,x,z\nk,r,1,\nnew,new,3,5\nk,new,2,\nNA,k,,\n,null,,\nk,s,1,0\n",
    )?;
    let report = describe(&c, &[])?;
    assert_eq!(report.comparison.rows, 6);
    assert_eq!(report.categorical[1].comparison_rare, 2);
    assert_eq!(
        report.row_shift,
        RowShift {
            outside_numeric_range: 1,
            no_numeric_reference: 2,
            unseen_category: 3,
            novel_input: 4, // rows 1, 2, 3 and 5, zero-based
            missing_input: 4,
        }
    );
    Ok(())
}

#[test]
fn describe_counts_unseen_levels_without_extending_the_training_vocabulary() -> Result<()> {
    use std::fmt::Write;
    let dir = tempfile::tempdir()?;
    let mut c = example(
        dir.path(),
        "q,city,y\na,b,0\na,b,0\na,a,0\na,d,0\nb,c,0\nb,e,0\nb,東京,0\nb,,0\n",
    );
    c.schema = Schema::new(Task::Ranking, "y", vec![]);
    c.schema.group = Some("q".into());
    c.schema.categorical.push("city".into());
    c.schema.min_frequency = Some(2);
    let mut incoming = String::from("city,y\n b ,not-a-grade\n東京,1\nNA,0\n");
    for id in 0..5000 {
        writeln!(incoming, "city-{id},0")?;
    }
    fs::write(&c.data.validation, incoming)?;
    let report = describe(&c, &[])?;
    assert_eq!(report.train.groups, Some(2));
    assert_eq!(report.row_shift.novel_input, 5000);
    assert_eq!(report.row_shift.unseen_category, 5000);
    assert_eq!(report.row_shift.missing_input, 1);
    assert_eq!(report.target.counts[0], 8);
    assert!(report.target.numeric.is_none());
    let city = &report.categorical[0];
    assert_eq!(
        (city.train_levels, city.train_missing, city.train_rare),
        (6, 1, 5)
    );
    assert_eq!(
        (
            city.comparison_unseen,
            city.comparison_missing,
            city.comparison_rare
        ),
        (5000, 1, 1)
    );
    assert_eq!(
        city.top
            .iter()
            .map(|l| l.value.as_str())
            .collect::<Vec<_>>(),
        ["b", "a", "c", "d", "e"]
    );
    assert_eq!((city.top[0].train, city.top[0].comparison), (2, 1));
    let change = city.shift.largest.as_ref().unwrap();
    assert_eq!(change.bucket, CategoryBucket::Unseen);
    assert_eq!(change.share_change, 5000. / 5003.);
    assert_eq!(city.shift.total_variation, change.share_change);
    assert_eq!(city.shift.encoded_total_variation, change.share_change);
    assert!(describe(&c, &["y", "city"]).is_err());
    assert!(inspect(&c).is_err());
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]
    #[test]
    fn describe_correlations_match_two_pass_complete_pairs(
        values in prop::collection::vec((prop::option::of(-50i32..50), prop::option::of(-50i32..50)), 1..100)
    ) {
        use std::fmt::Write;
        let dir = tempfile::tempdir().unwrap();
        let mut csv = String::from("x,z,y\n");
        let mut pairs = vec![];
        for (x, z) in values {
            // A large offset makes E[X²] - E[X]² susceptible to cancellation.
            let x = x.map(|x| x + 10_000_000);
            let text = |n: Option<i32>| n.map(|n| n.to_string()).unwrap_or_default();
            writeln!(csv, "{},{},0", text(x), text(z)).unwrap();
            if let (Some(a), Some(b)) = (x, z) {
                pairs.push((f64::from(a), f64::from(b)));
            }
        }
        let mut c = example(dir.path(), csv);
        c.schema.features.push("z".into());
        fs::write(&c.data.validation, "z,x\n0,0\n").unwrap();
        let r = &describe(&c, &["x", "z"]).unwrap().correlations[0];
        prop_assert_eq!(r.pairs, pairs.len() as u64);
        let mx = pairs.iter().map(|(x, _)| x).sum::<f64>() / pairs.len() as f64;
        let mz = pairs.iter().map(|(_, z)| z).sum::<f64>() / pairs.len() as f64;
        let xx = pairs.iter().map(|(x, _)| (x - mx).powi(2)).sum::<f64>();
        let zz = pairs.iter().map(|(_, z)| (z - mz).powi(2)).sum::<f64>();
        let xz = pairs.iter().map(|(x, z)| (x - mx) * (z - mz)).sum::<f64>();
        if xx * zz > 0. {
            prop_assert!((r.pearson.unwrap() - xz / (xx * zz).sqrt()).abs() < 1e-8);
        } else {
            prop_assert_eq!(r.pearson, None);
        }
    }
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
    // Removing the comma would turn these two invalid fields into “¡”.
    // Validate even unused fields, before reporting an extra column.
    for row in [
        b"x,y,a,b\n1,2,\xc2,\xa1".as_slice(),
        b"x,y,a\n1,2,\xc2,\xa1",
    ] {
        let error = inspect(&example(dir.path(), row)).unwrap_err();
        assert_eq!(
            error.root_cause().to_string(),
            "invalid UTF-8 across CSV fields"
        );
    }
    let long = format!("x,y\n{},1", "2".repeat(1024 * 1024 + 1));
    assert!(inspect(&example(dir.path(), long)).is_err());
    let mut config = example(dir.path(), "x,y\n1,2.0000000001\n0,0\n1,1");
    config.schema.task = Task::Binary;
    assert!(inspect(&config).is_err());
    Ok(())
}

#[test]
fn strict_csv_checks_quotes_before_encoding_and_keeps_buffer_limits() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let file = dir.path().join("rows.csv");
    for (row, message) in [
        (b"a,\xff\"".as_slice(), "invalid CSV quoting"),
        (b"a,\"\xff", "unterminated CSV quote"),
        (b"a,\xff", "CSV must be UTF-8"),
        (b"a,\xc2,\xa1", "invalid UTF-8 across CSV fields"),
    ] {
        fs::write(&file, [b"id,x\n".as_slice(), row].concat())?;
        assert_eq!(
            CsvFolds::from_csv(&file, "id", 2, 42)
                .unwrap_err()
                .to_string(),
            message
        );
    }
    // A final field at EOF can use the very last decoded byte.
    for (row, extra, message) in [
        ("x".repeat(1 << 20), "x", "decoded CSV record exceeds 1 MiB"),
        (",".repeat(4095), ",", "CSV exceeds 4096 fields"),
    ] {
        fs::write(&file, format!("first\n{row}"))?;
        let (mut csv, _) = Decoder::open_strict(&file, false)?;
        let fields = csv.read()?.unwrap();
        assert_eq!(fields.len(), if extra == "," { 4096 } else { 1 });
        assert_eq!(
            fields.raw_field(fields.len() - 1),
            if extra == "," { "" } else { &row }
        );
        fs::write(&file, format!("first\n{row}{extra}"))?;
        let (mut csv, _) = Decoder::open_strict(&file, false)?;
        assert_eq!(csv.read().err().unwrap().to_string(), message);
    }
    Ok(())
}

#[test]
fn deferred_unicode_row_preserves_categories_position_and_fingerprint() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let head = "q,x,y,kind,pad\r\na,1,0,first,\r\nb,2,1,\"";
    // Split the four-byte fruit across the 128 KiB input buffer boundary.
    let pad = " ".repeat(128 * 1024 - 1 - head.len());
    let data = format!("{head}{pad}🍎,\"\"赤\"\"\u{3000}\",\r\nb,3,0,,");
    let mut c = example(dir.path(), &data);
    c.schema.task = Task::Ranking;
    c.schema.group = Some("q".into());
    c.schema.categorical = vec!["kind".into()];
    let mut rows = Rows::scan(&c.data.train, &c.schema)?;
    assert_eq!(rows.next()?.unwrap().group, "a");
    let offset = rows.position();
    assert!(rows.next()?.unwrap().new_group);
    let after = rows.position();
    rows.defer_group();
    assert_eq!((rows.position(), rows.count), (offset, 1));
    let row = rows.next()?.unwrap();
    assert!(row.new_group && row.categories().eq(["🍎,\"赤\""]));
    assert_eq!(
        (row.group, row.label, row.values),
        ("b", 1., [2.].as_slice())
    );
    assert_eq!((rows.position(), rows.count), (after, 2));
    let row = rows.next()?.unwrap();
    assert!(!row.new_group && row.categories().eq([""]));
    assert!(rows.next()?.is_none());
    let fingerprint = rows.dataset()?;
    assert_eq!((fingerprint.rows, fingerprint.groups), (3, Some(2)));
    use sha2::Digest;
    assert_eq!(fingerprint.sha256, hex::encode(sha2::Sha256::digest(data)));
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
fn bucket_counts_precede_pooling_and_report_only_observable_shift() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut c = example(
        dir.path(),
        "key,blank,y\na,,1\nabc,null,2\nhello,NA,3\n, ,4\n",
    );
    c.schema.features.clear();
    c.schema.categorical = vec!["key".into(), "blank".into()];
    c.schema.hash_buckets = [("key".into(), 4), ("blank".into(), 7)].into();
    c.schema.min_frequency = Some(2);
    fs::write(
        &c.data.validation,
        "blank,key,y\n, abcd ,1\n,foo,2\n,hello,3\nnew, NULL ,4\n",
    )?;
    let p = inspect(&c)?.profile;
    let a = &p.vocabularies[0];
    assert_eq!(a.levels().len(), 0);
    assert_eq!(a.hash_buckets(), Some(4));
    // a and abc together clear the threshold; abcd was never observed.
    for token in ["a", "abc", " abcd "] {
        assert_eq!(a.bucket(token), Some(2));
        assert_eq!(a.id(Some(token)), Some(2));
    }
    assert_eq!(a.id(Some("hello")), Some(1));
    assert_eq!(a.id(Some("foo")), None);
    assert_eq!(a.id(Some("\u{3000}nUlL ")), Some(0));
    assert_eq!(p.vocabularies[1].id(Some("new")), None);
    assert_eq!(p.inputs(), 5);
    let report = describe(&c, &[])?;
    assert_eq!(report.row_shift.unseen_category, 2);
    let key = &report.categorical[0];
    assert_eq!(key.top[0].value, "b0002");
    assert_eq!((key.train_levels, key.train_rare), (2, 1));
    assert_eq!((key.comparison_rare, key.comparison_unseen), (1, 1));
    assert_eq!(key.shift.total_variation, 0.25);
    assert_eq!(report.categorical[1].train_missing, 4);
    let svg = report.category_shift_svg()?;
    assert!(svg.contains("key (4 buckets): bucket 25.00%"));
    assert!(svg.contains("unseen means a new bucket"));
    assert!(!serde_json::to_string(&report)?.contains("hello"));
    fs::write(&c.data.validation, "key,blank,y\na\tb,,1\n")?;
    assert!(describe(&c, &[]).is_err());
    assert!(inspect_from(&c, &p).is_err());
    Ok(())
}

#[test]
fn hash_and_exact_budgets_are_separate_but_share_the_projection_limit() -> Result<()> {
    use std::fmt::Write;
    let dir = tempfile::tempdir()?;
    let mut train = String::from("code,key,y\n");
    for i in 0..8192 {
        writeln!(train, "{},東京-{i},{i}", i % 4096)?;
    }
    let mut c = example(dir.path(), train);
    c.schema.features.clear();
    c.schema.categorical = vec!["code".into(), "key".into()];
    fs::write(&c.data.validation, "key,code,y\nnew,0,5\n")?;
    c.schema.min_frequency = Some(3);
    assert!(inspect(&c).unwrap_err().to_string().contains("4096 levels"));
    c.schema.min_frequency = None;
    c.schema.hash_buckets.insert("key".into(), 4096);
    let p = inspect(&c)?.profile;
    assert_eq!(p.vocabularies[0].levels().len(), 4096);
    assert_eq!(p.vocabularies[1].levels().len(), 0);
    assert!(!serde_json::to_string(&p)?.contains("東京-"));
    assert!((4096 + 4..=8192 + 4).contains(&p.inputs()));
    c.model.width = 384;
    c.validate()?;
    assert!(
        inspect(&c)
            .unwrap_err()
            .to_string()
            .contains("parameter limit")
    );
    c.model = p.model;
    c.training.batch_size = 4096;
    assert!(
        p.training_buffers(&c.training)
            .unwrap_err()
            .to_string()
            .contains("encoded batch")
    );
    Ok(())
}

#[test]
#[ignore = "requires the pinned Lean toolchain"]
fn lean_one_hot_columns_match_the_fitted_encoder() -> Result<()> {
    let out = std::process::Command::new("lean")
        .current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("proofs"))
        .args(["--run", "OneHot.lean"])
        .output()?;
    ensure!(
        out.status.success(),
        "Lean failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = std::str::from_utf8(&out.stdout)?;
    ensure!(text.lines().count() == 1875, "incomplete one-hot fixture");
    // Level 1 occurs once; the others occur twice and get their own IDs.
    let names = ["rare", "a", "b", "c", "d"];
    let vocab = |width: usize| -> Result<Vocabulary> {
        let mut schema = Schema::new(Task::Regression, "y", vec![]);
        schema.categorical.push("a".into());
        let mut counts = categories::Counts::new(&schema);
        counts.observe(["rare"].into_iter())?;
        for &name in &names[1..width - 1] {
            counts.observe([name].into_iter())?;
            counts.observe([name].into_iter())?;
        }
        Ok(counts.finish(2).pop().unwrap())
    };
    let value = |id| match id {
        -1 => Some("unseen"),
        0 => None,
        _ => Some(names[id as usize - 1]),
    };
    let scale = Scale { mean: 0., std: 1. };
    for line in text.lines() {
        let fields = line
            .split_ascii_whitespace()
            .map(str::parse::<i32>)
            .collect::<Result<Vec<_>, _>>()?;
        let [offset, a, b, x, y, n, ref columns @ ..] = fields[..] else {
            anyhow::bail!("invalid one-hot fixture")
        };
        assert_eq!(columns.len(), n as usize);
        let p = Profile {
            schema: Schema {
                categorical: vec!["a".into(), "b".into()],
                ..Schema::new(Task::Regression, "y", vec![])
            },
            columns: vec![],
            target: scale,
            model: Model::default(),
            vocabularies: vec![vocab(a as usize)?, vocab(b as usize)?],
            piecewise_edges: vec![],
        };
        let ids = p.category_indices(offset as usize, [value(x), value(y)].into_iter());
        assert!(ids.eq(columns.iter().map(|&j| j as usize)), "{line}");
    }
    Ok(())
}

#[test]
fn packed_budget_is_independent_of_levels_but_dense_batch_is_not() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut c = example(dir.path(), "x,a,b,y\n1,Lima,NA,1\n,Oslo,a,2\n");
    c.schema.categorical = vec!["a".into(), "b".into()];
    fs::write(&c.data.validation, "x,a,b,y\n3,Lima,other,4\n")?;
    c.training.batch_size = 65_536;
    c.training.shuffle_batches = 64;
    let scan = inspect(&c)?;
    assert_eq!(scan.buffers.shuffle_rows, 4_194_304);
    assert_eq!(scan.buffers.shuffle_bytes, MAX_BATCH_BYTES);
    assert_eq!(scan.buffers.max_shuffle_batches, 64);
    assert_eq!(scan.buffers.batch_bytes, 65_536 * 10 * 4);
    c.training.shuffle_batches += 1;
    assert!(scan.profile.training_buffers(&c.training).is_err());
    c.training.shuffle_batches = 1;
    let many = (0..260)
        .map(|i| format!("1,city{i},a,1\n"))
        .collect::<String>();
    fs::write(&c.data.train, format!("x,a,b,y\n{many}"))?;
    assert!(
        inspect(&c)
            .unwrap_err()
            .to_string()
            .contains("encoded batch")
    );
    c.training.batch_size /= 2;
    let wider = inspect(&c)?;
    assert_eq!(wider.buffers.max_shuffle_batches, 128);
    assert!(wider.buffers.batch_bytes > scan.buffers.batch_bytes);
    Ok(())
}

#[test]
fn packed_queries_match_frozen_dense_rows_at_every_restart() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut c = example(dir.path(), "q,x,a,b,y\nz,1,a,x,0\nz,2,b,y,1\nz,3,b,y,2\n");
    c.schema.task = Task::Ranking;
    c.schema.group = Some("q".into());
    c.schema.categorical = vec!["a".into(), "b".into()];
    c.schema.min_frequency = Some(2);
    c.training.batch_size = 4;
    c.training.shuffle_batches = 2;
    fs::write(&c.data.validation, "q,x,a,b,y\nv,2,a,x,1\nv,3,b,y,0\n")?;
    let p = inspect(&c)?.profile;
    let mut csv = String::from("q,x,a,b,y\r\n");
    let mut ranges = vec![];
    let mut id = 0;
    for (q, size) in [2, 4, 3, 2, 3].into_iter().enumerate() {
        ranges.push(id..id + size);
        for i in 0..size {
            let row = ["NA,unseen,y", "-0,a,new", "3,b,x", "4,,"][i];
            csv.push_str(&format!("{q},{row},{id}\r\n"));
            id += 1;
        }
    }
    fs::write(&c.data.train, csv)?;
    let scan = inspect_from(&c, &p)?;
    assert_eq!(scan.buffers.shuffle_bytes, 2 * (4 * 12 + 8));
    assert!(scan.preview_batch(&c.training, 1, 1).is_err());
    let mut dense = Vec::new();
    batches(&c.data.train, &p, true, 3, |b| {
        dense.extend(
            b.x.chunks_exact(p.inputs())
                .map(|row| row.iter().map(|x| x.to_bits()).collect::<Vec<_>>()),
        );
        Ok(())
    })?;
    let mut shuffle = Shuffle::new(&p, &c.training, scan.inputs.train.rows);
    let mut collect = |cursor| -> Result<Vec<_>> {
        let mut epoch = Epoch::new(&c.data.train, &p, &c.training, 3, cursor, &mut shuffle)?;
        let mut result = vec![];
        while let Some((batch, cursor)) = epoch.next()? {
            let ids = batch.y.iter().map(|&x| x as usize).collect::<Vec<_>>();
            assert!(ranges.iter().any(|r| r.clone().eq(ids.iter().copied())));
            assert_eq!(batch.x.len(), ids.len() * p.inputs());
            for (&i, row) in ids.iter().zip(batch.x.chunks_exact(p.inputs())) {
                assert!(row.iter().map(|x| x.to_bits()).eq(dense[i].iter().copied()));
            }
            result.push((ids, cursor));
        }
        Ok(result)
    };
    let full = collect(Cursor::default())?;
    assert_eq!(full.len(), ranges.len());
    for (i, (ids, cursor)) in full.iter().enumerate() {
        let view = scan.preview_query(&c, 4, i as u64 + 1)?;
        let block = &ranges[i / 2 * 2..(i / 2 * 2 + 2).min(ranges.len())];
        assert_eq!(view.block_start, block[0].start as u64);
        assert_eq!(
            view.block_rows,
            block.iter().map(|r| r.len()).sum::<usize>()
        );
        assert_eq!(view.first_row, ids[0] as u64);
        assert_eq!(
            view.grades.iter().map(|&g| g as usize).collect::<Vec<_>>(),
            *ids
        );
        assert_eq!(
            view.group.parse::<usize>()?,
            ranges.iter().position(|r| r.start == ids[0]).unwrap()
        );
        assert_eq!(view.pairs.len(), ids.len() * (ids.len() - 1) / 2);
        assert_eq!(view.pairs[0], [ids[1] as u64, ids[0] as u64]);
        assert_eq!(collect(*cursor)?, full[i + 1..]);
    }
    let mut split = full[0].1;
    split.consumed = 1;
    assert!(
        collect(split)
            .unwrap_err()
            .to_string()
            .contains("splits a query")
    );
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
        let mut csv = String::from("x,y,w");
        for i in 0..n { write!(csv, "\r\n\"{}\",{i},{}", 3*i, i+1).unwrap(); }
        let mut c = example(dir.path(),csv);
        c.training.weight_column = Some("w".into());
        let scan = inspect(&c).unwrap();
        let settings = Training {batch_size:size,shuffle_batches:blocks,seed,..c.training};
        let mut shuffle = Shuffle::new(&scan.profile, &settings, scan.inputs.train.rows);
        let mut collect = |cursor| {
            let mut epoch = Epoch::new(&c.data.train,&scan.profile,&settings,3,cursor,&mut shuffle).unwrap();
            let mut results = vec![];
            while let Some((b,cursor)) = epoch.next().unwrap() {
                assert!(b.weights.iter().copied().eq(b.y.iter().map(|y| y + 1.)));
                results.push((b.y.clone(),cursor));
            }
            results
        };
        let full = collect(Cursor::default());
        for (i, (labels, _)) in full.iter().enumerate() {
            let planned = scan.preview_batch(&settings, 4, i as u64 + 1).unwrap();
            prop_assert_eq!(planned.row_ids, labels.iter().map(|v| *v as u64).collect::<Vec<_>>());
        }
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
