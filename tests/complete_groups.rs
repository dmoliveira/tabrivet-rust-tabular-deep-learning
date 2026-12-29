use anyhow::Result;
use tabrivet::matrix::{CompleteGroupRobust, DenseMatrix};

fn options(recenter: bool) -> CompleteGroupRobust {
    CompleteGroupRobust {
        mad_scale: 1.4826,
        scale_floor: 0.1,
        clip: 2.,
        recenter,
    }
}

fn fixture() -> Result<(DenseMatrix, Vec<i64>)> {
    Ok((
        DenseMatrix::from_flat(
            2,
            vec![
                1., 9., 110., 0., 3., 9., 100., 2., 5., 9., 120., 1., 99., 9., 1000., 9.,
            ],
        )?,
        vec![7, 4, 7, 4, 7, 4, 7, 4],
    ))
}

fn close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!((a - b).abs() <= 1e-6, "element {i}: {a} != {b}");
    }
}

#[test]
fn interleaved_fixture_matches_the_independent_reference() -> Result<()> {
    let (x, groups) = fixture()?;
    let original = x.clone();
    let bytes = x.complete_group_robust_bytes(&groups)?;
    assert_eq!(
        bytes,
        16 * size_of::<f32>() + 8 * size_of::<(i64, usize)>() + 8 * size_of::<f64>()
    );
    assert!(
        x.normalize_complete_groups(&groups, options(true), bytes - 1)
            .is_err()
    );
    let result = x.normalize_complete_groups(&groups, options(true), bytes)?;
    close(
        result.as_flat(),
        &[
            -1.258802,
            0.,
            -0.58431137,
            -1.258802,
            -0.58431137,
            0.,
            -1.258802,
            0.09017941,
            0.09017941,
            0.,
            0.09017941,
            -0.58431137,
            1.752934,
            0.,
            1.752934,
            1.752934,
        ],
    );
    assert_eq!(x, original);
    for group in [4, 7] {
        for column in 0..2 {
            let values: Vec<_> = result
                .rows()
                .zip(&groups)
                .filter_map(|(row, &key)| (key == group).then_some(f64::from(row[column])))
                .collect();
            assert!((values.iter().sum::<f64>() / values.len() as f64).abs() < 1e-6);
        }
    }
    Ok(())
}

#[test]
fn row_order_key_renaming_and_group_isolation_hold() -> Result<()> {
    let (x, groups) = fixture()?;
    let budget = x.complete_group_robust_bytes(&groups)?;
    let baseline = x.normalize_complete_groups(&groups, options(true), budget)?;
    for order in [[6, 3, 4, 1, 0, 7, 2, 5], [7, 6, 5, 4, 3, 2, 1, 0]] {
        let reordered = x.select_rows(&order, std::mem::size_of_val(x.as_flat()))?;
        let renamed: Vec<_> = order
            .iter()
            .map(|&i| if groups[i] == 7 { i64::MIN } else { i64::MAX })
            .collect();
        let got = reordered.normalize_complete_groups(&renamed, options(true), budget)?;
        let expected: Vec<_> = order
            .iter()
            .flat_map(|&i| baseline.row(i).unwrap().iter().copied())
            .collect();
        close(got.as_flat(), &expected);
    }

    let mut changed = x.as_flat().to_vec();
    for (row, &key) in groups.iter().enumerate() {
        if key == 4 {
            changed[row * 2] += 1234.;
            changed[row * 2 + 1] -= 100.;
        }
    }
    let changed = DenseMatrix::from_flat(2, changed)?;
    let transformed = changed.normalize_complete_groups(&groups, options(true), budget)?;
    for (row, &key) in groups.iter().enumerate() {
        if key == 7 {
            assert_eq!(transformed.row(row)?, baseline.row(row)?);
        }
    }
    Ok(())
}

#[test]
fn floor_singletons_and_post_clip_centering_are_explicit() -> Result<()> {
    let x = DenseMatrix::from_flat(1, vec![1., 1., 1., 10., 99.])?;
    let groups = [0u64, 0, 0, 0, u64::MAX];
    let budget = x.complete_group_robust_bytes(&groups)?;
    let clipped = x.normalize_complete_groups(&groups, options(false), budget)?;
    assert_eq!(clipped.as_flat(), [0., 0., 0., 2., 0.]);
    let centered = x.normalize_complete_groups(&groups, options(true), budget)?;
    assert_eq!(centered.as_flat(), [-0.5, -0.5, -0.5, 1.5, 0.]);

    let x = DenseMatrix::from_flat(1, vec![-100., -100., -1., 0., 1., 2., 100.])?;
    let groups = [9; 7];
    let budget = x.complete_group_robust_bytes(&groups)?;
    let clipped = x.normalize_complete_groups(&groups, options(false), budget)?;
    assert!(clipped.as_flat().iter().all(|v| v.abs() <= 2.));
    let centered = x.normalize_complete_groups(&groups, options(true), budget)?;
    assert!(centered.as_flat().iter().any(|v| *v > 2.));
    Ok(())
}

#[test]
fn uncentered_output_stays_inside_nonrepresentable_clip_bounds() -> Result<()> {
    let x = DenseMatrix::from_flat(1, vec![-10., 0., 10.])?;
    let groups = [4, 4, 4];
    let budget = x.complete_group_robust_bytes(&groups)?;
    for clip in [0.1_f64, 0.7, 1e-45] {
        let mut opt = options(false);
        opt.mad_scale = 1.;
        opt.clip = clip;
        let result = x.normalize_complete_groups(&groups, opt, budget)?;
        assert!(result.as_flat().iter().all(|&v| f64::from(v).abs() <= clip));
        let rounded = clip as f32;
        let inward = if f64::from(rounded) > clip {
            rounded.next_down()
        } else {
            rounded
        };
        assert_eq!(result.as_flat(), [-inward, 0., inward]);
    }
    Ok(())
}

#[test]
fn finite_f32_extremes_and_subnormals_keep_f64_statistics() -> Result<()> {
    let opts = CompleteGroupRobust {
        mad_scale: 1.,
        scale_floor: f64::MIN_POSITIVE,
        clip: 2.,
        recenter: false,
    };
    for magnitude in [f32::MAX, f32::from_bits(1)] {
        let x = DenseMatrix::from_flat(1, vec![-magnitude, 0., magnitude])?;
        let keys = [0, 0, 0];
        let budget = x.complete_group_robust_bytes(&keys)?;
        let output = x.normalize_complete_groups(&keys, opts, budget)?;
        assert_eq!(output.as_flat(), [-1., 0., 1.]);

        let x = DenseMatrix::from_flat(1, vec![-magnitude, magnitude])?;
        let keys = [0, 0];
        let budget = x.complete_group_robust_bytes(&keys)?;
        let output = x.normalize_complete_groups(&keys, opts, budget)?;
        assert_eq!(output.as_flat(), [-1., 1.]);
    }
    Ok(())
}

#[cfg(feature = "train")]
#[test]
fn independently_collected_complete_groups_work_with_ridge() -> Result<()> {
    use tabrivet::matrix::ridge::Config;

    let train = DenseMatrix::from_flat(1, vec![1., 3., 5., 101., 103., 105.])?;
    let train_groups = [7_i64, 7, 7, 4, 4, 4];
    let budget = train.complete_group_robust_bytes(&train_groups)?;
    let train = train.normalize_complete_groups(&train_groups, options(true), budget)?;

    let validation = DenseMatrix::from_flat(1, vec![201., 203., 205.])?;
    let validation_groups = [12_i64, 12, 12];
    let budget = validation.complete_group_robust_bytes(&validation_groups)?;
    let validation =
        validation.normalize_complete_groups(&validation_groups, options(true), budget)?;
    let config = Config::new(1.);
    let fit = config.fit_classifier(
        &train,
        &[0, 0, 1, 0, 0, 1],
        2,
        config.classifier_bytes(1, 2)?,
    )?;
    let margins = fit
        .model
        .decision_function(&validation, 3 * 2 * size_of::<f64>())?;
    assert_eq!(margins.len(), 6);
    assert_eq!(fit.model.class(&margins[0..2])?, 0);
    assert_eq!(fit.model.class(&margins[4..6])?, 1);
    Ok(())
}

#[test]
fn invalid_options_keys_and_unrepresentable_outputs_are_rejected() -> Result<()> {
    let x = DenseMatrix::from_flat(1, vec![0., 1., 2.])?;
    let keys = [1, 1, 1];
    assert!(x.complete_group_robust_bytes(&keys[..2]).is_err());
    for bad in [0., -0., -1., f64::NAN, f64::INFINITY] {
        let mut o = options(true);
        o.mad_scale = bad;
        assert!(x.normalize_complete_groups(&keys, o, usize::MAX).is_err());
        o = options(true);
        o.scale_floor = bad;
        assert!(x.normalize_complete_groups(&keys, o, usize::MAX).is_err());
        o = options(true);
        o.clip = bad;
        assert!(x.normalize_complete_groups(&keys, o, usize::MAX).is_err());
    }
    let tiny = f64::from_bits(1);
    let huge = CompleteGroupRobust {
        mad_scale: tiny,
        scale_floor: tiny,
        clip: f64::MAX,
        recenter: false,
    };
    assert!(
        x.normalize_complete_groups(&keys, huge, usize::MAX)
            .is_err()
    );
    assert!(DenseMatrix::from_flat(1, vec![f32::NAN]).is_err());
    Ok(())
}

#[test]
fn export_varied_cases_for_an_independent_numpy_check() -> Result<()> {
    for case in 0..24usize {
        let rows = 5 + (case * 13 % 37);
        let width = 1 + (case * 7 % 9);
        let groups: Vec<i64> = (0..rows)
            .map(|i| ((i * 17 + case * 3) % (1 + case % 7)) as i64 * 1_000_003 - 5_000_000)
            .collect();
        let values: Vec<f32> = (0..rows * width)
            .map(|i| (((i * 73 + case * 19) % 257) as f32 - 128.) / 7.)
            .collect();
        let x = DenseMatrix::from_flat(width, values.clone())?;
        let opt = CompleteGroupRobust {
            mad_scale: [0.5, 1.4826, 3.][case % 3],
            scale_floor: [0.01, 0.1, 1.][case % 3],
            clip: [0.75, 2., 4.][case % 3],
            recenter: case % 2 == 0,
        };
        let bytes = x.complete_group_robust_bytes(&groups)?;
        let out = x.normalize_complete_groups(&groups, opt, bytes)?;
        println!(
            "NUMPY_CASE {}",
            serde_json::json!({
                "rows":rows,"width":width,"groups":groups,"values":values,
                "mad_scale":opt.mad_scale,"scale_floor":opt.scale_floor,
                "clip":opt.clip,"recenter":opt.recenter,"output":out.as_flat()
            })
        );
    }
    Ok(())
}
