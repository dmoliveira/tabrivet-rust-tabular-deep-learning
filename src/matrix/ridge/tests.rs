use super::*;

#[test]
fn restored_model_predicts_across_storage_formats_and_checks_costs() -> Result<()> {
    let model = Ridge::from_parameters(vec![2., -1.5], 3.)?;
    let dense = DenseMatrix::from_flat(2, vec![0., 0., 1., 2., -3., 0.])?;
    let sparse = CsrMatrix::from_triplets(3, 2, [(1, 0, 1.), (1, 1, 2.), (2, 0, -3.)])?;
    assert_eq!(model.predict(&dense, 24)?, [3., 2., -3.]);
    assert_eq!(model.predict_sparse(&sparse, 24)?, [3., 2., -3.]);
    assert!(model.predict(&dense, 23).is_err());
    assert!(model.predict_sparse(&sparse, 23).is_err());
    let short = Ridge::from_parameters(vec![1.], 0.)?;
    assert!(short.predict(&dense, 24).is_err());
    assert!(short.predict_sparse(&sparse, 24).is_err());
    assert!(Ridge::from_parameters(vec![], 0.).is_err());
    assert!(Ridge::from_parameters(vec![f64::INFINITY], 0.).is_err());
    assert!(Ridge::from_parameters(vec![0.], f64::NAN).is_err());
    let large = Ridge::from_parameters(vec![f64::MAX, 0.], 0.)?;
    assert!(large.predict_sparse(&sparse, 24).is_err());
    Ok(())
}

#[cfg(feature = "train")]
#[test]
fn independent_slopes_with_implicit_zeros_and_an_empty_column() -> Result<()> {
    // After centering the columns are orthogonal, with squared norms 1, 0, 4.
    // Shrink the slopes of y = 1 + 2x - 3z by factors 1/2 and 4/5.
    let dense = DenseMatrix::from_flat(3, vec![0., 0., 0., 1., 0., 0., 0., 0., 2., 1., 0., 2.])?;
    let sparse = CsrMatrix::from_triplets(4, 3, [(1, 0, 1.), (2, 2, 2.), (3, 0, 1.), (3, 2, 2.)])?;
    let y = [1., 3., -5., -3.];
    let config = Config::new(1.);
    let budget = config.fit_bytes(3)?;
    assert_eq!(budget, 120);
    for fit in [
        config.fit(&dense, &y, budget)?,
        config.fit_sparse(&sparse, &y, budget)?,
    ] {
        assert_eq!(fit.iterations, 2);
        assert!(fit.relative_residual < 1e-12);
        assert!((fit.model.intercept() - 0.9).abs() < 1e-12);
        for (actual, expected) in fit.model.coefficients().iter().zip([1., 0., -2.4]) {
            assert!((actual - expected).abs() < 1e-12);
        }
        assert_eq!(
            fit.model.predict(&dense, 32)?,
            fit.model.predict_sparse(&sparse, 32)?
        );
    }
    assert!(config.fit_sparse(&sparse, &y, budget - 1).is_err());
    assert!(config.fit(&dense, &y, budget - 1).is_err());
    let one_step = Config {
        max_iterations: 1,
        ..config
    };
    assert!(one_step.fit(&dense, &y, budget).is_err());
    Ok(())
}

#[cfg(feature = "train")]
#[test]
fn zero_padding_across_the_wide_cutoff_preserves_the_solve() -> Result<()> {
    // Keep the active columns in order and exercise all four row remainders.
    let config = Config::new(3.);
    for n in 8..=11 {
        let y: Vec<_> = (0..n).map(|i| (i * i % 7) as f32 - 2.5).collect();
        let values = (0..n * 127).map(|i| ((i * 19 + i / 7) % 101) as f32 / 31.);
        let narrow = DenseMatrix::from_flat(127, values.collect())?;
        let reference = config.fit(&narrow, &y, config.fit_bytes(127)?)?;
        assert!(reference.iterations > 1);
        for width in [128, 129, 416] {
            let pad = width - 127;
            let mut padded = Vec::with_capacity(n * width);
            for row in narrow.rows() {
                padded.extend(std::iter::repeat_n(0., pad));
                padded.extend_from_slice(row);
            }
            let wide = DenseMatrix::from_flat(width, padded)?;
            let fit = config.fit(&wide, &y, config.fit_bytes(width)?)?;
            assert_eq!(fit.iterations, reference.iterations);
            assert_eq!(fit.relative_residual, reference.relative_residual);
            assert_eq!(fit.model.intercept(), reference.model.intercept());
            let (unused, slopes) = fit.model.coefficients().split_at(pad);
            assert!(unused.iter().all(|&x| x == 0.));
            assert_eq!(slopes, reference.model.coefficients());
        }
    }
    Ok(())
}

#[cfg(feature = "train")]
#[test]
fn collinear_columns_share_weight_and_bias_is_never_penalized() -> Result<()> {
    let x = DenseMatrix::from_flat(3, vec![-1., -1., 5., 0., 0., 5., 1., 1., 5.])?;
    let config = Config::new(2.);
    let fit = config.fit(&x, &[-1., 3., 7.], 120)?;
    assert_eq!(fit.model.intercept(), 3.);
    assert_eq!(fit.model.coefficients(), [4. / 3., 4. / 3., 0.]);
    let bias = config.fit(&x, &[9.; 3], 120)?;
    assert_eq!(bias.iterations, 0);
    assert_eq!(bias.relative_residual, 0.);
    assert_eq!(bias.model.predict(&x, 24)?, [9.; 3]);
    let empty = CsrMatrix::from_triplets(2, 100_000, [])?;
    let fit = config.fit_sparse(&empty, &[1., 5.], 4_000_000)?;
    assert_eq!(fit.model.predict_sparse(&empty, 16)?, [3.; 2]);
    Ok(())
}

#[cfg(feature = "train")]
#[test]
fn invalid_fit_requests_fail_before_solving() -> Result<()> {
    let x = DenseMatrix::from_flat(1, vec![5.])?;
    let config = Config::new(1.);
    assert!(config.fit_bytes(usize::MAX).is_err());
    assert!(config.fit(&x, &[], 40).is_err());
    assert!(config.fit(&x, &[f32::NAN], 40).is_err());
    for value in [0., -1., f64::NAN, f64::INFINITY] {
        assert!(Config::new(value).fit(&x, &[2.], 40).is_err());
        let invalid = Config {
            tolerance: value,
            ..config
        };
        assert!(invalid.fit(&x, &[2.], 40).is_err());
    }
    let no_steps = Config {
        max_iterations: 0,
        ..config
    };
    assert!(no_steps.fit(&x, &[2.], 40).is_err());
    Ok(())
}
