use super::*;

#[test]
fn restored_tables_keep_biases_and_use_only_known_sides() -> Result<()> {
    let model = Model::from_parameters(3., 2, vec![1., 2., -3.], vec![-0.5, 1., -1.])?;
    assert_eq!(model.predict(0, 0)?, 8.5); // intentionally not clipped to 5
    assert_eq!(model.predict(0, 1)?, 4.);
    assert_eq!(model.predict(u32::MAX, 0)?, 2.5);
    assert_eq!(model.predict(5, 7)?, 3.);
    let (mean, factors, users, items) = model.parameters();
    assert_eq!(
        Model::from_parameters(mean, factors, users.to_vec(), items.to_vec())?,
        model
    );
    let biases = Model::from_parameters(2., 0, vec![1.], vec![-0.5, 0.25])?;
    assert_eq!(biases.predict(0, 1)?, 3.25);
    Ok(())
}

#[test]
fn reject_invalid_tables_and_overflowing_scores() -> Result<()> {
    for (mean, factors, users, items) in [
        (0., 0, vec![], vec![1.]),
        (0., 1, vec![0., 1.], vec![2.]),
        (0., usize::MAX, vec![0.], vec![0.]),
        (f64::NAN, 0, vec![0.], vec![0.]),
        (0., 0, vec![0.], vec![f64::INFINITY]),
    ] {
        assert!(Model::from_parameters(mean, factors, users, items).is_err());
    }
    let model = Model::from_parameters(0., 1, vec![0., f64::MAX], vec![0., 2.])?;
    assert!(model.predict(0, 0).is_err());
    assert_eq!(model.predict(0, 1)?, 0.);
    Ok(())
}

#[test]
fn cold_items_restore_global_and_personal_offsets() -> Result<()> {
    let table = vec![3., -1., 1., 0., 4., 2., -1., 0.];
    let m = ColdItems::from_parameters(3, table.clone())?;
    assert_eq!(m.parameters(), (3, table.as_slice()));
    assert_eq!(m.predict(0, &[0, 1])?, 4.5);
    assert_eq!(m.predict_global(0, &[0, 1])?, 4.);
    assert_eq!(m.predict(u32::MAX, &[0])?, 2.);
    assert_eq!(m.predict(1, &[])?, 3.);
    assert_eq!(m.predict(0, &[2])?, 4.);
    for tags in [&[2, 1], &[1, 1], &[1, 3], &[0, u32::MAX]] {
        assert!(m.predict(0, tags).is_err());
        assert!(m.predict_global(0, tags).is_err());
    }
    assert!(ColdItems::from_parameters(0, table.clone()).is_err());
    assert!(ColdItems::from_parameters(3, table[..4].to_vec()).is_err());
    assert!(ColdItems::from_parameters(3, table[..7].to_vec()).is_err());
    assert!(ColdItems::from_parameters(1, vec![0., 0., 1., f64::NAN]).is_err());
    let huge = ColdItems::from_parameters(1, vec![0., 0., f64::MAX, f64::MAX])?;
    assert!(huge.predict(0, &[0]).is_err());
    Ok(())
}

#[cfg(feature = "train")]
#[test]
fn cold_items_shrink_residuals_and_count_each_observation_per_tag() -> Result<()> {
    let base = Model::from_parameters(3., 1, vec![1., 4., -1., 3.], vec![9.; 6])?;
    let train = [
        rating(0, 0, 5.),
        rating(0, 0, 5.),
        rating(1, 1, 0.),
        rating(1, 2, 5.),
    ];
    let tags: &[&[u32]] = &[&[0, 1], &[0], &[]];
    let budget = ColdItems::fit_bytes(2, 3)?;
    assert_eq!(budget, 3 * 4 * 12);
    assert!(ColdItems::fit(&base, &train, tags, 3, 2., budget - 1).is_err());
    let m = ColdItems::fit(&base, &train, tags, 3, 2., budget)?;
    // Tag 0 sees residuals +1, +1, -2. Tag 1 sees +1 twice. Tag 2 is unseen.
    assert_eq!(m.predict_global(0, &[0, 1])?, 4.5);
    assert_eq!(m.predict(0, &[0, 1])?, 4.75);
    assert_eq!(m.predict(1, &[0])?, 2. - 2. / 3.);
    assert_eq!(m.predict(1, &[1])?, 3.);
    assert_eq!(m.predict(1, &[2])?, 2.);
    assert_eq!(m.predict(2, &[1])?, 4.);
    for user in [0, 1, u32::MAX] {
        assert_eq!(m.predict(user, &[])?, base.predict(user, u32::MAX)?);
    }
    Ok(())
}

#[cfg(feature = "train")]
#[test]
fn cold_items_reject_bad_maps_ratings_and_workspace_overflow() -> Result<()> {
    let base = Model::from_parameters(0., 0, vec![0.], vec![0.])?;
    let fit = |entries: &[Rating], tags: &[&[u32]], prior| {
        ColdItems::fit(&base, entries, tags, 2, prior, 1024)
    };
    let train = [rating(0, 0, 1.)];
    for prior in [0., -1., f64::NAN, f64::INFINITY] {
        assert!(fit(&train, &[&[1]], prior).is_err());
    }
    for tags in [&[1, 1], &[1, 0], &[0, 2]] {
        assert!(fit(&train, &[tags], 1.).is_err());
    }
    assert!(fit(&train, &[], 1.).is_err());
    assert!(fit(&[], &[&[]], 1.).is_err());
    for bad in [rating(1, 0, 1.), rating(0, 1, 1.), rating(0, 0, f64::NAN)] {
        assert!(fit(&[bad], &[&[]], 1.).is_err());
    }
    assert!(fit(&[rating(0, 0, f64::MAX); 2], &[&[0]], 1.).is_err());
    assert!(ColdItems::fit_bytes(u32::MAX as usize, u32::MAX as usize).is_err());
    Ok(())
}

#[cfg(feature = "train")]
fn rating(user: u32, item: u32, value: f64) -> Rating {
    Rating { user, item, value }
}

#[cfg(feature = "train")]
#[test]
fn validation_cannot_activate_missing_ids_or_break_an_earliest_tie() -> Result<()> {
    let train = [rating(0, 1, 5.), rating(2, 1, 1.), rating(2, 0, 3.)];
    let valid = [rating(1, 2, 1.), rating(10, 9, 5.)];
    let mut config = Config::new(3, 17);
    config.epochs = 5;
    let shape = (3, 3);
    let bytes = config.fit_bytes(shape, train.len())?;
    assert_eq!(bytes, 2 * 6 * 4 * 8 + 3 * 4 + 5 * 8);
    assert!(config.fit(shape, &train, &valid, bytes - 1).is_err());
    let fit = config.fit(shape, &train, &valid, bytes)?;
    assert_eq!(fit.validation_rmse, [2.; 5]);
    assert_eq!(fit.best_epoch, 1);
    let m = fit.model;
    assert_eq!(m.predict(1, 1)?, m.predict(u32::MAX, 1)?);
    assert_eq!(m.predict(0, 2)?, m.predict(0, u32::MAX)?);
    config.epochs = 1;
    assert_eq!(m, config.fit(shape, &train, &valid, bytes)?.model);
    Ok(())
}

#[cfg(feature = "train")]
#[test]
fn interactions_learn_opposing_preferences_and_restore_the_selected_epoch() -> Result<()> {
    let entries = [
        rating(0, 0, 5.),
        rating(0, 1, 1.),
        rating(1, 0, 1.),
        rating(1, 1, 5.),
    ];
    let train = entries.repeat(20);
    let valid = [rating(0, 0, 4.), rating(0, 1, 2.), rating(1, 1, 4.)];
    let mut config = Config::new(4, 42);
    let fit = config.fit((2, 2), &train, &valid, 4096)?;
    let model = &fit.model;
    assert!(model.predict(0, 0)? > model.predict(0, 1)?);
    assert!(model.predict(1, 0)? < model.predict(1, 1)?);
    let mse = valid
        .iter()
        .map(|r| (model.predict(r.user, r.item).unwrap() - r.value).powi(2))
        .sum::<f64>()
        / valid.len() as f64;
    assert!(fit.best_epoch > 1 && fit.best_epoch < config.epochs);
    assert_eq!(fit.validation_rmse[fit.best_epoch - 1], mse.sqrt());
    assert!(fit.validation_rmse.iter().all(|&v| v >= mse.sqrt()));
    config.epochs = fit.best_epoch;
    assert_eq!(fit.model, config.fit((2, 2), &train, &valid, 4096)?.model);
    Ok(())
}

#[cfg(feature = "train")]
#[test]
fn reject_impossible_shapes_bad_observations_and_divergence() {
    let config = Config::new(0, 42);
    let train = [rating(0, 0, -2.), rating(0, 1, 2.)];
    let valid = [rating(0, 0, 1.)];
    let run = |config: Config, fit: &[Rating], val: &[Rating]| config.fit((1, 2), fit, val, 8192);
    assert!(run(config, &train, &valid).is_ok());
    assert!(run(config, &[], &valid).is_err());
    assert!(run(config, &train, &[]).is_err());
    assert!(run(config, &[rating(1, 0, 3.)], &valid).is_err());
    assert!(run(config, &[rating(0, 2, 3.)], &valid).is_err());
    assert!(run(config, &train, &[rating(0, 0, f64::NAN)]).is_err());
    assert!(config.fit_bytes((0, 5), 1).is_err());
    assert!(config.fit_bytes((usize::MAX, 5), 1).is_err());
    for bad in [
        Config {
            epochs: 0,
            ..config
        },
        Config {
            epochs: usize::MAX,
            ..config
        },
        Config {
            learning_rate: f64::MAX,
            ..config
        },
        Config {
            learning_rate: 0.,
            ..config
        },
        Config {
            decay: 1.1,
            ..config
        },
        Config {
            regularization: -0.1,
            ..config
        },
    ] {
        assert!(run(bad, &train, &valid).is_err());
    }
}
