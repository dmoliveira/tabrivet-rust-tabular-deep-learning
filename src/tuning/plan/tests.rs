use super::*;
use proptest::prelude::*;

proptest! {
    #[test]
    fn sample_is_a_prefix_of_an_explicit_shuffle(seed in any::<u64>(), total in 2u32..4096, budget in 1usize..256) {
        let trials = budget.min(total as usize);
        let mut all = (0..total as usize).collect::<Vec<_>>();
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        for i in 0..trials {
            let j = Uniform::new(i as u32, total).unwrap().sample(&mut rng);
            all.swap(i, j as usize);
        }
        all.truncate(trials);
        all.sort_unstable();
        prop_assert_eq!(TrialSample { trials, seed }.positions(total), all);
    }
}

fn base() -> Config {
    Config::new(
        Schema::new(Task::Regression, "y", vec!["x".into(), "z".into()]),
        "absent-training.csv",
        "absent-validation.csv",
    )
}

#[test]
fn encoding_maps_replace_the_base_and_survive_feature_projection() -> Result<()> {
    let mut base = base();
    base.schema.piecewise_bins.insert("z".into(), 3);
    let grid: Grid = toml::from_str("drop_features = [[], ['z']]\nseeds = [7, 42]")?;
    let inherited = grid.plan(&base)?;
    for item in [
        serde_json::to_value(&grid)?,
        serde_json::to_value(&inherited.trials[0])?,
    ] {
        assert!(item.get("piecewise_bins").is_none());
    }
    let encodings: Grid = toml::from_str("piecewise_bins = [{}, {x = 4}]")?;
    let plan = Grid {
        piecewise_bins: encodings.piecewise_bins,
        ..grid
    }
    .plan(&base)?;
    assert_eq!((plan.total_trials, plan.fits), (4, 8));
    for (i, t) in plan.trials.iter().enumerate() {
        let schema = trial_schema(
            &base.schema,
            &t.drop_features,
            t.piecewise_bins.as_ref(),
            None,
        )?;
        assert_eq!(schema.features.len(), 2 - i % 2);
        assert!(!schema.piecewise_bins.contains_key("z"));
        assert_eq!(
            schema.piecewise_bins.get("x").copied(),
            (i >= 2).then_some(4)
        );
    }
    assert_eq!(base.schema.piecewise_bins["z"], 3);
    Ok(())
}

#[test]
fn sampled_search_rejects_invalid_or_ambiguous_encodings_before_fitting() -> Result<()> {
    assert!(serde_json::from_str::<Grid>(r#"{"piecewise_bins":[{"x":2,"x":3}]}"#).is_err());
    for axis in [
        "[]",
        "[{x: 3, z: 2}, {z: 2, x: 3}]",
        "[{}, {x: 1}]",
        "[{}, {y: 8}]",
        "[{}, {x: 4}]\ndrop_features: [[], [x]]",
    ] {
        let grid: Grid = serde_saphyr::from_str(&format!(
            "sample: {{trials: 1, seed: 13}}\nseeds: [7, 42]\npiecewise_bins: {axis}"
        ))?;
        let error = grid.plan(&base()).unwrap_err();
        assert!(
            error.to_string().contains("piecewise_bins"),
            "{axis}: {error}"
        );
    }
    Ok(())
}

#[cfg(not(feature = "torch"))]
#[test]
fn sampling_checks_the_largest_shared_head_even_when_it_is_not_drawn() -> Result<()> {
    let mut base = base();
    base.schema.task = Task::Multiclass;
    base.schema.classes = Some(32);
    base.model.blocks = 4;
    let grid = Grid {
        width: Some(vec![8, 512]),
        shared_members: Some(vec![1, 32]),
        seeds: Some(vec![42, 7]),
        sample: Some(TrialSample {
            seed: 2026,
            trials: 1,
        }),
        ..Default::default()
    };
    let plan = grid.plan(&base)?;
    assert_eq!((plan.total_trials, plan.fits), (4, 2));
    assert_ne!(plan.trials[0].number, 4);
    // With 64 outputs only the undrawn (width 512, 32 members) exceeds 2M.
    base.schema.classes = Some(64);
    let error = grid.plan(&base).unwrap_err();
    assert!(error.to_string().contains("parameter limit"), "{error}");
    Ok(())
}

#[test]
fn member_grid_respects_objective_and_backend_limits() {
    let grid = Grid {
        shared_members: Some(vec![1, 3]),
        ..Default::default()
    };
    let mut base = base();
    if cfg!(feature = "torch") {
        let err = grid.plan(&base).unwrap_err();
        assert!(err.to_string().contains("native CPU"), "{err}");
    }
    base.schema.task = Task::Poisson;
    let err = grid.plan(&base).unwrap_err();
    assert!(err.to_string().contains("point regression"), "{err}");
}

#[test]
fn sampled_positions_preserve_nested_order_and_pair_all_model_seeds() -> Result<()> {
    let mut grid = Grid {
        seeds: Some(vec![71, 42]),
        width: Some(vec![8, 16]),
        min_delta: Some(vec![0., 0.1]),
        patience: Some(vec![0, 3, 5]),
        drop_features: Some(vec![vec![], vec!["x".into()]]),
        ..Grid::default()
    };
    let full = grid.plan(&base())?;
    let mut expected = vec![];
    for w in [8, 16] {
        for d in [0., 0.1] {
            for p in [0, 3, 5] {
                for dropped in [0, 1] {
                    expected.push((w, d, p, dropped));
                }
            }
        }
    }
    let mut previous = vec![];
    for count in [1, 5, 12, 24] {
        grid.sample = Some(TrialSample {
            trials: count,
            seed: 13,
        });
        let plan = grid.plan(&base())?;
        assert_eq!(plan.total_trials, expected.len());
        assert_eq!(plan.seeds, [71, 42]);
        assert_eq!(plan.fits, 2 * count);
        assert!(previous.iter().all(|t| plan.trials.contains(t)));
        assert!(plan.trials.windows(2).all(|w| w[0].number < w[1].number));
        for t in &plan.trials {
            assert_eq!(t, &full.trials[t.number - 1]);
            assert_eq!(t.training.seed, 71);
            assert_eq!(
                (
                    t.model.width,
                    t.training.min_delta,
                    t.training.patience,
                    t.drop_features.len()
                ),
                expected[t.number - 1]
            );
        }
        previous = plan.trials;
    }
    assert_eq!(previous, full.trials);
    Ok(())
}

#[test]
fn budget_bounds_fit_count_not_the_product_and_checks_undrawn_settings() -> Result<()> {
    let mut grid = Grid {
        sample: Some(TrialSample {
            trials: 2,
            seed: 42,
        }),
        width: Some((1..=256).collect()),
        batch_size: Some((1..=256).collect()),
        shuffle_batches: Some((1..=256).collect()),
        patience: Some((0..255).collect()),
        ..Grid::default()
    };
    let plan = grid.plan(&base())?;
    assert_eq!(plan.total_trials, 4_278_190_080);
    assert_eq!(plan.trials.len(), 2);
    let mut larger = grid.clone().with_trials(256)?.plan(&base())?;
    larger.imports_first(2)?;
    assert_eq!(larger.trials[..2], plan.trials);
    assert!(
        larger.trials[2..]
            .windows(2)
            .all(|w| w[0].number < w[1].number)
    );
    grid.patience.as_mut().unwrap().push(255);
    assert!(
        grid.plan(&base())
            .unwrap_err()
            .to_string()
            .contains("4294967295")
    );
    grid.patience = None;
    // Poison a width which was *not* sampled. A budget must never mask it.
    let plan = grid.plan(&base())?;
    let omitted = (1..=256)
        .find(|&i| plan.trials.iter().all(|t| t.model.width != i))
        .unwrap();
    grid.width.as_mut().unwrap()[omitted - 1] = 0;
    assert!(
        grid.plan(&base())
            .unwrap_err()
            .to_string()
            .contains("model width")
    );
    grid.width = Some(vec![8, 16]);
    grid.batch_size = Some(vec![1, 65_536]);
    grid.shuffle_batches = Some(vec![1, 64]);
    // At 16 bytes per row the largest combination is exactly 64 MiB.
    // Neither sampled setting uses that batch size.
    let plan = grid.plan(&base())?;
    assert!(plan.trials.iter().all(|t| t.training.batch_size == 1));
    grid.shuffle_batches = Some(vec![1, 65]);
    assert!(
        grid.plan(&base())
            .unwrap_err()
            .to_string()
            .contains("shuffle buffer")
    );
    Ok(())
}
