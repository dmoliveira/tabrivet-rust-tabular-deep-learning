use super::*;
use crate::ordinal::{Scale, Weighting};

fn gauge(weighting: Weighting) -> (DecodedRmse, [Target; 3]) {
    let targets = ["gt0", "gt1", "gt3"].map(|s| Target {
        name: s.to_owned(),
        mask: None,
        weight: 1.,
    });
    let scale = Scale {
        levels: vec![0., 1., 3., 7.],
        exceedance_columns: score_names(&targets).collect(),
        weighting,
    };
    (
        DecodedRmse {
            reference: "gauge".into(),
            scale,
        },
        targets,
    )
}

fn epoch(rows: [[f64; 3]; 4], decoded: bool) -> Result<Validation> {
    let (spec, targets) = gauge(Weighting::Gaps);
    let mut means = decoded::Accumulator::new(&spec, &targets)?;
    let mut first = ClassificationScores::new(2)?;
    for (&y, row) in spec.scale.levels.iter().zip(rows) {
        first.push_probabilities_f64(usize::from(y > 0.), &[1. - row[0], row[0]])?;
        means.push(Some(y), &row)?;
    }
    let result = first.finish()?;
    Ok(Validation {
        heads: vec![Scores {
            name: "gt0".into(),
            observed: 4,
            positive: 3,
            metrics: Some(result.metrics),
            roc_auc: result.roc_auc,
        }],
        decoded: decoded.then(|| means.finish()).transpose()?,
    })
}

#[test]
fn opposite_winners_in_both_orders_and_strict_margin_in_original_units() -> Result<()> {
    let a = [
        [0.01, 0., 0.],
        [0.99, 0.95, 0.90],
        [0.99, 0.05, 0.02],
        [0.99, 0.05, 0.02],
    ];
    let b = [
        [0.10, 0., 0.],
        [0.90, 0.05, 0.],
        [0.90, 0.90, 0.075],
        [0.90, 0.90, 0.90],
    ];
    for decoded in [false, true] {
        let (a, b) = (epoch(a, decoded)?, epoch(b, decoded)?);
        let expected = if decoded {
            [4.10724969, 0.35355339]
        } else {
            [0.01005034, 0.10536052]
        };
        for (scores, want) in [(&a, expected[0]), (&b, expected[1])] {
            assert_eq!(scores.heads[0].roc_auc, Some(1.));
            assert!((scores.loss(0, SelectionMetric::TaskDefault)? - want).abs() < 5e-9);
        }
        let (winner, other) = if decoded { (&b, &a) } else { (&a, &b) };
        let settings = config::Training {
            patience: 1,
            min_delta: 0.,
            ..Default::default()
        };
        for (curve, epoch) in [
            ([winner, other], 1),
            ([other, winner], 2),
            ([winner, winner], 1),
        ] {
            let mut state = StoppingPreview::EMPTY;
            for scores in curve {
                scores.observe(&mut state, &settings, 0)?;
            }
            assert_eq!((state.best_epoch, state.early_stopped), (epoch, epoch == 1));
        }
        if decoded {
            let (spec, _) = gauge(Weighting::Gaps);
            for (second, delta, reason) in [
                (&b, 3.75, None),
                (&b, 3.76, Some(Rejection::InsufficientDecrease)),
                (&a, 0., Some(Rejection::Tie)),
            ] {
                let mut state = StoppingPreview::EMPTY;
                let settings = config::Training {
                    min_delta: delta,
                    ..settings.clone()
                };
                assert!(a.observe(&mut state, &settings, 0)?);
                assert_eq!(second.observe(&mut state, &settings, 0)?, reason.is_none());
                assert_eq!(spec.summary(second.decoded, state).rejection, reason);
            }
        }
    }
    Ok(())
}

#[test]
fn crossing_tails_use_the_exported_decoder_and_pool_individual_observations() -> Result<()> {
    for (weighting, expected) in [(Weighting::Equal, 3.9), (Weighting::Gaps, 4.5)] {
        let (spec, targets) = gauge(weighting);
        let mut scores = decoded::Accumulator::new(&spec, &targets)?;
        let decoder = spec.scale.bind(&["p_gt0", "p_gt1", "p_gt3"])?;
        let row = [0.9, 0.2, 0.8];
        assert!((decoder.decode(&row)?.mean - expected).abs() < 1e-12);
        scores.push(Some(2.25), &row)?;
        scores.push(None, &row)?;
        scores.push(Some(7.), &[1.; 3])?;
        let result = scores.finish()?;
        assert_eq!((result.observed, result.missing), (2, 1));
        assert!((result.rmse - (expected - 2.25) / 2f64.sqrt()).abs() < 1e-12);
    }
    Ok(())
}

#[test]
fn shifting_reference_coverage_between_epochs_cannot_advance_selection() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path();
    std::fs::write(root.join("train.csv"), "x,y\n0,0\n1,1\n")?;
    let valid = root.join("valid.csv");
    std::fs::write(&valid, "x,y,reading\n2,0,0\n3,1,\n")?;
    let path = root.join("recipe.yaml");
    std::fs::write(
        &path,
        "version: 1
data: {train: train.csv, validation: valid.csv}
schema: {task: binary, target: y, features: [x]}
targets: [{name: y}]
model: {width: 4, blocks: 1}
training: {epochs: 2, batch_size: 2, patience: 0}
",
    )?;
    let recipe = Recipe::load(&path)?;
    let monitor = DecodedRmse {
        reference: "reading".into(),
        scale: Scale {
            levels: vec![0., 1.],
            exceedance_columns: vec!["p_y".into()],
            weighting: Weighting::Equal,
        },
    };
    let (profile, inputs) = inspect(&recipe, 0, Some(&monitor))?;
    let mut run = Run::new(&recipe, &profile, Some(&monitor))?;
    let error = run
        .drive(&inputs, 0, |state, _| {
            assert_eq!(state.stopping.completed_epochs, 1);
            std::fs::write(&valid, "x,y,reading\n2,0,\n3,1,1\n")?;
            Ok(false)
        })
        .unwrap_err();
    assert!(error.to_string().contains("validation CSV changed"));
    assert_eq!(run.stopping.completed_epochs, 1);
    Ok(())
}
