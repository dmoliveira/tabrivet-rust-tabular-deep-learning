#![cfg(feature = "train")]
use anyhow::Result;
use std::fs;
use tabrivet::{
    Backend, Config, Ensemble, Prediction, Predictor, Row, Schema, TargetScaling, TargetTransform,
    Task, data,
    train::{self, Options},
};

fn number(p: &Prediction) -> f64 {
    let Prediction::Regression { prediction } = p else {
        panic!()
    };
    *prediction
}

#[test]
fn log_recipe_matches_external_transform_and_serves_amounts() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let p = tmp.path();
    for (m, scale) in [TargetScaling::Standard, TargetScaling::Robust]
        .into_iter()
        .enumerate()
    {
        let config = |external: bool| -> Result<Config> {
            let mut text = String::from("x,y\n");
            for i in 0..60 {
                let y = [9_f64, 99., 999.][i % 3];
                text += &format!("{},{}\n", i % 3, if external { y.ln_1p() } else { y });
            }
            let a = p.join(format!("fit{external}.csv"));
            let b = p.join(format!("valid{external}.csv"));
            fs::write(&a, &text)?;
            fs::write(
                &b,
                text.lines().take(7).collect::<Vec<_>>().join("\n") + "\n",
            )?;
            let mut c = Config::new(Schema::new(Task::Regression, "y", vec!["x".into()]), a, b);
            c.schema.target_scaling = scale;
            if !external {
                c.schema.target_transform = TargetTransform::Log1p;
            }
            c.training.epochs = 12;
            c.training.batch_size = 12;
            c.training.seed = 12;
            c.training.checkpoint_epochs = 20;
            Ok(c)
        };
        let c = config(false)?;
        let external = config(true)?;
        let reference = train::train(
            &external,
            &p.join(format!("ref{m}")),
            None,
            Default::default(),
        )?;
        let dir = p.join(format!("log{m}"));
        train::train(
            &c,
            &dir,
            None,
            Options {
                max_steps: Some(7),
                ..Default::default()
            },
        )?;
        let r = train::resume(&dir, None, Options::default())?;
        assert_eq!(r.best, reference.best);
        let file = r.best_model.unwrap();
        let model = Predictor::load(&file, Backend::Cpu)?;
        let direct = Predictor::load(&reference.best_model.unwrap(), Backend::Cpu)?;
        assert_eq!(model.profile().target, direct.profile().target);
        let x = [[Some(0.)], [Some(1.)], [Some(2.)]];
        let rows = x.each_ref().map(|v| Row::new(v, &[]));
        let logs = model.predict_log1p_batch(&rows)?;
        let amounts = model.predict_batch(&x)?;
        assert_eq!(amounts, model.predict_mixed_batch(&rows)?);
        assert_eq!(amounts, Ensemble::load(&[&file])?.predict_batch(&x)?);
        let expected = direct.predict_batch(&x)?;
        for i in 0..3 {
            assert_eq!(number(&expected[i]), logs[i]);
            assert_eq!(number(&amounts[i]), logs[i].exp_m1());
            assert_eq!(
                number(&model.predict(&x[i])?),
                number(&direct.predict(&x[i])?).exp_m1()
            );
        }
        // Different fits give different logs. Check the independent
        // ensemble in addition to the jointly trained shared model below.
        let mut other = c.clone();
        other.training.seed += 1;
        let second = train::train(
            &other,
            &p.join(format!("second{m}")),
            None,
            Options::default(),
        )?
        .best_model
        .unwrap();
        let second_logs = Predictor::load(&second, Backend::Cpu)?.predict_log1p_batch(&rows)?;
        assert_ne!(second_logs, logs);
        let files = [&file, &second];
        for ensemble in [Ensemble::load(&files)?, Ensemble::stream(&files)?] {
            let served = ensemble.predict_mixed_batch(&rows)?;
            for i in 0..3 {
                assert_eq!(
                    number(&served[i]),
                    ((logs[i] + second_logs[i]) / 2.).exp_m1()
                );
            }
        }
        for batch in [1, 3] {
            let output = p.join(format!("out{m}-{batch}"));
            let reference = p.join(format!("external{m}-{batch}"));
            model.predict_csv(&c.data.validation, &output, batch)?;
            direct.predict_csv(&external.data.validation, &reference, batch)?;
            let csv = fs::read_to_string(output)?;
            let log_csv = fs::read_to_string(reference)?;
            for (s, log) in csv.lines().zip(log_csv.lines()).skip(1) {
                assert_eq!(s.parse::<f64>()?, log.parse::<f64>()?.exp_m1());
            }
        }
        let mse = amounts
            .iter()
            .zip([9., 99., 999.])
            .map(|(a, y)| (number(a) - y).powi(2))
            .sum::<f64>()
            / 3.;
        assert!((model.evaluate(&c.data.validation, 3)?.score() - mse.sqrt()).abs() < 1e-9);
        #[cfg(not(feature = "torch"))]
        {
            let mut shared = c.clone();
            shared.model.shared_members = 3;
            let model = tabrivet::fit(&shared, p.join(format!("shared{m}")))?;
            let served = model.predict_mixed_batch(&rows)?;
            let mut mean = [0.; 3];
            for member in 0..3 {
                for (sum, value) in mean
                    .iter_mut()
                    .zip(model.predict_member_batch(member, &rows)?)
                {
                    *sum += number(&value).ln_1p() / 3.;
                }
            }
            for (log, value) in mean.into_iter().zip(served) {
                assert!((log - number(&value).ln_1p()).abs() < 1e-12);
            }
        }
    }
    Ok(())
}

#[test]
fn nonnegative_domain_and_training_only_scale() -> Result<()> {
    let t = TargetTransform::Log1p;
    assert_eq!(t.inverse(0.)?, 0.);
    assert_eq!(t.inverse(1e-30)?, 1e-30);
    for z in [-0.1, 1000., f64::NAN] {
        assert!(t.inverse(z).is_err());
    }
    let tmp = tempfile::tempdir()?;
    let a = tmp.path().join("a.csv");
    let b = tmp.path().join("b.csv");
    let mut c = Config::new(Schema::new(Task::Regression, "y", vec!["x".into()]), &a, &b);
    assert!(
        serde_json::to_value(&c.schema)?
            .get("target_transform")
            .is_none()
    );
    c.schema.target_transform = t;
    fs::write(&a, "x,y\n0,0\n1,0\n")?;
    fs::write(&b, "x,y\n2,1e-30\n3,50000\n")?;
    let s = data::inspect(&c)?.profile.target;
    assert_eq!((s.mean, s.std), (0., 1.));
    fs::write(&b, "x,y\n0,-1\n")?;
    assert!(data::inspect(&c).is_err());
    c.training.huber_cutoff = Some(1.);
    assert!(c.validate().is_err());
    c.training.huber_cutoff = None;
    c.schema.task = Task::Quantile;
    c.schema.quantile = Some(0.5);
    assert!(c.validate().is_err());
    Ok(())
}
