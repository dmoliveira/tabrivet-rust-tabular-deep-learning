use super::*;
use Architecture::{Logistic, Relu};

fn config(architecture: Architecture, classes: usize) -> Config {
    Config::new(architecture, classes)
}

fn known(architecture: Architecture) -> Result<Classifier> {
    // Two active features, one absent. Hidden preactivations are far from zero.
    let shape = config(architecture, 3).shape(3);
    let mut w = vec![
        0.3, -0.2, 0.5, 0.2, 0.9, -0.3, -0.2, 0.4, 0.1, 0.1, -0.3, 0.5,
    ];
    if architecture != Logistic {
        w.extend([
            0.4, 0.1, -0.3, -0.2, 0.1, 0.2, -0.1, 0.5, 0.2, 0.1, -0.1, 0.2,
        ]);
    }
    Classifier::from_parameters(shape, w)
}

#[test]
fn finite_differences_include_biases_absent_features_and_inactive_relu() -> Result<()> {
    let row = [(0, 1.5), (2, -0.5)];
    for architecture in [Logistic, Relu { hidden: 3 }] {
        let mut m = known(architecture)?;
        let mut work = Scratch::new(m.shape())?;
        m.forward(row.into_iter(), &mut work)?;
        loss_gradient(&mut work.output, 1);
        let original = m.weights.clone();
        let mut gradient = vec![0.; original.len()];
        m.backward(row.into_iter(), &mut work, |i, w, g| {
            gradient[i] += g;
            *w = 99.; // detect accidental use of already-updated head weights
            Ok(())
        })?;
        m.weights.copy_from_slice(&original);
        for (i, &w) in original.iter().enumerate() {
            let mut loss = |v| -> Result<f64> {
                m.weights[i] = v;
                m.forward(row.into_iter(), &mut work)?;
                Ok(softmax(&mut work.output, 1))
            };
            let (a, b) = (w - 0.001, w + 0.001);
            let numeric = (loss(b)? - loss(a)?) / (f64::from(b) - f64::from(a));
            m.weights[i] = w;
            assert!(
                (gradient[i] - numeric).abs() < 1e-6,
                "{architecture:?} {i}: {} vs {numeric}",
                gradient[i]
            );
        }
    }
    Ok(())
}

#[test]
fn dense_and_sparse_shuffles_have_the_same_updates_and_checkpoint() -> Result<()> {
    let x = CsrMatrix::from_sorted_rows(
        3,
        [
            vec![(0, -1.), (2, 2.)],
            vec![],
            vec![(0, 3.)],
            vec![(0, 1.), (1, -0.5), (2, -1.)],
        ],
    )?;
    let valid = CsrMatrix::from_sorted_rows(3, [vec![(1, -1.)], vec![(0, 2.), (1, 1.)]])?;
    let dense = x.to_dense(48)?;
    let held = valid.to_dense(24)?;
    let y = &[2, 0, 1, 2][..];
    let labels = &[1, 0][..];
    for architecture in [Logistic, Relu { hidden: 5 }] {
        let config = config(architecture, 3);
        let bytes = config.fit_bytes(4, 3)?;
        let sparse = config.fit((&x, y), (&valid, labels), bytes)?;
        let fit = config.fit_dense((&dense, y), (&held, labels), bytes)?;
        assert_eq!(fit.history, sparse.history);
        assert_eq!(fit.best_epoch, sparse.best_epoch);
        assert_eq!(fit.model.parameters(), sparse.model.parameters());
        assert_eq!(
            sparse.model.predict_proba_dense(&held, 256)?,
            fit.model.predict_proba(&valid, 256)?
        );
        assert_eq!(
            fit.model.embed_dense(&dense, 256)?,
            sparse.model.embed(&x, 256)?
        );
        assert!(
            config
                .fit_dense((&dense, y), (&held, labels), bytes - 1)
                .is_err()
        );
        let wrong = DenseMatrix::from_flat(1, vec![0., 1.])?;
        assert!(
            config
                .fit_dense((&dense, y), (&wrong, labels), bytes)
                .is_err()
        );
    }
    Ok(())
}

#[test]
fn stable_extremes_and_bias_only_rows() -> Result<()> {
    let mut scores = [1e100, 1e100, -1e100];
    assert_eq!(softmax(&mut scores, 0), 2f64.ln());
    assert_eq!(scores, [0.5, 0.5, 0.]);
    assert_eq!(softmax(&mut [1000., -1000.], 1), 2000.);
    let mut confident = [40., 0.];
    assert!(loss_gradient(&mut confident, 0) > 0.);
    assert!(confident[0] < 0.);
    assert_eq!(confident[0], -confident[1]);
    let x = CsrMatrix::from_sorted_rows(1, [vec![], vec![(0, 1.)]])?;
    let m = Classifier::from_parameters(config(Logistic, 2).shape(1), vec![0., 3f32.ln(), 0., 0.])?;
    let p = m.predict_proba(&x, 40)?;
    assert_eq!(p.row(0)?, &[0.5, 0.5]);
    assert!((p.row(1)?[1] - 0.75).abs() < 1e-6);
    assert_eq!(m.embed(&x, 40)?.row(1)?, &[0., 3f32.ln()]);
    Ok(())
}

#[test]
fn stream_and_checkpoint_round_trip() -> Result<()> {
    let x = CsrMatrix::from_sorted_rows(3, [vec![], vec![(0, 1.5), (2, -0.5)]])?;
    let m = known(Relu { hidden: 3 })?;
    let restored = Classifier::from_parameters(m.shape(), m.parameters().to_vec())?;
    let embedding = m.embed(&x, 60)?;
    assert_eq!(embedding.row(0)?, &[0.1, 0., 0.5]);
    let p = m.predict_proba(&x, 84)?;
    for (mode, expected) in [(Output::Probabilities, p), (Output::Embedding, embedding)] {
        let mut seen = 0;
        restored.stream(&x, mode, 60, |i, row| {
            assert_eq!(i, seen);
            assert_eq!(row, expected.row(i)?);
            seen += 1;
            Ok(())
        })?;
        assert_eq!(seen, 2);
    }
    assert!(m.stream(&x, Output::Embedding, 35, |_, _| Ok(())).is_err());
    assert!(m.embed(&x, 59).is_err());
    assert!(m.predict_proba(&x, 83).is_err());
    Ok(())
}

#[test]
fn paired_stream_bounds_memory_and_stops_on_the_first_callback_error() -> Result<()> {
    let x = CsrMatrix::from_sorted_rows(3, [vec![(0, -0.75), (2, 2.5)], vec![], vec![(1, 1.)]])?;
    for (architecture, limit) in [(Logistic, 48), (Relu { hidden: 3 }, 72)] {
        let model = known(architecture)?;
        let probabilities = model.predict_proba(&x, 128)?;
        let vectors = model.embed(&x, 128)?;
        let mut visited = Vec::new();
        let too_small = model.stream_with_embeddings(&x, limit - 1, |i, _| {
            visited.push(i);
            Ok(())
        });
        assert!(too_small.is_err());
        assert!(visited.is_empty());
        let result = model.stream_with_embeddings(&x, limit, |i, pair| {
            visited.push(i);
            assert_eq!(pair.probabilities, probabilities.row(i)?);
            assert_eq!(pair.embedding, vectors.row(i)?);
            anyhow::ensure!(i != 1, "stop on the bias-only row");
            Ok(())
        });
        assert_eq!(result.unwrap_err().to_string(), "stop on the bias-only row");
        assert_eq!(visited, [0, 1]);
    }
    Ok(())
}

#[test]
fn best_validation_checkpoint_is_not_last_and_matches_first_adagrad_step() -> Result<()> {
    let train = CsrMatrix::from_sorted_rows(2, [[(0, 2.)]])?;
    let valid = CsrMatrix::from_sorted_rows(2, [[(0, 1.)]])?;
    let cfg = config(Logistic, 2);
    let fit = cfg.fit((&train, &[0]), (&valid, &[1]), 4096)?;
    assert_eq!(fit.best_epoch, 1);
    assert!(
        fit.history
            .windows(2)
            .all(|w| w[0].validation_loss < w[1].validation_loss)
    );
    let weights = fit.model.parameters();
    assert!((weights[0] - 0.1 / 1.01f32.sqrt()).abs() < 1e-6);
    assert_eq!(weights[0], -weights[1]);
    assert_eq!(&weights[2..4], &[0., 0.]);
    assert!((weights[4] - 0.05 / 0.26f32.sqrt()).abs() < 1e-6);
    let p = fit.model.predict_proba(&valid, 128)?;
    assert!((fit.history[0].validation_loss + f64::from(p.row(0)?[1]).ln()).abs() < 1e-6);
    Ok(())
}

#[test]
fn invalid_inputs_and_exact_fit_budget() -> Result<()> {
    let x = CsrMatrix::from_sorted_rows(2, [[(1, 1.)]])?;
    let other = CsrMatrix::from_sorted_rows(3, [[(0, 1.)]])?;
    let cfg = config(Relu { hidden: 4 }, 3);
    let data = (&x, &[0usize][..]);
    let bytes = cfg.fit_bytes(1, 2)?;
    assert_eq!(
        bytes,
        12 * (3 * 4 + 5 * 3) + size_of::<usize>() + 8 * size_of::<Epoch>() + 7 * 8
    );
    let m = cfg.fit(data, data, bytes)?.model;
    assert!(cfg.fit(data, data, bytes - 1).is_err());
    assert!(cfg.fit(data, (&other, &[0]), bytes).is_err());
    assert!(cfg.fit(data, (&x, &[3]), bytes).is_err());
    assert!(cfg.fit((&x, &[]), data, bytes).is_err());
    assert!(m.embed(&other, 1000).is_err());
    assert!(cfg.fit_bytes(1, usize::MAX).is_err());
    assert!(cfg.fit_bytes(usize::MAX, 1).is_err());
    assert!(cfg.fit_bytes(0, 1).is_err());
    assert!(config(Relu { hidden: 0 }, 2).fit_bytes(1, 1).is_err());
    assert!(config(Logistic, 1).fit_bytes(1, 1).is_err());
    assert!(
        Config {
            learning_rate: f32::NAN,
            ..cfg
        }
        .fit_bytes(1, 2)
        .is_err()
    );
    assert!(Classifier::from_parameters(m.shape(), vec![]).is_err());
    assert!(Classifier::from_parameters(m.shape(), vec![f32::INFINITY; 27]).is_err());
    let huge = CsrMatrix::from_sorted_rows(2, [[(0, f32::MAX)]])?;
    assert!(config(Logistic, 2).fit((&huge, &[0]), data, 4096).is_err());
    let large = Classifier::from_parameters(config(Logistic, 2).shape(2), vec![2.; 6])?;
    assert!(large.embed(&huge, 4096).is_err());
    assert_eq!(large.predict_proba(&huge, 4096)?.row(0)?, &[0.5, 0.5]);
    Ok(())
}

fn report(name: &str, fit: &Fit) {
    let losses: Vec<_> = fit
        .history
        .iter()
        .map(|e| format!("{:.6}", e.validation_loss))
        .collect();
    println!(
        "{name} {:?} best={} validation={}",
        fit.model.shape().architecture,
        fit.best_epoch,
        losses.join(", ")
    );
}

#[test]
fn sparse_xor_is_nonlinear_and_reproducible() -> Result<()> {
    let make =
        |n| CsrMatrix::from_sorted_rows(4, (0..n).map(|i| [(i % 2, 1.), (2 + i / 2 % 2, 1.)]));
    let x = make(256)?;
    let v = make(4)?;
    let y = [0, 1, 1, 0].repeat(64);
    for arch in [Logistic, Relu { hidden: 32 }] {
        let run = || config(arch, 2).fit((&x, &y), (&v, &y[..4]), 100_000);
        let a = run()?;
        let b = run()?;
        report("xor", &a);
        assert_eq!(a.history, b.history);
        assert_eq!(a.model.parameters(), b.model.parameters());
        let loss = a.history[a.best_epoch - 1].validation_loss;
        if arch == Logistic {
            assert!(loss >= 2f64.ln() - 1e-12);
        } else {
            assert!(loss < 0.1);
        }
    }
    Ok(())
}

#[test]
#[ignore = "full target-shape synthetic run"]
fn thin_bags() -> Result<()> {
    const V: usize = 23_104;
    const N: usize = 253_441;
    const C: usize = 4;
    // One class cue plus eight independent nuisance words in disjoint bands.
    // Replace 10% of labels with a random other class.
    let mut rng = ChaCha8Rng::seed_from_u64(7331);
    let mut generate = |n| -> Result<_> {
        let mut labels = Vec::with_capacity(n);
        let x = CsrMatrix::from_sorted_rows(
            V,
            (0..n).map(|_| {
                let cue = rng.random_range(0..C);
                let flip = if rng.random_range(0..10) == 0 {
                    rng.random_range(1..C)
                } else {
                    0
                };
                labels.push((cue + flip) % C);
                std::array::from_fn::<_, 9, _>(|j| {
                    let index = if j == 0 {
                        cue
                    } else {
                        let lo = C + (j - 1) * (V - C) / 8;
                        let hi = C + j * (V - C) / 8;
                        rng.random_range(lo..hi)
                    };
                    (index, 1.)
                })
            }),
        )?;
        Ok((x, labels))
    };
    let (x, y) = generate(N)?;
    let (v, t) = generate(8192)?;
    for arch in [Logistic, Relu { hidden: 32 }] {
        let cfg = config(arch, C);
        let bytes = cfg.fit_bytes(N, V)?;
        let start = std::time::Instant::now();
        let fit = cfg.fit((&x, &y), (&v, &t), bytes)?;
        println!("fit bytes={bytes} elapsed={:?}", start.elapsed());
        report("thin", &fit);
        let mut loss = 0.;
        fit.model.stream(&v, Output::Probabilities, 1024, |i, p| {
            assert!((p.iter().sum::<f32>() - 1.).abs() < 1e-6);
            loss -= f64::from(p[t[i]]).ln();
            Ok(())
        })?;
        loss /= t.len() as f64;
        assert!(loss < (C as f64).ln());
        assert!((loss - fit.history[fit.best_epoch - 1].validation_loss).abs() < 1e-6);
    }
    Ok(())
}
