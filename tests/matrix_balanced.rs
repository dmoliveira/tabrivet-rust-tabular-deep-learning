#![cfg(feature = "train")]

use anyhow::Result;
use tabrivet::matrix::{
    CsrMatrix,
    classifier::{Architecture, Classifier, Config, Epoch, Fit, Output},
};

const BUDGET: usize = 1 << 20;
type Split = (CsrMatrix, Vec<usize>);

fn rows(spec: &[(u32, usize, usize)]) -> Result<Split> {
    let mut entries = Vec::new();
    let mut labels = Vec::new();
    for &(column, label, count) in spec {
        entries.extend(std::iter::repeat_n((column, 1.), count));
        labels.extend(std::iter::repeat_n(label, count));
    }
    let offsets = (0..=labels.len()).collect();
    Ok((CsrMatrix::from_csr_parts(4, offsets, entries)?, labels))
}

fn fixture() -> Result<(Split, Split)> {
    Ok((
        rows(&[(0, 0, 50), (1, 1, 20), (2, 2, 3), (2, 1, 5), (3, 2, 100)])?,
        rows(&[(0, 0, 80), (1, 1, 12), (2, 2, 4), (2, 1, 10)])?,
    ))
}

fn mean_recall(model: &Classifier, x: &CsrMatrix, labels: &[usize]) -> Result<f64> {
    let mut hits = [0usize; 3];
    let mut support = [0usize; 3];
    model.stream(x, Output::Probabilities, BUDGET, |i, probabilities| {
        let mut best = 0;
        for class in 1..probabilities.len() {
            if probabilities[class] > probabilities[best] {
                best = class;
            }
        }
        assert_eq!(model.class(probabilities)?, best);
        support[labels[i]] += 1;
        hits[labels[i]] += usize::from(best == labels[i]);
        Ok(())
    })?;
    Ok(hits
        .iter()
        .zip(support)
        .map(|(&hit, count)| hit as f64 / count as f64)
        .sum::<f64>()
        / 3.)
}

#[test]
fn selects_the_first_epoch_instead_of_the_lowest_loss() -> Result<()> {
    let ((x, y), (valid, labels)) = fixture()?;
    let cfg = Config::new(Architecture::Logistic, 3);
    let literal = Config {
        architecture: Architecture::Logistic,
        classes: 3,
        epochs: 8,
        learning_rate: 0.10,
        seed: 42,
        active_inputs: 9,
    };
    assert_eq!(
        literal.fit_bytes(x.shape().0, x.shape().1)?,
        cfg.fit_bytes(x.shape().0, x.shape().1)?
    );
    let ordinary = cfg.fit((&x, &y), (&valid, &labels), BUDGET)?;
    let select = cfg.with_balanced_accuracy();
    let bytes = select.fit_bytes(x.shape().0, x.shape().1)?;
    assert_eq!(
        bytes,
        cfg.fit_bytes(x.shape().0, x.shape().1)?
            + 2 * 3 * size_of::<usize>()
            + cfg.epochs * size_of::<f64>()
    );
    assert!(select.fit((&x, &y), (&valid, &labels), bytes - 1).is_err());
    let selected = select.fit((&x, &y), (&valid, &labels), bytes)?;
    let Epoch {
        epoch: _,
        online_loss: _,
        validation_loss: _,
    } = selected.fit.history[0];
    let Fit {
        model: _,
        history: _,
        best_epoch: _,
    } = &selected.fit;
    assert_eq!(ordinary.best_epoch, 8);
    assert_eq!(selected.fit.best_epoch, 1);
    assert_eq!(ordinary.history, selected.fit.history);
    assert!(
        ordinary
            .history
            .windows(2)
            .all(|pair| pair[0].validation_loss > pair[1].validation_loss)
    );
    for (epoch, loss) in [(1, 0.382761), (2, 0.265483), (8, 0.139208)] {
        assert!((ordinary.history[epoch - 1].validation_loss - loss).abs() < 1e-6);
    }
    for end in 1..=cfg.epochs {
        let prefix = Config { epochs: end, ..cfg }.fit((&x, &y), (&valid, &labels), BUDGET)?;
        assert_eq!(prefix.best_epoch, end);
        assert_eq!(prefix.history, ordinary.history[..end]);
        if end == 1 {
            assert_eq!(prefix.model.parameters(), selected.fit.model.parameters());
        }
        let mut hits = [0usize; 3];
        let mut support = [0usize; 3];
        let mut loss = 0.;
        prefix
            .model
            .stream(&valid, Output::Probabilities, BUDGET, |i, p| {
                let label = labels[i];
                support[label] += 1;
                hits[label] += usize::from(prefix.model.class(p)? == label);
                loss -= f64::from(p[label]).ln();
                Ok(())
            })?;
        assert_eq!(support, [80, 22, 4]);
        assert_eq!(hits, if end == 1 { [80, 12, 4] } else { [80, 22, 0] });
        let score = hits
            .iter()
            .zip(support)
            .map(|(&hit, n)| hit as f64 / n as f64)
            .sum::<f64>()
            / 3.;
        assert_eq!(selected.validation_balanced_accuracy[end - 1], score);
        assert!(
            (loss / labels.len() as f64 - ordinary.history[end - 1].validation_loss).abs() < 1e-6
        );
    }
    Ok(())
}

#[test]
fn dense_csr_and_relu_share_training_and_selection() -> Result<()> {
    let ((x, y), (valid, labels)) = fixture()?;
    let dense = x.to_dense(BUDGET)?;
    let held = valid.to_dense(BUDGET)?;
    for architecture in [Architecture::Logistic, Architecture::Relu { hidden: 5 }] {
        let cfg = Config::new(architecture, 3);
        let reference = cfg.fit((&x, &y), (&valid, &labels), BUDGET)?;
        let select = cfg.with_balanced_accuracy();
        let bytes = select.fit_bytes(x.shape().0, x.shape().1)?;
        let sparse = select.fit((&x, &y), (&valid, &labels), bytes)?;
        let dense_fit = select.fit_dense((&dense, &y), (&held, &labels), bytes)?;
        assert!(
            select
                .fit_dense((&dense, &y), (&held, &labels), bytes - 1)
                .is_err()
        );
        assert_eq!(reference.history, sparse.fit.history);
        assert_eq!(sparse.fit.history, dense_fit.fit.history);
        assert_eq!(
            sparse.validation_balanced_accuracy,
            dense_fit.validation_balanced_accuracy
        );
        assert_eq!(sparse.fit.best_epoch, dense_fit.fit.best_epoch);
        assert_eq!(
            sparse.fit.model.parameters(),
            dense_fit.fit.model.parameters()
        );
        assert_eq!(
            sparse.fit.model.predict_proba(&valid, BUDGET)?,
            dense_fit.fit.model.predict_proba_dense(&held, BUDGET)?
        );
        let scores = &sparse.validation_balanced_accuracy;
        let mut best = 0;
        for (i, &score) in scores.iter().enumerate().skip(1) {
            if score > scores[best] {
                best = i;
            }
        }
        assert_eq!(sparse.fit.best_epoch, best + 1);
        assert_eq!(
            mean_recall(&sparse.fit.model, &valid, &labels)?,
            scores[best]
        );
        for end in 1..=cfg.epochs {
            let prefix = Config { epochs: end, ..cfg }.fit((&x, &y), (&valid, &labels), BUDGET)?;
            assert_eq!(prefix.history, reference.history[..end]);
            assert_eq!(
                mean_recall(&prefix.model, &valid, &labels)?,
                sparse.validation_balanced_accuracy[prefix.best_epoch - 1]
            );
        }
    }
    Ok(())
}

#[test]
fn selector_agrees_with_independent_recalls_on_grouped_draws() -> Result<()> {
    let ((x, y), (base, base_labels)) = fixture()?;
    let cfg = Config::new(Architecture::Logistic, 3);
    let mut checkpoints = Vec::new();
    for end in 1..=cfg.epochs {
        let fit = Config { epochs: end, ..cfg }.fit((&x, &y), (&base, &base_labels), BUDGET)?;
        assert_eq!(fit.best_epoch, end);
        checkpoints.push(fit.model);
    }
    let groups: [&[(u32, usize, usize)]; 4] = [
        &[(0, 0, 40), (1, 1, 6), (2, 1, 5)],
        &[(0, 0, 20), (1, 1, 3), (2, 1, 3)],
        &[(0, 0, 20), (1, 1, 3), (2, 1, 2), (2, 2, 2)],
        &[(2, 2, 2)],
    ];
    let mut missing = 0;
    for mut draw in 0..256 {
        let mut specification = Vec::new();
        for _ in 0..4 {
            specification.extend_from_slice(groups[draw % 4]);
            draw /= 4;
        }
        let (validation, labels) = rows(&specification)?;
        let selected = cfg
            .with_balanced_accuracy()
            .fit((&x, &y), (&validation, &labels), BUDGET);
        if (0..3).any(|class| !labels.contains(&class)) {
            assert!(selected.is_err());
            missing += 1;
            continue;
        }
        let selected = selected?;
        let expected = checkpoints
            .iter()
            .map(|model| mean_recall(model, &validation, &labels))
            .collect::<Result<Vec<_>>>()?;
        assert_eq!(selected.validation_balanced_accuracy, expected);
        let mut best = 0;
        for (i, &score) in expected.iter().enumerate().skip(1) {
            if score > expected[best] {
                best = i;
            }
        }
        assert_eq!(selected.fit.best_epoch, best + 1);
        assert_eq!(
            selected.fit.model.parameters(),
            checkpoints[best].parameters()
        );
    }
    assert_eq!(missing, 17);
    Ok(())
}

#[test]
fn missing_classes_invalid_labels_and_constant_scores() -> Result<()> {
    let ((x, y), _) = fixture()?;
    let (missing, labels) = rows(&[(0, 0, 2), (1, 1, 1)])?;
    let cfg = Config::new(Architecture::Logistic, 3);
    assert!(cfg.fit((&x, &y), (&missing, &labels), BUDGET).is_ok());
    let error = cfg
        .with_balanced_accuracy()
        .fit((&x, &y), (&missing, &labels), BUDGET)
        .unwrap_err();
    assert!(format!("{error:#}").contains("validation class 2 has no rows"));
    let mut invalid = y.clone();
    invalid[0] = 3;
    assert!(
        cfg.with_balanced_accuracy()
            .fit((&x, &invalid), (&missing, &labels), BUDGET)
            .is_err()
    );
    assert!(
        cfg.with_balanced_accuracy()
            .fit_bytes(usize::MAX, 4)
            .is_err()
    );
    assert!(
        cfg.with_balanced_accuracy()
            .fit_bytes(1, usize::MAX)
            .is_err()
    );

    let zero = CsrMatrix::from_sorted_rows(1, [vec![], vec![], vec![]])?;
    let labels = [0, 1, 2];
    let selected = cfg
        .with_balanced_accuracy()
        .fit((&zero, &labels), (&zero, &labels), BUDGET)?;
    assert_eq!(
        selected.validation_balanced_accuracy,
        vec![1. / 3.; cfg.epochs]
    );
    assert_eq!(selected.fit.best_epoch, 1);
    let first = Config { epochs: 1, ..cfg }.fit((&zero, &labels), (&zero, &labels), BUDGET)?;
    assert_eq!(selected.fit.model.parameters(), first.model.parameters());
    Ok(())
}

#[test]
fn selection_uses_the_same_rounded_tie_rule_as_prediction() -> Result<()> {
    let train = CsrMatrix::from_sorted_rows(1, [[(0, 1.)], [(0, -1.)]])?;
    let valid = CsrMatrix::from_sorted_rows(1, [vec![], vec![(0, 1.)], vec![(0, -1.)]])?;
    let mut cfg = Config::new(Architecture::Logistic, 3);
    cfg.epochs = 1;
    cfg.learning_rate = 1e-8;
    let labels = [0, 1, 2];
    let fit = cfg
        .with_balanced_accuracy()
        .fit((&train, &[1, 2]), (&valid, &labels), BUDGET)?;
    let p = fit.fit.model.predict_proba(&valid, BUDGET)?;
    let logits = fit.fit.model.embed(&valid, BUDGET)?;
    assert!(logits.row(1)?[1] > logits.row(1)?[2]);
    assert!(logits.row(2)?[2] > logits.row(2)?[1]);
    for i in 0..3 {
        assert_eq!(p.row(i)?[0], p.row(i)?[1]);
        assert_eq!(p.row(i)?[1], p.row(i)?[2]);
        assert_eq!(fit.fit.model.class(p.row(i)?)?, 0);
    }
    assert_eq!(fit.validation_balanced_accuracy, [1. / 3.]);
    Ok(())
}

#[test]
fn selected_weights_keep_the_same_inference_file_format() -> Result<()> {
    let ((x, y), (valid, labels)) = fixture()?;
    let mut cfg = Config::new(Architecture::Logistic, 3);
    cfg.epochs = 1;
    let ordinary = cfg.fit((&x, &y), (&valid, &labels), BUDGET)?;
    let balanced = cfg
        .with_balanced_accuracy()
        .fit((&x, &y), (&valid, &labels), BUDGET)?;
    assert_eq!(ordinary.model.parameters(), balanced.fit.model.parameters());
    let temp = tempfile::tempdir()?;
    let a = temp.path().join("ordinary.safetensors");
    let b = temp.path().join("balanced.safetensors");
    let features = ["a", "b", "c", "d"].map(String::from);
    let classes = ["zero", "one", "two"].map(String::from);
    let a_sha = ordinary.model.save(&a, &features, &classes)?;
    let b_sha = balanced.fit.model.save(&b, &features, &classes)?;
    assert_eq!(a_sha, b_sha);
    // SafeTensors metadata key order may differ; compare verified contents.
    let original = Classifier::load(&a, BUDGET)?;
    let restored = Classifier::load(&b, BUDGET)?;
    let original_info = Classifier::inspect(&a, BUDGET)?;
    let restored_info = Classifier::inspect(&b, BUDGET)?;
    assert_eq!(original_info.version, restored_info.version);
    assert_eq!(original_info.shape, restored_info.shape);
    assert_eq!(original_info.artifact_bytes, restored_info.artifact_bytes);
    assert_eq!(original.content_sha256, restored.content_sha256);
    assert_eq!(original.features, restored.features);
    assert_eq!(original.labels, restored.labels);
    assert_eq!(restored.model.parameters(), ordinary.model.parameters());
    assert_eq!(
        restored.model.predict_proba(&valid, BUDGET)?,
        balanced.fit.model.predict_proba(&valid, BUDGET)?
    );
    Ok(())
}
