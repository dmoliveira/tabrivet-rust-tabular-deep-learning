use anyhow::Result;
use tabrivet::ClassificationScores;

#[test]
fn multiclass_matches_independent_binary_columns() -> Result<()> {
    let labels = [0, 0, 1, 2, 2, 2];
    let p = [
        [0.70, 0.10, 0.15, 0.05],
        [0.35, 0.45, 0.15, 0.05],
        [0.35, 0.40, 0.20, 0.05],
        [0.40, 0.05, 0.50, 0.05],
        [0.25, 0.10, 0.60, 0.05],
        [0.15, 0.70, 0.10, 0.05],
    ];
    let score = |reverse: bool| -> Result<_> {
        let mut s = ClassificationScores::new(4)?.with_one_vs_rest(&[0, 1, 2, 3], false)?;
        assert!(s.push_probabilities_f64(0, &[0.; 4]).is_err());
        for i in 0..6 {
            let j = if reverse { 5 - i } else { i };
            s.push_probabilities_f64(labels[j], &p[j])?;
        }
        let r = s.finish()?;
        assert_eq!((r.roc_auc, r.average_precision), (None, None));
        Ok(r.one_vs_rest.unwrap())
    };
    let r = score(false)?;
    assert_eq!(r, score(true)?);
    for (i, c) in r.classes.iter().enumerate() {
        let mut binary = ClassificationScores::new(2)?;
        for (label, row) in labels.into_iter().zip(p) {
            binary.push_probabilities_f64(usize::from(label == i), &[1. - row[i], row[i]])?;
        }
        let b = binary.finish()?;
        assert_eq!(
            (c.roc_auc, c.average_precision),
            (b.roc_auc, b.average_precision)
        );
        assert_eq!(c.positives + c.negatives, 6);
    }
    assert_eq!((r.roc_auc.defined_classes, r.roc_auc.support), (3, 6));
    assert!((r.roc_auc.macro_mean.unwrap() - 0.693056).abs() < 5e-7);
    assert!((r.roc_auc.weighted_mean.unwrap() - 0.704167).abs() < 5e-7);
    Ok(())
}

#[test]
fn normalized_scores_keep_precision_and_handle_undefined_classes() -> Result<()> {
    let new = |strict| ClassificationScores::new(3)?.with_one_vs_rest(&[1, 0], strict);
    for strict in [false, true] {
        let mut single = new(strict)?;
        single.push_logits(1, &[1.; 3])?;
        if strict {
            assert!(single.finish().is_err());
            continue;
        }
        let r = single.finish()?.one_vs_rest.unwrap();
        assert_eq!(r.roc_auc.defined_classes, 0);
        assert_eq!(r.average_precision.macro_mean, Some(1.));
    }
    let mut s = new(true)?;
    for (y, p) in [(0, 0.5), (1, 0.5_f64.next_up())] {
        s.push_probabilities_f64(y, &[1. - p, p, 0.])?;
    }
    assert_eq!(
        s.finish()?.one_vs_rest.unwrap().roc_auc.macro_mean,
        Some(1.)
    );
    let mut s = new(true)?;
    s.push_logits(1, &[0., -900., -900.])?;
    s.push_logits(0, &[1000., 100., 100.])?;
    assert_eq!(
        s.finish()?.one_vs_rest.unwrap().roc_auc.macro_mean,
        Some(0.5)
    );
    let mut s = new(true)?;
    s.push_logits(1, &[0., -900., -900.])?;
    s.push_logits(0, &[1000., 99., 100.])?;
    assert_eq!(
        s.finish()?.one_vs_rest.unwrap().classes[0].roc_auc,
        Some(1.)
    );
    assert!(
        ClassificationScores::new(3)?
            .with_one_vs_rest(&[0, 0], false)
            .is_err()
    );
    Ok(())
}
