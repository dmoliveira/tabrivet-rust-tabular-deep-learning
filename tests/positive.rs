use anyhow::Result;
use tabrivet::{ClassificationScores, GroupedClassificationScores};

#[test]
fn winning_confidence_can_hide_class_one_error() -> Result<()> {
    let mut rows = [(1, 0.25), (0, 0.25), (1, 0.75), (1, 0.75)];
    rows.reverse();
    for data in [rows, rows.map(|(y, p)| (1 - y, 1. - p))] {
        let mut grouped = GroupedClassificationScores::new(2)?.with_positive_reliability()?;
        let mut separate = ClassificationScores::new(2)?.with_positive_reliability()?;
        let mut original = ClassificationScores::new(2)?;
        for (y, p) in data {
            grouped.push_probabilities_f64(if p < 0.5 { "a" } else { "b" }, y, &[1. - p, p])?;
            if p < 0.5 {
                separate.push_probabilities_f64(y, &[1. - p, p])?;
            }
            original.push_probabilities_f64(y, &[1. - p, p])?;
        }
        let mut r = grouped.finish()?;
        assert_eq!(r.groups[0].scores, separate.finish()?);
        let pos = r.overall.positive_reliability.take().unwrap();
        assert_eq!(r.overall, original.finish()?);
        assert!(
            serde_json::to_value(&r.overall)?
                .get("positive_reliability")
                .is_none()
        );
        assert_eq!(
            (
                r.overall.expected_calibration_error,
                pos.expected_calibration_error
            ),
            (0., 0.25)
        );
        assert!(pos.svg().contains("Observed fraction of class 1"));
        assert_eq!(
            pos.bins
                .iter()
                .map(|b| (b.rows, b.mean_probability))
                .collect::<Vec<_>>(),
            [(2, 0.25), (2, 0.75)]
        );
    }
    Ok(())
}

#[test]
fn probabilities_keep_exact_edges_and_small_logit_tails() -> Result<()> {
    let new = || ClassificationScores::new(2)?.with_positive_reliability();
    assert!(new()?.finish().is_err());
    assert!(
        ClassificationScores::new(3)?
            .with_positive_reliability()
            .is_err()
    );
    let mut s = new()?;
    assert!(s.push_probabilities_f64(1, &[0.5, 1.]).is_err());
    for p in [0., 0.5_f64.next_down(), 0.5, 0.5_f64.next_up(), 1.] {
        s.push_probabilities_f64(1, &[1. - p, p])?;
    }
    let r = s.finish()?;
    assert_eq!(r.roc_auc, None);
    let bins = r.positive_reliability.unwrap().bins;
    assert_eq!(
        bins.iter().map(|b| (b.lower, b.events)).collect::<Vec<_>>(),
        [(0., 1), (0.4, 1), (0.5, 2), (0.9, 1)]
    );
    let mut tiny = new()?;
    tiny.push_logits(0, &[-60.])?;
    assert!(tiny.finish()?.positive_reliability.unwrap().bins[0].mean_probability > 0.);
    Ok(())
}
