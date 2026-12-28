use anyhow::Result;
use tabrivet::{ClassificationScores, WeightedBinaryScores, WeightedScores};

fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() < 1e-12,
        "{actual} differs from {expected}"
    );
}

fn integer_reference(
    labels: &[usize],
    scores: &[f64],
    groups: &[usize],
    copies: &[usize; 4],
) -> Option<f64> {
    let positive: usize = labels
        .iter()
        .zip(groups)
        .filter(|(label, _)| **label == 1)
        .map(|(_, &group)| copies[group])
        .sum();
    if positive == 0 {
        return None;
    }
    let mut order: Vec<_> = (0..labels.len())
        .filter(|&i| copies[groups[i]] > 0)
        .collect();
    order.sort_unstable_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    let (mut seen, mut hits, mut area, mut index) = (0usize, 0usize, 0., 0usize);
    while index < order.len() {
        let score = scores[order[index]];
        let mut added = 0;
        while index < order.len() && scores[order[index]] == score {
            let row = order[index];
            let count = copies[groups[row]];
            seen += count;
            if labels[row] == 1 {
                added += count;
            }
            index += 1;
        }
        hits += added;
        area += added as f64 * hits as f64 / seen as f64;
    }
    Some(area / positive as f64)
}

#[test]
fn fractional_weights_and_metrics_match_the_existing_report() -> Result<()> {
    let mut ordinary = WeightedScores::classification(2)?;
    let mut ranked = WeightedBinaryScores::new();
    for (actual, score, weight) in [(1, 0.8, 0.5), (0, 0.8, 1.5), (1, 0.3, 1.)] {
        let p = [1. - score, score];
        ordinary.push_probabilities(actual, &p, weight)?;
        ranked.push_probabilities(actual, &p, weight)?;
    }
    let report = ranked.finish()?;
    assert_eq!(report.weighted, ordinary.finish()?);
    assert_eq!(report.positive_weight, 1.5);
    close(report.average_precision.unwrap(), 5. / 12.);
    Ok(())
}

#[test]
fn invalid_zero_and_undefined_streams_do_not_consume_rows() -> Result<()> {
    assert!(WeightedBinaryScores::new().finish().is_err());
    let mut all_zero = WeightedBinaryScores::new();
    all_zero.push_probabilities(1, &[0.2, 0.8], 0.)?;
    assert!(all_zero.finish().is_err());

    let mut scores = WeightedBinaryScores::new();
    for weight in [-1., 1e-7, 1e6 + 1., f64::NAN, f64::INFINITY] {
        assert!(scores.push_probabilities(1, &[0.2, 0.8], weight).is_err());
    }
    for p in [&[1.][..], &[1., 0.1], &[1., -1e-9], &[f64::NAN, 1.]] {
        assert!(scores.push_probabilities(0, p, 0.).is_err());
    }
    assert!(scores.push_probabilities(2, &[0.2, 0.8], 1.).is_err());
    scores.push_probabilities(1, &[0.01, 0.99], 0.)?;
    scores.push_probabilities(0, &[0.8, 0.2], 3.)?;
    let report = scores.finish()?;
    assert_eq!(report.weighted.metrics.rows(), 2);
    assert_eq!(
        (report.weighted.positive_rows, report.weighted.zero_rows),
        (1, 1)
    );
    assert_eq!(report.positive_weight, 0.);
    assert_eq!(report.average_precision, None);

    let mut all_positive = WeightedBinaryScores::new();
    all_positive.push_probabilities(1, &[0.9, 0.1], 0.5)?;
    all_positive.push_probabilities(1, &[0.4, 0.6], 1.5)?;
    assert_eq!(all_positive.finish()?.average_precision, Some(1.));
    Ok(())
}

#[test]
fn signed_zero_f64_ties_and_finite_scaling_are_preserved() -> Result<()> {
    let mut zeros = WeightedBinaryScores::new();
    zeros.push_probabilities(1, &[1., -0.], 1.)?;
    zeros.push_probabilities(0, &[1., 0.], 1.)?;
    assert_eq!(zeros.finish()?.average_precision, Some(0.5));

    let next = f64::from_bits(0.5_f64.to_bits() + 1);
    assert_eq!(next as f32, 0.5);
    let mut near = WeightedBinaryScores::new();
    near.push_probabilities(1, &[1. - next, next], 1.)?;
    near.push_probabilities(0, &[0.5, 0.5], 1.)?;
    assert_eq!(near.finish()?.average_precision, Some(1.));

    let mut leading_zero = WeightedBinaryScores::new();
    leading_zero.push_probabilities(0, &[0.01, 0.99], 0.)?;
    leading_zero.push_probabilities(1, &[0.3, 0.7], 1.)?;
    leading_zero.push_probabilities(0, &[0.9, 0.1], 1.)?;
    let report = leading_zero.finish()?;
    assert_eq!(report.average_precision, Some(1.));
    assert_eq!(report.weighted.zero_rows, 1);

    for scale in [1e-5, 1., 1e5] {
        let mut scores = WeightedBinaryScores::new();
        for (y, p, w) in [(1, 0.8, 0.5), (0, 0.8, 1.5), (1, 0.3, 1.)] {
            scores.push_probabilities(y, &[1. - p, p], w * scale)?;
        }
        close(scores.finish()?.average_precision.unwrap(), 5. / 12.);
    }
    let mut extreme = WeightedBinaryScores::new();
    extreme.push_probabilities(1, &[0.1, 0.9], 1e-6)?;
    extreme.push_probabilities(0, &[0.1, 0.9], 1e6)?;
    extreme.push_probabilities(1, &[0.9, 0.1], 1e-6)?;
    let expected = (1e-6 / (1e6 + 1e-6) + 2e-6 / (1e6 + 2e-6)) / 2.;
    let actual = extreme.finish()?.average_precision.unwrap();
    assert!((actual - expected).abs() < 1e-24);
    Ok(())
}

#[test]
fn varied_small_streams_match_integer_threshold_counts() -> Result<()> {
    let mut state = 0xd849_2fd7_1b6c_3a85_u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let groups = [0, 1, 2, 3];
    let levels = [0., 0.3, 0.8, 1.];
    for _ in 0..2048 {
        let scale = [0.125, 1., 1024.][(next() % 3) as usize];
        let mut labels = [0; 4];
        let mut scores = [0.; 4];
        let mut weights = [0; 4];
        let mut actual = WeightedBinaryScores::new();
        for i in 0..4 {
            labels[i] = (next() % 2) as usize;
            scores[i] = levels[(next() % 4) as usize];
            weights[i] = (next() % 4) as usize;
            actual.push_probabilities(
                labels[i],
                &[1. - scores[i], scores[i]],
                weights[i] as f64 * scale,
            )?;
        }
        let report = actual.finish();
        if weights.iter().all(|&weight| weight == 0) {
            assert!(report.is_err());
            continue;
        }
        let expected = integer_reference(&labels, &scores, &groups, &weights);
        let observed = report?.average_precision;
        assert_eq!(observed.is_some(), expected.is_some());
        if let (Some(a), Some(b)) = (observed, expected) {
            close(a, b);
        }
    }
    Ok(())
}

#[test]
fn repeated_group_draws_match_the_unweighted_f64_accumulator() -> Result<()> {
    let labels = [1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0];
    let groups = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3];
    let models = [
        [
            0.90, 0.80, 0.70, 0.60, 0.50, 0.45, 0.30, 0.20, 0.10, 0.95, 0.85, 0.65,
        ],
        [
            0.90, 0.30, 0.10, 0.80, 0.80, 0.20, 0.70, 0.10, 0.10, 0.50, 0.40, 0.25,
        ],
    ];
    let mut outcomes = [0; 4];
    for mut draw in 0..256 {
        let mut copies = [0; 4];
        for _ in 0..4 {
            copies[draw % 4] += 1;
            draw /= 4;
        }
        let mut aps = [None; 2];
        for (model, predictions) in models.iter().enumerate() {
            let mut weighted = WeightedBinaryScores::new();
            let mut ordinary = WeightedScores::classification(2)?;
            let mut expanded = ClassificationScores::new(2)?;
            for i in 0..labels.len() {
                let score = predictions[i];
                let p = [1. - score, score];
                let n = copies[groups[i]];
                weighted.push_probabilities(labels[i], &p, n as f64)?;
                ordinary.push_probabilities(labels[i], &p, n as f64)?;
                for _ in 0..n {
                    expanded.push_probabilities_f64(labels[i], &p)?;
                }
            }
            let report = weighted.finish()?;
            assert_eq!(report.weighted, ordinary.finish()?);
            let reference = expanded.finish()?.average_precision;
            assert_eq!(report.average_precision.is_some(), reference.is_some());
            if let (Some(actual), Some(expected)) = (report.average_precision, reference) {
                close(actual, expected);
            }
            let independent = integer_reference(&labels, predictions, &groups, &copies);
            assert_eq!(report.average_precision.is_some(), independent.is_some());
            if let (Some(actual), Some(expected)) = (report.average_precision, independent) {
                close(actual, expected);
            }
            aps[model] = report.average_precision;
        }
        if copies == [0, 4, 0, 0] {
            assert_eq!(aps[1], Some(0.5));
        }
        if copies == [0, 0, 0, 4] {
            assert_eq!(aps, [None, None]);
        }
        match (aps[0], aps[1]) {
            (Some(a), Some(b)) if (a - b).abs() <= 1e-12 => outcomes[1] += 1,
            (Some(a), Some(b)) if b > a => outcomes[0] += 1,
            (Some(_), Some(_)) => outcomes[2] += 1,
            (None, None) => outcomes[3] += 1,
            _ => unreachable!("the models have the same labels and weights"),
        }
    }
    assert_eq!(outcomes, [230, 6, 19, 1]);
    Ok(())
}
