use anyhow::Result;
use tabrivet::{RegressionScores, WeightedScores};

fn score(data: &[(f64, f64, f64)]) -> Result<Option<f64>> {
    let mut s = RegressionScores::new();
    let mut reference = WeightedScores::regression();
    for &(x, y, w) in data {
        s.push(x, y, w)?;
        reference.push(x, y, w)?;
    }
    let report = s.finish()?;
    assert_eq!(report.overall, reference.finish()?);
    Ok(report.pearson)
}

#[test]
fn signed_direction_is_independent_of_magnitude_errors() -> Result<()> {
    for (factor, r) in [(3., Some(1.)), (-1., Some(-1.)), (0., None)] {
        assert_eq!(
            score(
                &[(-1., 2.), (0., 5.), (1., 1.), (1., 1.), (42., 0.)].map(|(y, w)| (
                    y,
                    factor * y,
                    w
                ))
            )?,
            r
        );
    }
    assert_eq!(score(&[(4., 9., 1.), (4., 1., 1.)])?, None);
    assert_eq!(score(&[(1., 3., 1.)])?, None);
    assert!(score(&[(1., 3., 0.)]).is_err());
    let mut s = RegressionScores::new();
    for row in [
        (f64::NAN, 1., 0.),
        (1., f64::INFINITY, 1.),
        (1., 1., -1.),
        (1., 2., 1e7),
    ] {
        assert!(s.push(row.0, row.1, row.2).is_err());
    }
    s.push(1., 0., 1.)?;
    assert_eq!(s.finish()?.overall.positive_rows, 1);
    Ok(())
}

#[test]
fn pooling_includes_between_fold_variation() -> Result<()> {
    let rows = [(0., 10., 1.), (1., 11., 1.), (10., 0., 1.), (11., 1., 1.)];
    assert_eq!(score(&rows[..2])?, Some(1.));
    assert_eq!(score(&rows[2..])?, Some(1.));
    assert!((score(&rows)?.unwrap() + 99. / 101.).abs() < 1e-14);
    assert_eq!(
        score(&[(0., 0., 1.), (0., 0., 1.), (1., 2., 1.)])?,
        Some(1.)
    );
    Ok(())
}

#[test]
fn correlation_preserves_small_spreads_and_split_weights() -> Result<()> {
    for w in [1e-6, 1., 3e5] {
        let rows = [(-1., 1., w), (0., 0., 2. * w), (1., 1., 3. * w)];
        for order in [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 1, 0],
            [2, 0, 1],
        ] {
            assert!((score(&order.map(|i| rows[i]))?.unwrap() - 1. / 10_f64.sqrt()).abs() < 1e-13);
        }
    }
    for (base, unit) in [
        (2f64.powi(48), 1.),
        (0., 2f64.powi(-600)),
        (0., 2f64.powi(600)),
    ] {
        for mass in [1e-6, 1., 5e5] {
            let rows = [(0., 1., 1.), (1., 0., 2.), (2., 2., 1.)]
                .map(|(x, y, w)| (base + x * unit, base + y * unit, w * mass));
            let expected = 1. / 5.5_f64.sqrt();
            for order in [
                [0, 1, 2],
                [0, 2, 1],
                [1, 0, 2],
                [1, 2, 0],
                [2, 1, 0],
                [2, 0, 1],
            ] {
                assert!((score(&order.map(|i| rows[i]))?.unwrap() - expected).abs() < 1e-13);
            }
            let split = (rows[1].0, rows[1].1, mass);
            assert!((score(&[rows[0], split, rows[2], split])?.unwrap() - expected).abs() < 1e-13);
        }
    }
    Ok(())
}
