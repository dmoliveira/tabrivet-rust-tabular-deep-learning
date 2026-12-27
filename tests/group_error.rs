use anyhow::Result;
use tabrivet::{GroupedRegressionScores, WeightedScores};

#[test]
fn identical_rmse_can_hide_opposite_kinds_of_error() -> Result<()> {
    for (pred, bias, within) in [
        ([6., 10., 38., 78., 999.], 2., 0.),
        ([6., 6., 42., 78., 999.], 0., 2.),
        ([6., 10., 42., 78., 999.], 1., 3_f64.sqrt()),
    ] {
        for scale in [0.01, 1., 1e5] {
            let mut s = GroupedRegressionScores::new(3)?;
            let mut ref_score = WeightedScores::regression();
            for i in [3, 0, 4, 2, 1] {
                let (y, w) = ([4., 8., 40., 80., 9.][i], [1., 1., 3., 3., 0.][i] * scale);
                s.push(i / 2, y, pred[i], w)?;
                ref_score.push(y, pred[i], w)?;
            }
            let r = s.finish()?;
            assert_eq!(r.overall, ref_score.finish()?);
            assert_eq!((r.contributing_groups, r.zero_mass_groups), (2, 1));
            assert!(
                (r.bias_rms - bias).abs() < 1e-12 && (r.within_group_rms - within).abs() < 1e-12
            );
        }
    }
    Ok(())
}

#[test]
fn small_variations_survive_and_rejections_do_not_consume_groups() -> Result<()> {
    for unit in [2_f64.powi(-740), 1., 2_f64.powi(740)] {
        let mut s = GroupedRegressionScores::new(1)?;
        assert!(s.push(0, 1., f64::NAN, 0.).is_err());
        assert!(s.push(0, 0., 0., -1.).is_err());
        let base = 2_f64.powi(52);
        s.push(1, 0., base * unit, 1.)?;
        assert!(s.push(2, 0., 1., 1.).is_err());
        s.push(1, 0., (base + 1.) * unit, 1.)?;
        let r = s.finish()?;
        assert_eq!(r.within_group_rms, unit / 2.);
        assert_eq!(r.overall.positive_rows, 2);
    }
    let mut empty = GroupedRegressionScores::new(2)?;
    empty.push(0, 0., 1., 0.)?;
    assert!(empty.finish().is_err());
    Ok(())
}

#[test]
fn compare_interleaved_groups_to_two_pass_reference() -> Result<()> {
    for pattern in 0..16 {
        for labels in 0..16 {
            for weights in 1..81 {
                let rows = std::array::from_fn::<_, 4, _>(|i| {
                    (
                        (labels >> i) & 1usize,
                        if pattern & (1 << i) == 0 { -2. } else { 3. },
                        ((weights / 3_i32.pow(i as u32)) % 3) as f64,
                    )
                });
                for rows in [rows, [rows[3], rows[2], rows[1], rows[0]]] {
                    let mut s = GroupedRegressionScores::new(2)?;
                    let mut plain = WeightedScores::regression();
                    let (mut mass, mut total) = ([0.; 2], [0.; 2]);
                    for (g, e, w) in rows {
                        s.push(g, 0., e, w)?;
                        plain.push(0., e, w)?;
                        mass[g] += w;
                        total[g] += w * e;
                    }
                    let r = s.finish()?;
                    assert_eq!(r.overall, plain.finish()?);
                    let (mut b, mut v) = (0., 0.);
                    for (g, e, w) in rows {
                        if w > 0. {
                            let mean = total[g] / mass[g];
                            b += w * mean.powi(2);
                            v += w * (e - mean).powi(2);
                        }
                    }
                    assert!((r.bias_rms - (b / r.overall.weight_sum).sqrt()).abs() < 1e-12);
                    assert!((r.within_group_rms - (v / r.overall.weight_sum).sqrt()).abs() < 1e-12);
                    assert!(
                        (r.overall.metrics.score() - r.bias_rms.hypot(r.within_group_rms)).abs()
                            < 1e-12
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn concentrated_weights_and_opposite_extremes_are_order_safe() -> Result<()> {
    for pair in [[(0., 1e6), (2., 1e-6)], [(2., 1e-6), (0., 1e6)]] {
        let mut s = GroupedRegressionScores::new(1)?;
        for (e, w) in pair {
            s.push("g", 0., e, w)?;
        }
        let r = s.finish()?;
        assert!((r.bias_rms * (1e6 + 1e-6) / 2e-6 - 1.).abs() < 1e-12);
        assert!((r.within_group_rms * (1e6 + 1e-6) / 2. - 1.).abs() < 1e-12);
    }
    let mut s = GroupedRegressionScores::new(1)?;
    s.push(1, 0., 1e308, 1e-6)?;
    assert!(s.push(1, 0., -1e308, 1e-6).is_err());
    let r = s.finish()?;
    assert_eq!(r.overall.positive_rows, 1);
    assert_eq!(r.within_group_rms, 0.);
    Ok(())
}
