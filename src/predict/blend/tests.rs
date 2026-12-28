use super::{
    ReferenceSupport, Scores, blend,
    report::{loss, partial_loss},
};
use anyhow::{Result, ensure};

#[test]
fn extreme_logits_keep_finite_loss_unless_votes_exclude_the_truth() {
    let w = 0.75;
    assert_eq!(loss(1_200., w, 0, 3), Some(1_200. + 4_f64.ln()));
    assert_eq!(loss(1_200., 1., 0, 3), None);
    assert_eq!(loss(1_200., 1., 2, 3), Some(-(2_f64 / 3.).ln()));
    assert_eq!(loss(1_200., 0., 0, 3), Some(1_200.));
    let tiny = f64::from_bits(1);
    assert!((loss(1_200., tiny, 1, 3).unwrap() - (3_f64.ln() - tiny.ln())).abs() < 1e-12);
    for p in [0.001_f64, 0.15, 0.7, 1.] {
        for votes in 0..=3 {
            let expected = -blend(p, votes, 3, w).ln();
            assert!((loss(-p.ln(), w, votes, 3).unwrap() - expected).abs() < 1e-14);
        }
    }
}

#[test]
fn confident_network_keeps_small_losses_when_neighbors_agree() {
    let mut row = Scores::new(2);
    row.update(&[40.], &[1], &[(0, 1.)], 0.5, None);
    let direct = row.tail.ln_1p();
    assert!((direct / 4.248354255291589e-18 - 1.).abs() < 1e-14);
    for w in [0.25, 0.5, 0.75] {
        let expected = (1. - w) * direct;
        let actual = loss(direct, w, 3, 3).unwrap();
        assert!((actual / expected - 1.).abs() < 1e-14, "{actual}");
    }
}

#[test]
fn all_256_classes_and_65536_votes_fit_without_wrapping() {
    let mut row = Scores::new(256);
    row.update(&[0.; 256], &[255], &vec![(0, 1.); 65_536], 0.5, None);
    assert_eq!((row.network_class, row.prediction), (0, 255));
    assert_eq!(row.blended[255], 0.5 + 1. / 512.);
    assert_eq!(row.blended.iter().sum::<f64>(), 1.);
    // Even when both probabilities round to 0.5, a zero vote weight
    // must keep the model's original logit ordering.
    let mut binary = Scores::new(2);
    binary.update(&[f32::MIN_POSITIVE], &[], &[], 0., None);
    assert_eq!(binary.blended, [0.5, 0.5]);
    assert_eq!(binary.prediction, 1);
}

#[test]
fn partial_support_changes_only_the_represented_mass() -> Result<()> {
    let p = [0.2, 0.3, 0.5];
    let counts = [2, 1, 0];
    let site = ReferenceSupport::new(3, &[0, 0, 1, 1])?;
    let full = ReferenceSupport::new(3, &[0, 0, 1, 2])?;
    let close = |actual: Vec<f64>, expected: [f64; 3]| {
        assert_eq!(actual.len(), 3);
        assert!(actual.iter().all(|x| (0.0..=1.).contains(x)));
        assert!((actual.iter().sum::<f64>() - 1.).abs() < 1e-12);
        for (a, b) in actual.into_iter().zip(expected) {
            assert!((a - b).abs() < 1e-12, "{a} != {b}");
        }
    };
    close(site.blend(&p, &counts, 0.6)?, [0.28, 0.22, 0.50]);
    close(full.blend(&p, &counts, 0.6)?, [0.48, 0.32, 0.20]);
    close(site.blend(&p, &counts, 1.)?, [1. / 3., 1. / 6., 0.5]);
    close(site.blend(&[0., 0., 1.], &counts, 1.)?, [0., 0., 1.]);
    close(site.blend(&[0., 1., 0.], &counts, 0.6)?, [0.4, 0.6, 0.]);
    assert_eq!(site.blend(&p, &counts, 0.)?, p);
    assert_eq!(site.blend(&p, &[0; 3], 1.)?, p);
    assert_eq!(
        ReferenceSupport::new(3, &[1])?.blend(&p, &[0, 4, 0], 1.)?,
        p
    );
    assert_eq!(site.flags(), [true, true, false]);
    assert_eq!(site.represented(), 2);
    assert!(ReferenceSupport::new(3, &[]).is_err());
    assert!(ReferenceSupport::new(3, &[3]).is_err());
    assert!(ReferenceSupport::new(257, &[0]).is_err());
    assert!(site.blend(&p, &[0, 0, 1], 0.6).is_err());
    assert!(site.blend(&p, &[65536, 1, 0], 0.6).is_err());
    assert!(site.blend(&p, &counts[..2], 0.6).is_err());
    for bad in [f64::NAN, f64::INFINITY, -0.1, 1.1] {
        assert!(site.blend(&p, &counts, bad).is_err());
        assert!(site.blend(&[bad, 0.3, 0.5], &counts, 0.6).is_err());
    }
    assert!(site.blend(&[0.1, 0.3, 0.5], &counts, 0.6).is_err());
    Ok(())
}

#[test]
fn represented_log_loss_agrees_with_probabilities_and_survives_underflow() -> Result<()> {
    let site = ReferenceSupport::new(4, &[0, 2])?;
    let logits = [-1.5, 1., -0.25, 0.5];
    let mut row = Scores::new(4);
    for w in [0.001, 0.6, 1.] {
        row.update(
            &logits,
            &[0, 0, 2],
            &[(0, 1.), (1, 0.8), (2, 0.6)],
            w,
            Some(&site),
        );
        for i in 0..4 {
            let direct = -row.network[i].ln();
            let actual = partial_loss(&logits, i, &site, direct, w, row.counts[i], 3).unwrap();
            assert!((actual + row.blended[i].ln()).abs() < 1e-14);
        }
    }
    let raw = [-1200., 0., -1200., 0.];
    let direct = 1200. + 2_f64.ln();
    assert_eq!(partial_loss(&raw, 0, &site, direct, 1., 0, 1), None);
    assert_eq!(partial_loss(&raw, 0, &site, direct, 1., 1, 1), Some(1200.));
    assert_eq!(
        partial_loss(&raw, 3, &site, 2_f64.ln(), 1., 0, 1),
        Some(2_f64.ln())
    );
    let tiny = partial_loss(&[40., 0., 0., 0.], 0, &site, 0., 1., 1, 1).unwrap();
    assert!((tiny / (2. * (-40_f64).exp()) - 1.).abs() < 1e-14);
    Ok(())
}

#[test]
#[ignore = "requires the pinned Lean toolchain"]
fn lean_neighbor_mixtures_match_rust() -> Result<()> {
    let out = std::process::Command::new("lean")
        .current_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("proofs"))
        .args(["--run", "Blend.lean"])
        .output()?;
    ensure!(
        out.status.success(),
        "Lean failed\n{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let text = std::str::from_utf8(&out.stdout)?;
    assert_eq!(text.lines().count(), 30);
    for line in text.lines() {
        let fields = line
            .split_ascii_whitespace()
            .map(str::parse::<u32>)
            .collect::<Result<Vec<_>, _>>()?;
        let [classes, d, k, w, scale, values @ ..] = fields.as_slice() else {
            anyhow::bail!("invalid blend fixture")
        };
        let n = *classes as usize;
        assert_eq!(values.len(), n * 3 + 1);
        let mut mass = 0.;
        for i in 0..n {
            let actual = blend(
                f64::from(values[i]) / f64::from(*d),
                values[n + i],
                *k as usize,
                f64::from(*w) / f64::from(*scale),
            );
            let expected = f64::from(values[2 * n + i]) / f64::from(values[3 * n]);
            assert!((actual - expected).abs() <= f64::EPSILON);
            mass += actual;
        }
        assert!((mass - 1.).abs() <= 2. * f64::EPSILON);
    }
    Ok(())
}
