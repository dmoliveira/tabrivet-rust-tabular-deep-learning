use super::{Scores, blend, report::loss};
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
    row.update(&[40.], &[1], &[(0, 1.)], 0.5);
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
    row.update(&[0.; 256], &[255], &vec![(0, 1.); 65_536], 0.5);
    assert_eq!((row.network_class, row.prediction), (0, 255));
    assert_eq!(row.blended[255], 0.5 + 1. / 512.);
    assert_eq!(row.blended.iter().sum::<f64>(), 1.);
    // Even when both probabilities round to 0.5, a zero vote weight
    // must keep the model's original logit ordering.
    let mut binary = Scores::new(2);
    binary.update(&[f32::MIN_POSITIVE], &[], &[], 0.);
    assert_eq!(binary.blended, [0.5, 0.5]);
    assert_eq!(binary.prediction, 1);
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
