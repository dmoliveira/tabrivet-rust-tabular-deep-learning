use super::*;

#[test]
fn literal_swaps_and_frozen_loss_agree() -> Result<()> {
    // Rows 9 and 10 tie across the cutoff. A grade-based tie break would
    // promote the later, higher grade. Rows 10 and 11 are both outside.
    let scores: [f32; 12] = [4., 7., 3., 6., 2., 5., 1., 8., 9., -0., 0., -2.];
    let grades = [0, 2, 1, 3, 2, 1, 1, 0, 2, 0, 3, 2];
    let mut order: [usize; 12] = std::array::from_fn(|i| i);
    order.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap());
    assert_eq!(order[9..], [9, 10, 11]);
    let dcg = |rows: &[usize]| {
        rows[..10]
            .iter()
            .enumerate()
            .map(|(i, &j)| (2_f64.powi(i32::from(grades[j])) - 1.) / ((i + 2) as f64).log2())
            .sum::<f64>()
    };
    let mut ideal = order;
    ideal.sort_by_key(|&i| std::cmp::Reverse(grades[i]));
    let mut delta = [[0.; 12]; 12];
    let (mut count, mut mass) = (0, 0.);
    for (i, &h) in order.iter().enumerate() {
        for (j, &l) in order.iter().enumerate() {
            if grades[h] > grades[l] {
                let mut other = order;
                other.swap(i, j);
                delta[h][l] = (dcg(&other) - dcg(&order)).abs() / dcg(&ideal);
                mass += delta[h][l];
                count += 1;
            }
        }
    }
    let query = ranknet_pairs(&grades, &scores, 11, RankWeighting::NdcgAt10)?;
    assert_eq!(query.pairs.len(), count);
    assert!(!query.uniform_fallback);
    assert!(delta[10][9] > 0.);
    assert_eq!(delta[10][11], 0.);
    for pair in &query.pairs {
        assert!((pair.weight - delta[pair.higher][pair.lower] / mass).abs() < 1e-14);
    }
    #[cfg(feature = "train")]
    {
        let reference = |x: [f64; 12]| {
            let mut total = 0.;
            for h in 0..12 {
                for l in 0..12 {
                    total += delta[h][l] * (1. + (x[l] - x[h]).exp()).ln();
                }
            }
            total / mass
        };
        let mut gradient = scores;
        let loss = swap_gradient(&grades.map(f32::from), &mut gradient, 11)?;
        let x = scores.map(f64::from);
        assert!((reference(x) - loss).abs() < 1e-13);
        for (i, &g) in gradient.iter().enumerate() {
            let mut shifted = x;
            shifted[i] += 1e-5;
            let plus = reference(shifted);
            shifted[i] -= 2e-5;
            let difference = (plus - reference(shifted)) / 2e-5;
            assert!((difference - f64::from(g)).abs() < 1e-8, "row {i}");
        }
    }
    Ok(())
}

#[test]
fn a_sample_missing_ten_retains_its_original_pairs() -> Result<()> {
    let grades: Vec<_> = (0..65_536).map(|i| (i % 2) as u8).collect();
    let mut scores = vec![0.; grades.len()];
    let uniform = ranknet_pairs(&grades, &scores, u64::MAX, RankWeighting::Uniform)?;
    assert_eq!(uniform.pairs.len(), 4096);
    assert!(!uniform.uniform_fallback);
    let mut touched = vec![false; grades.len()];
    for pair in &uniform.pairs {
        touched[pair.higher] = true;
        touched[pair.lower] = true;
    }
    for i in (0..scores.len()).filter(|&i| !touched[i]).take(10) {
        scores[i] = 1.;
    }
    let swap = ranknet_pairs(&grades, &scores, u64::MAX, RankWeighting::NdcgAt10)?;
    assert!(swap.uniform_fallback);
    assert_eq!(swap.pairs, uniform.pairs);
    let unused = touched.iter().rposition(|b| !b).unwrap();
    #[cfg(feature = "train")]
    {
        let labels: Vec<_> = grades.iter().map(|&g| f32::from(g)).collect();
        let mut gradient = scores.clone();
        let loss = swap_gradient(&labels, &mut gradient, u64::MAX)?;
        assert!((loss - std::f64::consts::LN_2).abs() < 1e-12);
        let mut expected = vec![0.; grades.len()];
        for p in uniform.pairs {
            expected[p.higher] -= 0.5 / 4096.;
            expected[p.lower] += 0.5 / 4096.;
        }
        assert_eq!(gradient, expected);
        gradient[unused] = f32::INFINITY;
        assert!(swap_gradient(&labels, &mut gradient, u64::MAX).is_err());
    }
    scores[unused] = f32::NAN;
    for mode in [RankWeighting::Uniform, RankWeighting::NdcgAt10] {
        assert!(ranknet_pairs(&grades, &scores, u64::MAX, mode).is_err());
        assert!(ranknet_pairs(&[0, 1], &[0.], 0, mode).is_err());
        assert!(ranknet_pairs(&[0, 32], &[0., 1.], 0, mode).is_err());
        assert!(ranknet_pairs(&[3, 3], &[0., 1.], 0, mode).is_err());
    }
    Ok(())
}

#[cfg(feature = "train")]
#[test]
fn opposite_extremes_are_widened_before_subtraction() -> Result<()> {
    for (y, decreasing) in [([31., 0.], true), ([0., 31.], false)] {
        let mut g = [f32::MIN, f32::MAX];
        let loss = swap_gradient(&y, &mut g, 42)?;
        if decreasing {
            assert!((loss / f64::from(f32::MAX) - 2.).abs() < 1e-14);
            assert_eq!(g, [-1., 1.]);
        } else {
            assert_eq!(loss, 0.);
            assert_eq!(g, [0., 0.]);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the pinned Lean toolchain"]
fn lean_swap_spec_matches_factored_weights() -> Result<()> {
    let out = std::process::Command::new("lean")
        .current_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("proofs"))
        .args(["--run", "Swap.lean"])
        .output()?;
    ensure!(
        out.status.success(),
        "Lean failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = std::str::from_utf8(&out.stdout)?;
    assert_eq!(text.lines().count(), 756);
    for line in text.lines() {
        let values = line
            .split_ascii_whitespace()
            .map(str::parse::<u64>)
            .collect::<Result<Vec<_>, _>>()?;
        let [h, l, dh, dl, delta] = values[..] else {
            anyhow::bail!("bad swap fixture")
        };
        // All scaled integer products are below 2^53 and exactly representable.
        assert_eq!(swap(h as u8, l as u8, dh as f64, dl as f64), delta as f64);
    }
    Ok(())
}
