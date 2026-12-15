use super::*;
use proptest::prelude::*;

#[test]
fn parallel_scoring_preserves_order_probabilities_and_ties() -> Result<()> {
    use crate::Prediction;
    let mut train = SuffixBuilder::new(2, 2, 512)?;
    train.observe(&[1, 1], 0)?;
    train.observe(&[0, 0], 1)?;
    let one = train.finish()?;
    let many = one.clone().with_threads(4)?;
    let histories = (0..521)
        .map(|i| [&[][..], &[1], &[0, 0], &[0, 1]][i % 4])
        .collect::<Vec<_>>();
    let row = Prediction::Classification {
        prediction: 1,
        probabilities: vec![0.5, 0.5],
    };
    let original = vec![row; histories.len()];
    for model in [&one, &many] {
        let mut p = vec![0.; histories.len() * 2];
        model.probabilities_batch_into(&histories, 4, &mut p)?;
        let mut predictions = original.clone();
        model.blend_batch(&histories, 4, 0., &mut predictions)?;
        assert_eq!(predictions, original);
        model.blend_batch(&histories, 4, 0.25, &mut predictions)?;
        for ((history, values), prediction) in
            histories.iter().zip(p.as_chunks::<2>().0).zip(&predictions)
        {
            assert_eq!(values.as_slice(), model.probabilities(history, 4)?);
            assert_eq!(
                *prediction,
                Prediction::Classification {
                    prediction: usize::from(values[1] > values[0]),
                    probabilities: values.iter().map(|x| 0.375 + 0.25 * x).collect(),
                }
            );
        }
        model.blend_batch(&histories, 4, 1., &mut predictions)?;
        for (prediction, values) in predictions.iter().zip(p.as_chunks::<2>().0) {
            let Prediction::Classification { probabilities, .. } = prediction else {
                unreachable!()
            };
            assert_eq!(probabilities, values);
        }
    }
    Ok(())
}

#[test]
fn batch_errors_never_partially_replace_outputs() -> Result<()> {
    use crate::Prediction;
    let mut train = SuffixBuilder::new(256, 2, 512)?;
    train.observe(&[0], 1)?;
    let model = train.finish()?;
    assert!(
        model
            .probabilities_batch_into(&[[0]; 32_769], 1, &mut [])
            .is_err()
    );
    let mut train = SuffixBuilder::new(2, 1, 512)?;
    train.observe(&[1], 1)?;
    let model = train.finish()?;
    let mut p = [-2.; 4];
    assert!(
        model
            .probabilities_batch_into(&[[0], [2]], 1, &mut p)
            .is_err()
    );
    assert_eq!(p, [-2.; 4]);
    let ok = Prediction::Classification {
        prediction: 0,
        probabilities: vec![0.7, 0.3],
    };
    for bad in [
        Prediction::Regression { prediction: 1. },
        Prediction::Classification {
            prediction: 1,
            probabilities: vec![0.8, 0.7],
        },
        Prediction::Classification {
            prediction: 2,
            probabilities: vec![0.7, 0.3],
        },
        Prediction::Classification {
            prediction: 0,
            probabilities: vec![1.],
        },
    ] {
        let mut predictions = [ok.clone(), bad];
        let before = predictions.clone();
        assert!(
            model
                .blend_batch(&[[1], [1]], 1, 1., &mut predictions)
                .is_err()
        );
        assert_eq!(predictions, before);
    }
    let mut predictions = [ok.clone()];
    for w in [-1., f64::NAN, 1.1] {
        assert!(model.blend_batch(&[[1]], 1, w, &mut predictions).is_err());
    }
    assert_eq!(predictions, [ok]);
    Ok(())
}

#[test]
fn budget_rejections_preserve_the_whole_training_row() -> Result<()> {
    let mut too_small = SuffixBuilder::new(3, 2, 48)?;
    assert!(too_small.observe(&[0, 1], 2).is_err());
    assert!(too_small.finish().is_err());
    let mut train = SuffixBuilder::new(3, 2, 49)?;
    train.observe(&[0, 1], 2)?;
    assert!(train.observe(&[2, 1], 2).is_err()); // new child
    assert!(train.observe(&[0, 1], 0).is_err()); // new outcomes
    assert!(train.observe(&[3, 0, 1], 2).is_err());
    assert!(train.observe(&[0, 1], 3).is_err());
    train.observe(&[2, 0, 1], 2)?; // existing slots only
    let model = train.finish()?;
    assert_eq!(model.storage_bytes(), 49);
    assert_eq!((model.contexts(), model.nonzeros()), (3, 3));
    for suffix in [&[][..], &[1], &[0, 1]] {
        assert_eq!(model.counts(suffix)?, [0, 0, 2]);
    }
    assert_eq!(model.counts(&[2, 1])?, [0; 3]);
    assert_eq!(model.counts(&[1, 0])?, [0; 3]);
    assert!(model.counts(&[2, 0, 1]).is_err());
    Ok(())
}

#[test]
fn bounded_histories_cold_start_and_stable_ties() -> Result<()> {
    for (states, order, budget) in [(1, 0, 21), (257, 1, 21), (2, 17, 21), (2, 0, 20)] {
        assert!(SuffixBuilder::new(states, order, budget).is_err());
    }
    let mut train = SuffixBuilder::new(3, 0, 26)?;
    train.observe(&[], 2)?;
    train.observe(&[1, 1], 0)?;
    let prior = train.finish()?;
    assert_eq!(prior.probabilities(&[2], 1)?, [0.4, 0.2, 0.4]);
    let best = prior.top_k(&[0], 10, 2)?;
    assert_eq!(best.iter().map(|s| s.class).collect::<Vec<_>>(), [0, 2]);
    assert_eq!(best[1].probability, 0.4);
    assert!(prior.top_k(&[], 1, 0).is_err());
    assert!(prior.top_k(&[], 1, 4).is_err());
    let mut p = [-1.; 3];
    assert!(prior.probabilities_into(&[3], 1, &mut p).is_err());
    assert!(prior.probabilities_into(&[], 0, &mut p).is_err());
    assert!(prior.probabilities_into(&[], 1, &mut p[..2]).is_err());
    assert_eq!(p, [-1.; 3]);
    Ok(())
}

#[test]
fn every_byte_is_a_valid_event_at_full_width() -> Result<()> {
    let mut a = SuffixBuilder::new(256, MAX_ORDER, 64 << 10)?;
    let mut b = SuffixBuilder::new(256, MAX_ORDER, 64 << 10)?;
    for id in 0..=u8::MAX {
        a.observe(&[id; MAX_ORDER], id)?;
        b.observe(&[255 - id; MAX_ORDER], 255 - id)?;
    }
    let (a, b) = (a.finish()?, b.finish()?);
    assert_eq!(a.events, b.events);
    assert_eq!(a.labels, b.labels);
    assert_eq!(a.counts, b.counts);
    assert_eq!(a.contexts(), 4097);
    assert_eq!(a.nonzeros(), 4352);
    for strength in [1, u32::MAX] {
        let mut p = [0.; 256];
        let m = a.probabilities_into(&[255; MAX_ORDER + 4], strength, &mut p)?;
        assert_eq!(
            m,
            SuffixMatch {
                depth: MAX_ORDER,
                support: 1
            }
        );
        assert!(p.iter().all(|&v| v > 0. && v.is_finite()));
        assert!((p.iter().sum::<f64>() - 1.).abs() < 1e-13);
        assert!(p[255] > p[0]);
    }
    Ok(())
}

proptest! {
    #[test]
    fn agrees_with_direct_history_filtering(
        training in prop::collection::vec((prop::collection::vec(0u8..4, 0..8), 0u8..4), 1..80),
        history in prop::collection::vec(0u8..4, 0..10),
        order in 0usize..=6,
        strength in 1u32..=500,
    ) {
        let mut builder = SuffixBuilder::new(4, order, 8192).unwrap();
        for (events, next) in &training {
            builder.observe(events, *next).unwrap();
        }
        let model = builder.finish().unwrap();
        let mut expected = [0.25; 4];
        let mut last = (0, 0);
        for depth in 0..=order.min(history.len()) {
            let suffix = &history[history.len()-depth..];
            let mut counts = [0; 4];
            for (events, label) in &training {
                if events.ends_with(suffix) {
                    counts[*label as usize] += 1;
                }
            }
            prop_assert_eq!(model.counts(suffix).unwrap(), counts);
            let n = counts.iter().sum::<u32>();
            if n > 0 {
                last = (depth, n);
                let a = if depth == 0 {4.} else {f64::from(strength)};
                for (p, count) in expected.iter_mut().zip(counts) {
                    *p = (f64::from(count) + a * *p) / (f64::from(n) + a);
                }
            }
        }
        let mut p = [0.; 4];
        let matched = model.probabilities_into(&history, strength, &mut p).unwrap();
        prop_assert_eq!((matched.depth, matched.support), last);
        prop_assert_eq!(p, expected);
        let mut rank = [0, 1, 2, 3];
        rank.sort_by(|&i,&j| expected[j].total_cmp(&expected[i]));
        let top = model.top_k(&history, strength, 3).unwrap();
        for (item, class) in top.iter().zip(rank) {
            prop_assert_eq!(item.class, class);
            prop_assert_eq!(item.probability, expected[class]);
        }
    }
}

#[test]
#[ignore = "requires the pinned Lean toolchain"]
fn lean_smoothing_matches_next_event_updates() -> Result<()> {
    let out = std::process::Command::new("lean")
        .current_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("proofs"))
        .args(["--run", "Smoothing.lean"])
        .output()?;
    ensure!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let rows = std::str::from_utf8(&out.stdout)?;
    assert_eq!(rows.lines().count(), 6);
    for line in rows.lines() {
        let fields = line
            .split_ascii_whitespace()
            .map(str::parse::<u32>)
            .collect::<Result<Vec<_>, _>>()?;
        let width = fields[0] as usize;
        let (total, d, strength) = (fields[1], fields[2], fields[3]);
        let (counts, rest) = fields[4..].split_at(width);
        let (prior, rest) = rest.split_at(width);
        let (numerators, denominator) = rest.split_at(width);
        assert_eq!(denominator.len(), 1);
        let mut p: Vec<_> = prior.iter().map(|&v| f64::from(v) / f64::from(d)).collect();
        for x in &mut p {
            *x *= f64::from(strength);
        }
        assert_eq!(
            normalize(&mut p, counts.iter().copied().enumerate(), strength),
            total
        );
        for (&prob, &num) in p.iter().zip(numerators) {
            assert!((prob - f64::from(num) / f64::from(denominator[0])).abs() <= f64::EPSILON);
        }
    }
    Ok(())
}
