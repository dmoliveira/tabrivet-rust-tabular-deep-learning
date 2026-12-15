use super::super::Architecture::{Logistic, Relu};
use super::*;

#[test]
fn subtracting_a_rounded_away_term_changes_the_logit() -> Result<()> {
    let shape = Shape {
        features: 3,
        classes: 2,
        architecture: Logistic,
    };
    let model = Classifier::from_parameters(shape, vec![1., 0., 1., 0., 1., 0., 0., 0.])?;
    let big = (1_u64 << 54) as f32;
    let row = [(0, big), (1, 1.), (2, -big)];
    let (mut full, mut masked) = ([0.; 2], [0.; 2]);
    model.project(row.into_iter(), &mut full)?;
    model.project([row[0], row[2]].into_iter(), &mut masked)?;
    assert_eq!(full[0] - 1., -1.);
    assert_eq!(masked[0], 0.);

    let x = CsrMatrix::from_triplets(1, 3, row.map(|(j, v)| (0, j as usize, v)))?;
    let mut middle = None;
    model.ablate_row(&x, 0, 0, shape.ablation_cost(3)?, |e| {
        if e.feature == 1 {
            middle = Some((e.baseline, e.masked, e.difference));
        }
        Ok(())
    })?;
    assert_eq!(middle, Some((0.5, 0.5, 0.)));
    Ok(())
}

#[test]
#[ignore = "requires the pinned Lean toolchain"]
fn lean_ablation_matches_rust() -> Result<()> {
    let out = std::process::Command::new("lean")
        .current_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("proofs"))
        .args(["--run", "Ablation.lean"])
        .output()?;
    ensure!(out.status.success(), "{out:?}");
    let text = std::str::from_utf8(&out.stdout)?;
    assert_eq!(text.lines().count(), 5);
    for line in text.lines() {
        let v = line
            .split_ascii_whitespace()
            .map(str::parse::<i64>)
            .collect::<Result<Vec<_>, _>>()?;
        let [hidden, classes, work, k] =
            [v[0], v[1], v[2], v[3]].map(|n| usize::try_from(n).unwrap());
        let architecture = if hidden == 0 {
            Logistic
        } else {
            Relu { hidden }
        };
        let shape = Shape {
            features: 5,
            classes,
            architecture,
        };
        let cost = shape.ablation_cost(k)?;
        assert_eq!(cost.work, work);

        // Row zero is the baseline; row i+1 is Lean's deletion of entry i.
        let (pairs, tail) = v[4..].as_chunks::<2>();
        assert!(tail.is_empty());
        let mut pairs = pairs.iter();
        let mut entries = Vec::new();
        for r in 0..=k {
            for _ in 0..(if r == 0 { k } else { k - 1 }) {
                let p = pairs.next().unwrap();
                let value = p[1] as f32;
                assert_eq!(value as i64, p[1]);
                entries.push((r, usize::try_from(p[0])?, value));
            }
        }
        assert!(pairs.next().is_none());
        let x = CsrMatrix::from_triplets(k + 1, shape.features, entries)?;
        let row = x.row(0)?;
        assert_eq!(row.len(), k);
        let mut weights = vec![0.; shape.parameter_count()?];
        let d = shape.embedding_width();
        for j in 0..shape.features {
            weights[j * d] = 1.;
            if hidden != 0 {
                weights[j * d + 1] = -1.;
            }
        }
        if hidden != 0 {
            let head = (shape.features + 1) * d;
            weights[head] = 1.;
            weights[head + classes + 1] = 1.;
        }
        let model = Classifier::from_parameters(shape, weights)?;
        let expected = model.predict_proba(&x, 1024)?;
        for class in 0..classes {
            let p = expected.row(0)?[class];
            let mut i = 0;
            let baseline = model.ablate_row(&x, 0, class, cost, |e| {
                let q = expected.row(i + 1)?[class];
                assert_eq!((e.feature, e.class), (row[i].0 as usize, class));
                assert_eq!(e.baseline.to_bits(), p.to_bits());
                assert_eq!(e.masked.to_bits(), q.to_bits());
                assert_eq!(e.difference.to_bits(), (p - q).to_bits());
                i += 1;
                Ok(())
            })?;
            assert_eq!(i, k);
            assert_eq!(baseline.to_bits(), p.to_bits());
        }
    }
    Ok(())
}
