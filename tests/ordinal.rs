use anyhow::Result;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use tabrivet::ordinal::{Decoder, Forecast, Scale, Weighting};

fn scale(levels: &[f64]) -> Scale {
    Scale {
        exceedance_columns: (1..levels.len()).map(|i| format!("p{i}")).collect(),
        levels: levels.to_vec(),
        weighting: Weighting::Gaps,
    }
}

fn bind(s: &Scale) -> Result<Decoder<'_>> {
    s.bind(
        &s.exceedance_columns
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>(),
    )
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 2e-12, "{a} vs {b}");
}

fn check_distribution(f: &Forecast<'_>, s: &Scale) {
    assert!(f.masses.iter().all(|p| (0.0..=1.).contains(p)));
    assert!(f.tails.windows(2).all(|p| p[0] >= p[1]));
    close(f.masses.iter().sum(), 1.);
    assert_eq!(f.masses.len(), s.levels.len());
    close(
        f.mean,
        f.masses.iter().zip(&s.levels).map(|(p, v)| p * v).sum(),
    );
    let projected = bind(s).unwrap().decode(&f.tails).unwrap();
    assert_eq!(projected.tails, f.tails);
    if s.weighting == Weighting::Gaps {
        close(
            f.mean,
            s.levels[0]
                + s.levels
                    .windows(2)
                    .zip(f.raw)
                    .map(|(v, p)| (v[1] - v[0]) * p)
                    .sum::<f64>(),
        );
    }
}

#[test]
fn crossing_tails_on_unequally_spaced_levels() -> Result<()> {
    let mut s = scale(&[0., 1., 3., 7.]);
    let p = [0.9, 0.2, 0.8];
    for (weighting, tail, mean) in [(Weighting::Gaps, 0.6, 4.5), (Weighting::Equal, 0.5, 3.9)] {
        s.weighting = weighting;
        let f = bind(&s)?.decode(&p)?;
        check_distribution(&f, &s);
        assert_eq!(f.raw, p);
        close(f.raw[1] - f.raw[2], -0.6);
        close(f.raw[0] + 2. * f.raw[1] + 4. * f.raw[2], 4.5);
        close(f.tails[0], 0.9);
        close(f.tails[1], tail);
        close(f.tails[2], tail);
        for (&mass, expected) in f.masses.iter().zip([0.1, 0.9 - tail, 0., tail]) {
            close(mass, expected);
        }
        close(f.mean, mean);
    }
    Ok(())
}

#[test]
fn validate_scale_headers_and_missing_or_invalid_observations() -> Result<()> {
    let max = f64::MAX;
    for levels in [
        vec![],
        vec![1.],
        vec![0., 0.],
        vec![2., 1.],
        vec![0., f64::NAN],
        vec![0., f64::INFINITY],
        vec![-max, max],
        vec![-max, 0., max],
    ] {
        assert!(bind(&scale(&levels)).is_err());
    }
    let mut s = scale(&[-2., 1., 4.]);
    for wrong in [
        &["p2", "p1"][..],
        &["p1"],
        &["p1", "p2", "p3"],
        &["p1", "other"],
    ] {
        assert!(s.bind(wrong).is_err());
    }
    let d = bind(&s)?;
    for p in [f64::NEG_INFINITY, -0.001, 1.001, f64::NAN, f64::INFINITY] {
        assert!(d.decode(&[0., p]).is_err());
    }
    for wrong in [&[][..], &[0.], &[0., 1., 1.]] {
        assert!(d.decode(wrong).is_err());
        assert!(d.decode_batch(&[&[0., 1.], wrong]).is_err());
    }
    for bad in ["p1", "", "  ", "trailing ", "a\nb"] {
        s.exceedance_columns[1] = bad.into();
        assert!(bind(&s).is_err());
    }
    s.exceedance_columns.pop();
    assert!(bind(&s).is_err());
    Ok(())
}

#[test]
fn endpoints_and_extreme_gaps_keep_finite_probabilities_and_means() -> Result<()> {
    let one = scale(&[-5., 3.]);
    let d = bind(&one)?;
    for p in [0., 0.75, 1.] {
        let f = d.decode(&[p])?.mean;
        close(f, -5. + 8. * p);
    }
    let tiny = f64::from_bits(1);
    for width in [tiny, 0.5, f64::MAX / 2.] {
        let s = scale(&[-width, 0., width]);
        let d = bind(&s)?;
        let f = d.decode(&[0.25, 0.75])?;
        assert_eq!(f.tails, [0.5, 0.5]);
        assert_eq!(f.mean, 0.);
        for p in [[1., 1.], [1., 0.], [0., 0.]] {
            let f = d.decode(&p)?;
            assert_eq!(f.tails, p);
            assert_eq!(f.mean, (p[0] + p[1] - 1.) * width);
        }
    }
    let s = scale(&[0., tiny, 3. * tiny]);
    let f = bind(&s)?.decode(&[0., 1.])?;
    close(f.tails[0], 2. / 3.);
    assert_eq!(f.mean, 2. * tiny);
    Ok(())
}

fn loss(a: &[f64], b: &[f64], w: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .zip(w)
        .map(|((x, y), w)| (x - y).powi(2) * w)
        .sum()
}

// Enumerate every contiguous partition independently of the decoder.
// Each block's unconstrained optimum is its weighted average.
fn minimum_loss(p: &[f64], w: &[f64]) -> f64 {
    let mut best = f64::INFINITY;
    for mask in 0..(1 << (p.len() - 1)) {
        let mut fitted = vec![0.; p.len()];
        let mut start = 0;
        for end in 1..=p.len() {
            if end == p.len() || mask & (1 << (end - 1)) != 0 {
                let weight = w[start..end].iter().sum::<f64>();
                let sum = (start..end).map(|i| w[i] * p[i]).sum::<f64>();
                fitted[start..end].fill(sum / weight);
                start = end;
            }
        }
        if fitted.windows(2).all(|pair| pair[0] >= pair[1]) {
            best = best.min(loss(p, &fitted, w));
        }
    }
    best
}

#[test]
fn compare_with_all_partitions_and_all_outcomes() -> Result<()> {
    let mut crossed = 0;
    let mut comparisons = 0;
    for levels in [
        [0., 1., 2., 3., 4.],
        [-3., -2., 0., 4., 12.],
        [10., 14., 15., 31., 33.],
    ] {
        let s = scale(&levels);
        let d = bind(&s)?;
        let w: Vec<_> = levels.windows(2).map(|a| a[1] - a[0]).collect();
        for code in 0..625u32 {
            let p: [f64; 4] =
                std::array::from_fn(|i| f64::from(code / 5_u32.pow(i as u32) % 5) / 4.);
            let f = d.decode(&p)?;
            check_distribution(&f, &s);
            assert_eq!(
                p != f.tails.as_slice(),
                p.windows(2).any(|pair| pair[0] < pair[1])
            );
            crossed += usize::from(p != f.tails.as_slice());
            close(loss(&p, &f.tails, &w), minimum_loss(&p, &w));
            for y in 0..5 {
                let actual: [f64; 4] = std::array::from_fn(|i| f64::from(i < y));
                assert!(loss(&f.tails, &actual, &w) <= loss(&p, &actual, &w) + 1e-12);
                comparisons += 1;
            }
        }
    }
    assert_eq!((crossed, comparisons), (1665, 9375));
    Ok(())
}

#[test]
fn larger_batches_are_independent_of_order_neighbors_and_chunk_size() -> Result<()> {
    let mut rng = ChaCha8Rng::seed_from_u64(34);
    for width in [4, 16, 64, 257] {
        let levels: Vec<_> = (0..=width)
            .map(|i| (i as f64 / width as f64).powi(3))
            .collect();
        let rows: Vec<Vec<_>> = (0..65)
            .map(|_| (0..width).map(|_| rng.random::<f64>()).collect())
            .collect();
        let mut s = scale(&levels);
        for weighting in [Weighting::Equal, Weighting::Gaps] {
            s.weighting = weighting;
            let json = serde_json::to_string(&s)?;
            assert!(json.contains("exceedance_columns"));
            let restored: Scale = serde_json::from_str(&json)?;
            assert_eq!(restored, s);
            let d = bind(&restored)?;
            let matrix: Vec<_> = rows.iter().map(Vec::as_slice).collect();
            let single = bind(&s)?.decode(matrix[0])?;
            let all = d.decode_batch(&matrix)?;
            assert_eq!(all[0], single);
            for f in &all {
                check_distribution(f, &s);
            }
            for (i, part) in matrix.chunks(7).enumerate() {
                assert_eq!(d.decode_batch(part)?, all[i * 7..i * 7 + part.len()]);
            }
            let mut rev: Vec<_> = matrix.iter().rev().copied().collect();
            rev.push(matrix[3]);
            let mut permuted = d.decode_batch(&rev)?;
            assert_eq!(permuted.pop().unwrap(), all[3]);
            permuted.reverse();
            assert_eq!(permuted, all);
            let mut sorted = rows[1].clone();
            sorted.sort_by(|a, b| b.total_cmp(a));
            assert_eq!(d.decode(&sorted)?.tails, sorted);
        }
    }
    Ok(())
}

#[cfg(all(feature = "train", not(feature = "torch")))]
#[test]
fn bind_exported_probabilities_after_reloading_the_model_and_scale() -> Result<()> {
    use std::fs;
    use tabrivet::data::multi_binary::{self, Predictor, Recipe};
    let tmp = tempfile::tempdir()?;
    let dir = tmp.path();
    let yaml = dir.join("thresholds.yaml");
    fs::write(
        &yaml,
        "version: 1
data: {train: fit.csv, validation: select.csv}
schema: {task: binary, target: gt1, features: [x]}
targets: [{name: gt0}, {name: gt1}, {name: gt3}]
model: {width: 8}
training: {epochs: 2, batch_size: 2}
",
    )?;
    fs::write(
        dir.join("fit.csv"),
        "x,gt0,gt1,gt3\n0,0,0,0\n1,1,0,0\n2,1,1,0\n3,1,1,1\n",
    )?;
    fs::write(dir.join("select.csv"), "x,gt0,gt1,gt3\n4,1,1,1\n-1,0,0,0\n")?;
    let recipe = Recipe::load(&yaml)?;
    let model = dir.join("selected.safetensors");
    multi_binary::train(&recipe, &model)?;
    let spec = Scale {
        exceedance_columns: vec!["p_gt0".into(), "p_gt1".into(), "p_gt3".into()],
        levels: vec![0., 1., 3., 7.],
        weighting: Weighting::Gaps,
    };
    let sidecar = dir.join("scale.json");
    fs::write(&sidecar, serde_json::to_vec(&spec)?)?;
    let predict = |input: &str, batch, name: &str| -> Result<Vec<Vec<f64>>> {
        let features = dir.join("features.csv");
        fs::write(&features, input)?;
        let output = dir.join(name);
        Predictor::load(&model)?.predict_csv(&features, &output, batch)?;
        let scale: Scale = serde_json::from_slice(&fs::read(&sidecar)?)?;
        assert_eq!(scale, spec);
        let mut csv = csv::Reader::from_path(output)?;
        let decoder = scale.bind(&csv.headers()?.iter().collect::<Vec<_>>())?;
        let mut result = Vec::new();
        for record in csv.records() {
            let row = record?
                .iter()
                .map(str::parse)
                .collect::<Result<Vec<f64>, _>>()?;
            let f = decoder.decode(&row)?;
            check_distribution(&f, &scale);
            result.push(f.masses);
        }
        Ok(result)
    };
    let one = predict("x\n1.25\n", 1, "one.csv")?;
    let batch = predict("x\n2\n1.25\n3\n", 3, "batch.csv")?;
    assert_eq!(batch.len(), 3);
    assert_eq!(one, batch[1..2]);
    Ok(())
}
