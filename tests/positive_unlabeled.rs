use anyhow::Result;
use tabrivet::pu::{
    Source::{self, Population, Positive},
    Sums,
};

fn risk(batch: &[(f64, Source)], prior: f64) -> Result<tabrivet::pu::Risk> {
    let mut sums = Sums::default();
    for &(z, source) in batch {
        sums.push(z, source)?;
    }
    sums.finish(prior)
}

#[test]
fn one_clip_per_logical_batch() -> Result<()> {
    let data = [
        (2., Positive),
        (-1., Population),
        (-3., Population),
        (4., Positive),
        (2., Population),
        (4., Population),
    ];
    let joint = risk(&data, 0.5)?;
    assert_eq!((joint.positives, joint.population), (2, 4));
    assert!(!joint.clipped);
    assert!((joint.loss - 0.126731745).abs() < 1e-9);
    // Only in this constructed mixture do the two known positives exactly
    // describe the positive part of the population sample.
    let nll = |margin: f64| -(1. / (1. + (-margin).exp())).ln();
    let supervised = [1., 3., 2., 4.].map(nll).iter().sum::<f64>() / 4.;
    let all_negative = [1., 3., -2., -4.].map(nll).iter().sum::<f64>() / 4.;
    let naive = 0.5 * all_negative + 0.25 * (nll(2.) + nll(4.));
    assert!((supervised - joint.loss).abs() < 1e-14);
    assert!((naive - 0.849635357).abs() < 1e-9);
    let a = risk(&data[..3], 0.5)?;
    let b = risk(&data[3..], 0.5)?;
    assert!(a.clipped && !b.clipped && a.correction < 0.);
    assert!(((a.loss + b.loss) / 2. - 0.568001488).abs() < 1e-9);
    for lengths in [[1, 3, 2], [0, 2, 4], [5, 1, 0]] {
        let mut total = Sums::default();
        let mut start = 0;
        for n in lengths {
            let mut sums = Sums::default();
            for &(z, src) in &data[start..start + n] {
                sums.push(z, src)?;
            }
            total.merge(sums)?;
            start += n;
        }
        let pooled = total.finish(0.5)?;
        assert!((pooled.loss - joint.loss).abs() < 1e-14);
        assert!((pooled.correction - joint.correction).abs() < 1e-14);
        for &(z, src) in &data {
            assert_eq!(pooled.gradient(z, src)?, joint.gradient(z, src)?);
        }
    }
    Ok(())
}

#[test]
fn finite_differences_and_kink() -> Result<()> {
    for z in [-4., 4.] {
        let mut data = [
            (1., Positive),
            (2., Positive),
            (z, Population),
            (z + 1., Population),
            (z - 1., Population),
        ];
        let pooled = risk(&data, 0.3)?;
        assert_eq!(pooled.clipped, z < 0.);
        for i in 0..data.len() {
            let (value, source) = data[i];
            data[i].0 = value + 1e-5;
            let plus = risk(&data, 0.3)?.loss;
            data[i].0 = value - 1e-5;
            let minus = risk(&data, 0.3)?.loss;
            data[i].0 = value;
            assert!(((plus - minus) / 2e-5 - pooled.gradient(value, source)?).abs() < 1e-9);
        }
    }
    let zero = risk(
        &[(0., Positive), (0., Population), (-1000., Population)],
        0.5,
    )?;
    assert_eq!(zero.correction, 0.);
    assert!(!zero.clipped);
    assert_eq!(zero.gradient(0., Population)?, 0.);
    assert_eq!(zero.gradient(0., Positive)?, -0.25);
    for z in [-1000., 1000.] {
        let result = risk(&[(z, Positive), (-z, Population)], 0.5)?;
        assert!(
            result.loss.is_finite()
                && result.gradient(z, Positive)?.is_finite()
                && result.gradient(-z, Population)?.is_finite()
        );
    }
    Ok(())
}

#[test]
fn invalid_sources_logits_and_priors() -> Result<()> {
    let batch = [(1., Positive), (2., Population)];
    for prior in [-1., 0., 1., 2., f64::NAN, f64::INFINITY] {
        assert!(risk(&batch, prior).is_err());
    }
    for subset in [&batch[..0], &batch[..1], &batch[1..]] {
        assert!(risk(subset, 0.5).is_err());
    }
    let result = risk(&batch, 0.5)?;
    for z in [f64::NAN, f64::NEG_INFINITY, f64::INFINITY] {
        assert!(Sums::default().push(z, Population).is_err());
        assert!(result.gradient(z, Positive).is_err());
    }
    Ok(())
}
