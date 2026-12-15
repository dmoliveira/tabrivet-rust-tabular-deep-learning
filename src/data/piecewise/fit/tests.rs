use super::*;
use crate::Task;

fn fitter(bins: usize) -> Fitter {
    let mut schema = Schema::new(
        Task::Regression,
        "y",
        vec!["z".into(), "x".into(), "a".into()],
    );
    schema.piecewise_bins = [("a".into(), 7), ("z".into(), bins)].into();
    Fitter::new(&schema)
}

fn reference(mut xs: Vec<f32>, bins: usize) -> Vec<f64> {
    xs.retain(|x| !x.is_nan());
    xs.sort_by(f32::total_cmp);
    let mut edges = Vec::new();
    for j in 0..=bins {
        let n = (xs.len() - 1) * j;
        let a = f64::from(xs[n / bins]);
        let b = f64::from(xs[n.div_ceil(bins)]);
        let t = (n % bins) as f64 / bins as f64;
        edges.push(if a == b { a } else { (1. - t) * a + t * b });
    }
    edges.dedup();
    edges
}

#[test]
fn resident_knots_pool_ties_and_preserve_schema_order() -> Result<()> {
    let mut fit = fitter(9);
    let xs = [
        f32::MAX,
        -0.,
        f32::NAN,
        0.,
        f32::MIN,
        -0.,
        f32::from_bits(1),
    ];
    for x in xs {
        fit.push(&[x, 42., f32::MAX])?;
    }
    let (columns, bytes) = fit.finish(|_| anyhow::bail!("unexpected spill"))?;
    assert_eq!(bytes, 0);
    assert_eq!(
        columns.iter().map(|c| c.feature).collect::<Vec<_>>(),
        [0, 2]
    );
    assert_eq!(columns[0].edges, reference(xs.to_vec(), 9));
    assert!(columns[0].edges.iter().any(|x| x.to_bits() == 0));
    assert_eq!(columns[1].edges, [f64::from(f32::MAX)]);
    Ok(())
}

#[test]
fn spilled_columns_match_full_sort_and_report_each_read_block() -> Result<()> {
    let mut fit = fitter(64);
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for i in 0..LIMIT + 4 {
        let x = f32::from_bits((i as u32).wrapping_mul(0x9e3779b9));
        let x = if x.is_finite() { x } else { -0. };
        let y = if i < 3 {
            f32::NAN
        } else {
            f32::from_bits((-2f32).to_bits() + (i % 127) as u32)
        };
        fit.push(&[x, 0., y])?;
        xs.push(x);
        ys.push(y);
    }
    let mut blocks = Vec::new();
    let mut last = 0;
    let (columns, bytes) = fit.finish(|read| {
        blocks.push(read - last);
        last = read;
        Ok(())
    })?;
    assert_eq!(bytes, 4 * (2 * LIMIT as u64 + 5));
    assert_eq!(
        blocks,
        [[LIMIT as u64, 4].repeat(4), [LIMIT as u64, 1].repeat(4)].concat()
    );
    assert_eq!(columns[0].edges, reference(xs, 64));
    assert_eq!(columns[1].edges, reference(ys, 7));
    Ok(())
}

#[test]
fn missing_column_and_interrupted_second_pass_fail() -> Result<()> {
    let mut missing = fitter(2);
    missing.push(&[1., 0., f32::NAN])?;
    assert!(
        missing
            .finish(|_| Ok(()))
            .err()
            .unwrap()
            .to_string()
            .contains("no observations")
    );

    let mut fit = fitter(2);
    for _ in 0..=LIMIT {
        fit.push(&[1., 0., -0.])?;
    }
    let err = fit
        .finish(|read| {
            ensure!(read <= LIMIT as u64 + 1, "interrupted");
            Ok(())
        })
        .err()
        .unwrap();
    assert_eq!(err.to_string(), "interrupted");
    Ok(())
}
