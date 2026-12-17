use super::*;
use crate::ranking::SparseCosineIndex;
use proptest::prelude::*;

#[test]
fn preserve_rounding_order_cancellation_and_subnormals() -> Result<()> {
    let tiny = f32::from_bits(1);
    let eps = f32::EPSILON;
    let big = 16_777_216.;
    let items = CsrMatrix::from_sorted_rows(
        5,
        [
            vec![(1, big), (3, -1.)],
            vec![(1, 1.), (3, 1.)],
            vec![(1, -big), (3, -3.)],
            vec![(3, 1. - eps)],
            vec![(0, -tiny), (4, tiny)],
            vec![(2, 2.)],
            vec![],
        ],
    )?;
    let mut s = items.product_session(40)?;
    // The middle 1 is lost in f32. Column 3 cancels and then revives.
    assert_eq!(s.row(&[(0, 1.), (1, 1.), (2, 1.)])?, [(3, -3.)]);
    // A fused multiply-add would leave a negative residual in column 3.
    assert_eq!(s.row(&[(0, 1.), (3, 1. + eps)])?, [(1, big)]);
    assert!(s.normalized_row(&[(4, 0.5)])?.is_empty());
    assert_eq!(
        s.row(&[(4, 1.), (5, -1.)])?,
        [(0, -tiny), (2, -2.), (4, tiny)]
    );
    assert_eq!(s.normalized_row(&[(4, 1.), (5, -1.)])?, [(2, -1.)]);
    let a = std::f32::consts::FRAC_1_SQRT_2;
    assert_eq!(s.normalized_row(&[(4, 1.)])?, [(0, -a), (4, a)]);
    assert!(s.normalized_row(&[(6, -1.)])?.is_empty());
    assert!(s.row(&[])?.is_empty());
    Ok(())
}

#[test]
fn exact_budget_and_reuse_after_bad_weights_ids_and_overflow() -> Result<()> {
    let items = CsrMatrix::from_sorted_rows(
        3,
        [
            vec![(0, 1.), (1, 2.), (2, f32::MAX)],
            vec![(2, f32::MAX)],
            vec![(0, -1.)],
        ],
    )?;
    assert_eq!(items.product_session_bytes()?, 24);
    assert!(items.product_session(23).is_err());
    let mut s = items.product_session(24)?;
    for bad in [
        vec![(0, 1.), (3, 1.)],
        vec![(0, 1.), (0, 1.)],
        vec![(1, 1.), (0, 1.)],
        vec![(0, f32::NAN)],
        vec![(2, f32::NEG_INFINITY)],
        vec![(1, 0.)],
        vec![(2, -0.)],
        vec![(0, 2.)],
        vec![(0, 1.), (1, 1.)],
    ] {
        assert_eq!(s.row(&[(0, 1.)])?, items.row(0)?);
        assert!(s.normalized_row(&bad).is_err());
        assert_eq!(s.row(&[(2, 2.)])?, [(0, -2.)]);
        assert!(s.row(&bad).is_err());
        assert_eq!(s.normalized_row(&[(0, 1.), (1, -1.), (2, 1.)])?, [(1, 1.)]);
        assert_eq!(s.buffer_bytes(), 24);
    }
    let wide = CsrMatrix::from_triplets(1, i32::MAX as usize, [])?;
    assert!(wide.product_session(1 << 20).is_err());
    Ok(())
}

#[test]
fn use_original_rows_even_when_the_index_holds_only_codes() -> Result<()> {
    let items = CsrMatrix::from_sorted_rows(
        2,
        [
            vec![(0, 1.), (1, 0.001)],
            vec![(0, -1.)],
            vec![(1, 1.)],
            vec![(1, -1.)],
        ],
    )?;
    let packed = SparseCosineIndex::quantized(&items)?;
    assert!(packed.float_items().is_none());
    let original = items.csr_parts().1.as_ptr();
    let full = SparseCosineIndex::new(items)?;
    let products = full.float_items().unwrap();
    assert_eq!(products.csr_parts().1.as_ptr(), original);
    let mut project = products.product_session(16)?;
    // The only remaining feature would have vanished in the packed catalog.
    let q = project.normalized_row(&[(0, 1.), (1, 1.)])?;
    assert_eq!(q, [(1, 1.)]);
    for index in [&full, &packed] {
        let mut search = index.session(2, 256)?;
        assert_eq!(search.search_within(q, &[2, 3])?, [(2, 1.), (3, -1.)]);
    }
    Ok(())
}

fn bits(row: &[Cell]) -> Vec<(u32, u32)> {
    row.iter().map(|&(i, x)| (i, x.to_bits())).collect()
}

proptest! {
    #[test]
    fn both_products_match_batch_and_column_oracle(
        left in prop::collection::vec(-7i8..=7, 35),
        right in prop::collection::vec(-7i8..=7, 55),
        order in prop::collection::vec(0usize..7, 1..20),
    ) {
        let matrix = |v: &[i8], n| CsrMatrix::from_sorted_rows(n, v.chunks_exact(n).map(|r| {
            r.iter().enumerate().map(|(i, &x)| (i, f32::from(x) / 3.))
        })).unwrap();
        let lhs = matrix(&left, 5);
        let rhs = matrix(&right, 11);
        let batch = lhs.mul_sparse(&rhs, 1024).unwrap();
        let mut unit = batch.clone();
        unit.normalize_rows();
        let mut s = rhs.product_session(88).unwrap();
        for i in order {
            let input = lhs.row(i).unwrap();
            let mut reference = Vec::new();
            for j in 0..11 {
                let mut sum = 0f32;
                for k in 0..5 {
                    let x = f64::from(left[i * 5 + k] as f32 / 3.);
                    let y = f64::from(right[k * 11 + j] as f32 / 3.);
                    sum += (x * y) as f32;
                }
                if sum != 0. {
                    reference.push((j as u32, sum));
                }
            }
            prop_assert_eq!(bits(s.row(input).unwrap()), bits(&reference));
            prop_assert_eq!(bits(batch.row(i).unwrap()), bits(&reference));
            let length = reference.iter().fold(0., |a, &(_, x)| a + f64::from(x) * f64::from(x)).sqrt();
            for (_, x) in &mut reference {
                *x = (f64::from(*x) / length) as f32;
            }
            prop_assert_eq!(bits(s.normalized_row(input).unwrap()), bits(&reference));
            prop_assert_eq!(bits(unit.row(i).unwrap()), bits(&reference));
            prop_assert_eq!(s.buffer_bytes(), 88);
        }
    }
}
