use super::*;
use proptest::prelude::*;

// Start with a dense table. Compute the weight of each complete column
// independently, then dot every pair before removing the diagonal.
fn dense(rows: &[[u8; 7]], p: Bm25Params) -> Vec<Vec<(u32, f32)>> {
    let count = |x: u8| f64::from(x) / 4.;
    let mean = rows.iter().flatten().copied().map(count).sum::<f64>() / 7.;
    let columns: [Vec<_>; 7] = std::array::from_fn(|i| {
        let length = rows.iter().map(|r| count(r[i])).sum::<f64>();
        rows.iter()
            .map(|r| {
                if r[i] == 0 {
                    return 0.;
                }
                let d = r.iter().filter(|&&x| x != 0).count();
                let tf = count(r[i]);
                tf * (p.k1 + 1.) / (tf + p.k1 * (1. - p.b + p.b * length / mean))
                    * (7.0_f64 / (1 + d) as f64).ln()
            })
            .collect()
    });
    columns
        .iter()
        .enumerate()
        .map(|(i, left)| {
            columns
                .iter()
                .enumerate()
                .filter_map(|(j, right)| {
                    let dot = left.iter().zip(right).map(|(x, y)| x * y).sum::<f64>() as f32;
                    (i != j && dot > 0.).then_some((j as u32, dot))
                })
                .collect()
        })
        .collect()
}

proptest! {
    #[test]
    fn matches_dense_weighted_dots_and_trimming(
        cells in prop::collection::vec(0u8..13, 14 * 7),
        k in 1..=8usize, k1 in 0..=30u8, b in 0..=8u8,
    ) {
        let p = Bm25Params { k1: f64::from(k1) / 5., b: f64::from(b) / 8. };
        let rows: Vec<_> = cells.as_chunks::<7>().0.iter()
            .map(|r| r.map(|x| x.saturating_sub(6))).collect();
        let x = CsrMatrix::from_sorted_rows(7, rows.iter().map(|r|
            r.iter().map(|&v| f32::from(v) / 4.).enumerate()
        )).unwrap();
        let full = x.bm25_neighbors(7, p, 1024).unwrap();
        for (i, expected) in dense(&rows, p).iter().enumerate() {
            prop_assert_eq!(full.row(i).unwrap(), expected);
        }
        let trimmed = full.top_k(k, 1024).unwrap();
        let bytes = trimmed.summary().sparse_bytes;
        prop_assert_eq!(x.bm25_neighbors(k, p, bytes).unwrap(), trimmed);
        prop_assert!(x.bm25_neighbors(k, p, bytes - 1).is_err());
    }
}

#[test]
fn length_includes_empty_products_and_singleton_shoppers() -> Result<()> {
    let h =
        CsrMatrix::from_sorted_rows(5, [vec![], vec![(0, 0.5), (1, 1.)], vec![(1, 3.5)], vec![]])?;
    // Mean length 1. Only the first buyer connects 0 and 1, but both
    // contribute to the 4.5 units of demand for product 1.
    let g = h.bm25_neighbors(2, Bm25Params::default(), 128)?;
    let expected = (5.0_f64 / 3.).ln().powi(2) * (1.1 / 1.25) * (2.2 / 5.35);
    assert_eq!(g.row(0)?, [(1, expected as f32)]);
    assert_eq!(g.row(1)?, [(0, expected as f32)]);
    assert!(g.row_lengths().eq([1, 1, 0, 0, 0]));
    Ok(())
}

#[test]
fn broad_buyers_zero_and_negative_idf_and_off_diagonal_ties() -> Result<()> {
    let p = Bm25Params { k1: 0., b: 1. };
    let zero = CsrMatrix::from_sorted_rows(3, [[(0, 3.), (2, 1.)]])?;
    assert_eq!(zero.bm25_neighbors(2, p, 128)?.summary().nonzero, 0);
    let all = CsrMatrix::from_sorted_rows(3, [[(0, 8.), (1, 1.), (2, 0.5)]])?;
    let g = all.bm25_neighbors(1, p, 128)?;
    let v = (3.0_f64 / 4.).ln().powi(2) as f32;
    assert_eq!(g.row(0)?, [(1, v)]);
    assert_eq!(g.row(1)?, [(0, v)]);
    assert_eq!(g.row(2)?, [(0, v)]);
    Ok(())
}

#[test]
fn multiply_by_idf_after_saturation_at_a_float32_boundary() -> Result<()> {
    let p = Bm25Params {
        k1: 1.280968422718895,
        b: 0.,
    };
    let h = CsrMatrix::from_sorted_rows(4, [[(0, 2.), (1, 2.)]])?;
    let w = 2. * (p.k1 + 1.) / (2. + p.k1) * (4.0_f64.ln() - 3.0_f64.ln());
    assert_eq!(h.bm25_neighbors(1, p, 128)?.get(0, 1)?, (w * w) as f32);
    Ok(())
}

#[test]
fn extremes_reject_overflow_but_omit_zero_after_rounding() -> Result<()> {
    let p = Bm25Params {
        k1: f64::MAX,
        b: 0.,
    };
    let x = CsrMatrix::from_sorted_rows(4, [[(0, f32::MAX), (2, 1.)]])?;
    let expected = (f64::from(f32::MAX) * (4.0_f64 / 3.).ln().powi(2)) as f32;
    // The unused self-dot exceeds f32::MAX.
    assert_eq!(x.bm25_neighbors(1, p, 128)?.row(0)?, [(2, expected)]);
    let huge = CsrMatrix::from_sorted_rows(4, [[(0, f32::MAX), (1, f32::MAX)]])?;
    assert!(huge.bm25_neighbors(1, p, 128).is_err());
    let tiny = CsrMatrix::from_sorted_rows(4, [[(0, f32::from_bits(1)), (1, 1.)]])?;
    assert_eq!(tiny.bm25_neighbors(1, p, 128)?.summary().nonzero, 0);
    Ok(())
}

#[test]
fn validate_counts_and_parameters_even_on_degenerate_graphs() -> Result<()> {
    let empty = CsrMatrix::from_triplets(2, 3, [])?;
    let p = Bm25Params::default();
    let bytes = 4 * size_of::<usize>();
    assert_eq!(empty.bm25_neighbors(65_536, p, bytes)?.shape(), (3, 3));
    assert!(empty.bm25_neighbors(1, p, bytes - 1).is_err());
    for k in [0, 65_537] {
        assert!(empty.bm25_neighbors(k, p, bytes).is_err());
    }
    for k1 in [-1., f64::INFINITY, f64::NAN] {
        assert!(
            empty
                .bm25_neighbors(1, Bm25Params { k1, ..p }, bytes)
                .is_err()
        );
    }
    for b in [-0.1, 1.1, f64::NAN] {
        assert!(
            empty
                .bm25_neighbors(1, Bm25Params { b, ..p }, bytes)
                .is_err()
        );
    }
    let signed = CsrMatrix::from_sorted_rows(1, [[(0, -1.)]])?;
    assert!(signed.bm25_neighbors(1, p, 64).is_err());
    assert!(
        signed
            .bm25_neighbors(1, Bm25Params { k1: 0., ..p }, 64)
            .is_err()
    );
    let wide = CsrMatrix::from_triplets(1, i32::MAX as usize, [(0, 1, 1.)])?;
    assert!(wide.bm25_neighbors(1, p, 1024).is_err());
    Ok(())
}
