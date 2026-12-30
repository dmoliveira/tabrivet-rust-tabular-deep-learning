use anyhow::Result;
use tabrivet::{
    features::{CsrCountWeight, CsrFrequencyFilter},
    matrix::CsrMatrix,
};

fn training() -> Result<CsrMatrix> {
    CsrMatrix::from_csr_parts(
        6,
        vec![0, 3, 6, 9, 9],
        vec![
            (0, 1.),
            (2, 9.),
            (4, 1.),
            (0, 4.),
            (2, 1.),
            (3, 1.),
            (0, 1.),
            (1, 2.),
            (3, 8.),
        ],
    )
}

fn queries() -> Result<CsrMatrix> {
    CsrMatrix::from_csr_parts(
        6,
        vec![0, 4, 5, 6],
        vec![(0, 4.), (2, 1.), (3, 9.), (5, 1.), (3, 1.), (5, 1.)],
    )
}

#[test]
fn fit_uses_only_training_frequencies_and_keeps_empty_rows() -> Result<()> {
    let train = training()?;
    let budget = CsrFrequencyFilter::fit_bytes(train.csr_parts().1.len(), 2)?;
    let filter = CsrFrequencyFilter::fit(&train, 2, 2, budget)?;
    assert_eq!(filter.input_columns(), 6);
    assert_eq!(filter.documents(), 4);
    assert_eq!(filter.columns().collect::<Vec<_>>(), [(0, 3), (2, 2)]);

    let query = queries()?;
    let counts = filter.transform(&query, CsrCountWeight::Counts, 1024)?;
    assert_eq!(counts.shape(), (3, 2));
    assert_eq!(
        counts.csr_parts(),
        (&[0, 2, 2, 2][..], &[(0, 4.), (1, 1.)][..])
    );
    let weighted = filter.transform(&query, CsrCountWeight::SqrtIdf, 1024)?;
    assert_eq!(weighted.csr_parts().0, [0, 2, 2, 2]);
    let row = weighted.row(0)?;
    assert_eq!(row.iter().map(|&(id, _)| id).collect::<Vec<_>>(), [0, 1]);
    assert!((row[0].1 - 0.874_104_6).abs() < 1e-6);
    assert!((row[1].1 - 0.485_737_77).abs() < 1e-6);
    assert!(weighted.row(1)?.is_empty() && weighted.row(2)?.is_empty());
    Ok(())
}

#[test]
fn projected_rows_do_not_depend_on_other_queries_or_their_order() -> Result<()> {
    let train = training()?;
    let filter = CsrFrequencyFilter::fit(&train, 2, 2, 4096)?;
    let query = queries()?;
    let batch = filter.transform(&query, CsrCountWeight::SqrtIdf, 1024)?;
    for i in 0..query.shape().0 {
        let row = query
            .row(i)?
            .iter()
            .map(|&(id, value)| (id as usize, value));
        let one = CsrMatrix::from_sorted_rows(6, [row])?;
        let projected = filter.transform(&one, CsrCountWeight::SqrtIdf, 1024)?;
        assert_eq!(projected.row(0)?, batch.row(i)?);
    }
    let reversed = CsrMatrix::from_sorted_rows(
        6,
        (0..query.shape().0).rev().map(|i| {
            query
                .row(i)
                .unwrap()
                .iter()
                .map(|&(id, value)| (id as usize, value))
        }),
    )?;
    let projected = filter.transform(&reversed, CsrCountWeight::SqrtIdf, 1024)?;
    for i in 0..query.shape().0 {
        assert_eq!(projected.row(i)?, batch.row(query.shape().0 - 1 - i)?);
    }
    let noisy = CsrMatrix::from_sorted_rows(6, [[(0, 4.), (2, 1.), (3, f32::MAX), (5, 1.)]])?;
    assert_eq!(
        filter
            .transform(&noisy, CsrCountWeight::SqrtIdf, 1024)?
            .row(0)?,
        batch.row(0)?
    );
    Ok(())
}

#[test]
fn rejects_bad_inputs_and_obeys_explicit_budgets() -> Result<()> {
    let train = training()?;
    let need = CsrFrequencyFilter::fit_bytes(train.csr_parts().1.len(), 2)?;
    assert!(CsrFrequencyFilter::fit_bytes(usize::MAX, 2).is_err());
    assert!(CsrFrequencyFilter::fit(&train, 0, 2, need).is_err());
    assert!(CsrFrequencyFilter::fit(&train, 2, 0, need).is_err());
    assert!(CsrFrequencyFilter::fit(&train, 5, 2, need).is_err());
    assert!(CsrFrequencyFilter::fit(&train, 2, 2, need - 1).is_err());
    let filter = CsrFrequencyFilter::fit(&train, 2, 2, need)?;
    let query = queries()?;
    let output_bytes = 4 * size_of::<usize>() + 2 * size_of::<(u32, f32)>();
    assert!(
        filter
            .transform(&query, CsrCountWeight::Counts, output_bytes - 1)
            .is_err()
    );
    assert!(
        filter
            .transform(&query, CsrCountWeight::Counts, output_bytes)
            .is_ok()
    );
    let wrong_width = CsrMatrix::from_sorted_rows(7, [[(0, 1.)]])?;
    assert!(
        filter
            .transform(&wrong_width, CsrCountWeight::Counts, 1024)
            .is_err()
    );
    let negative = CsrMatrix::from_sorted_rows(6, [[(5, -1.)]])?;
    assert!(CsrFrequencyFilter::fit(&negative, 1, 2, 1024).is_err());
    assert!(
        filter
            .transform(&negative, CsrCountWeight::Counts, 1024)
            .is_err()
    );
    assert!(
        filter
            .transform(&negative, CsrCountWeight::SqrtIdf, 1024)
            .is_err()
    );
    let empty_rows = CsrMatrix::from_csr_parts(6, vec![0, 0], vec![])?;
    assert!(CsrFrequencyFilter::fit(&empty_rows, 1, 2, 1024).is_err());
    assert!(CsrMatrix::from_csr_parts(6, vec![0], vec![]).is_err());
    assert!(CsrMatrix::from_sorted_rows(6, [[(0, f32::NAN)]]).is_err());
    Ok(())
}

#[test]
fn square_root_weights_handle_extreme_finite_counts() -> Result<()> {
    let train = CsrMatrix::from_sorted_rows(2, [[(0, 1.), (1, 1.)]])?;
    let filter = CsrFrequencyFilter::fit(&train, 1, 2, 1024)?;
    let smallest = f32::from_bits(1);
    let query = CsrMatrix::from_sorted_rows(2, [[(0, smallest), (1, f32::MAX)]])?;
    let output = filter.transform(&query, CsrCountWeight::SqrtIdf, 1024)?;
    let row = output.row(0)?;
    assert_eq!(row.len(), 2);
    assert!(
        row.iter()
            .all(|&(_, value)| value.is_finite() && value > 0.)
    );
    let expected = (f64::from(smallest) / f64::from(f32::MAX)).sqrt();
    assert!((f64::from(row[0].1) - expected).abs() <= f64::from(smallest) * 0.51);
    assert_eq!(row[1].1, 1.);
    Ok(())
}

#[test]
fn seeded_dense_reference_matches_both_modes() -> Result<()> {
    let mut state = 0x7d31_b94a_u64;
    for _case in 0..128 {
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            (state >> 32) as usize
        };
        let (rows, width) = (1 + next() % 7, 1 + next() % 9);
        let mut dense = vec![vec![0_f32; width]; rows];
        for row in &mut dense {
            for value in row {
                let sample = next() % 5;
                *value = if sample < 2 { 0. } else { sample as f32 };
            }
        }
        let matrix = CsrMatrix::from_sorted_rows(
            width,
            dense
                .iter()
                .map(|row| row.iter().copied().enumerate().filter(|&(_, x)| x > 0.)),
        )?;
        let min_df = 1 + next() % rows;
        let cap = 1 + next() % width;
        let mut expected = (0..width)
            .map(|column| (column, dense.iter().filter(|row| row[column] > 0.).count()))
            .filter(|&(_, df)| df >= min_df)
            .collect::<Vec<_>>();
        expected.sort_unstable_by_key(|&(column, df)| (std::cmp::Reverse(df), column));
        expected.truncate(cap);
        expected.sort_unstable_by_key(|&(column, _)| column);
        let budget = CsrFrequencyFilter::fit_bytes(matrix.csr_parts().1.len(), cap)?;
        let result = CsrFrequencyFilter::fit(&matrix, min_df, cap, budget);
        if expected.is_empty() {
            assert!(result.is_err());
            continue;
        }
        let filter = result?;
        assert_eq!(filter.columns().collect::<Vec<_>>(), expected);
        for mode in [CsrCountWeight::Counts, CsrCountWeight::SqrtIdf] {
            let transformed = filter.transform(&matrix, mode, 4096)?;
            for (index, row) in dense.iter().enumerate() {
                let raw = expected
                    .iter()
                    .map(|&(column, df)| {
                        let value = f64::from(row[column]);
                        match mode {
                            CsrCountWeight::Counts => value,
                            CsrCountWeight::SqrtIdf => {
                                (value * (1. + ((rows + 1) as f64 / (df + 1) as f64).ln())).sqrt()
                            }
                        }
                    })
                    .collect::<Vec<_>>();
                let norm = raw.iter().map(|v| v * v).sum::<f64>().sqrt();
                for (column, value) in raw.into_iter().enumerate() {
                    let want = match mode {
                        CsrCountWeight::Counts => value,
                        CsrCountWeight::SqrtIdf if norm > 0. => value / norm,
                        CsrCountWeight::SqrtIdf => 0.,
                    };
                    assert!((f64::from(transformed.get(index, column)?) - want).abs() < 1e-6);
                }
            }
        }
    }
    Ok(())
}
