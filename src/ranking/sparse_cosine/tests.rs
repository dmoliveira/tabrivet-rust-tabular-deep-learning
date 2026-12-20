use super::*;
use crate::ranking::CosineIndex;
use proptest::prelude::*;

fn inverted(items: &CsrMatrix, precision: IndexPrecision) -> Result<InvertedCosineIndex> {
    let rows = || match precision {
        IndexPrecision::F32 => SparseCosineIndex::new(items.clone()),
        IndexPrecision::Int8 => SparseCosineIndex::quantized(items),
    };
    let catalog = rows()?;
    let bytes = catalog.inverted_bytes()?;
    assert!(rows()?.into_inverted(bytes - 1).is_err());
    let buffers = |m: &CsrMatrix| (m.csr_parts().0.as_ptr(), m.csr_parts().1.as_ptr());
    let original = catalog.float_items().map(buffers);
    let (index, retained) = catalog.into_inverted_with_items(bytes)?;
    assert_eq!(retained.as_ref().map(buffers), original);
    assert_eq!(
        retained.as_ref(),
        (precision == IndexPrecision::F32).then_some(items)
    );
    assert_eq!(index.storage_bytes(), bytes);
    assert_eq!(index.shape(), items.shape());
    assert_eq!(index.precision(), precision);
    Ok(index)
}

fn same(actual: &[Hit], expected: &[Hit]) {
    let bits = |list: &[Hit]| {
        list.iter()
            .map(|&(id, s)| (id, s.to_bits()))
            .collect::<Vec<_>>()
    };
    assert_eq!(bits(actual), bits(expected));
}

fn positive(list: &[Hit]) -> &[Hit] {
    &list[..list.partition_point(|&(_, score)| score > 0.)]
}

#[test]
fn selective_positive_postings_preserve_catalog_ties_and_reuse() -> Result<()> {
    let rows = CsrMatrix::from_sorted_rows(
        5,
        (0..256).map(|i| match i {
            0 => vec![(2, 1.)],           // encountered last, wins the cutoff tie
            1 => vec![(0, 1.), (1, -1.)], // cancels
            2 => vec![(0, 1.), (1, 1.)],  // must only be ranked once
            3 => vec![(0, 1.)],
            4 => vec![(1, -1.)],
            _ => vec![(3, 1.)],
        }),
    )?;
    let row_index = SparseCosineIndex::new(rows.clone())?;
    let index = inverted(&rows, IndexPrecision::F32)?;
    let mut reference = row_index.session(2, 4096)?;
    let mut search = index.session(2, index.session_bytes(2)?)?;
    let bytes = search.buffer_bytes();
    let q = [(0, 1.), (1, 1.), (2, 1.)];
    let all: Vec<_> = (0..256).collect();
    for _ in 0..2 {
        search.set_positive_only(false);
        same(search.search(&q)?, reference.search(&q)?);
        search.set_positive_only(true);
        assert!(search.search(&[(2, 0.)]).is_err());
        let expected = positive(reference.search(&q)?);
        assert_eq!([expected[0].0, expected[1].0], [2, 0]);
        same(search.search(&q)?, expected);
        same(search.search_within(&q, &all)?, expected);
        assert!(search.search(&[(4, 1.)])?.is_empty());
        assert!(search.search_within(&q, &[1, 4])?.is_empty());
        same(
            search.search(&[(1, -1.)])?,
            positive(reference.search(&[(1, -1.)])?),
        );
        same(search.search(&[(3, 1.)])?, &[(5, 1.), (6, 1.)]);
        assert_eq!(search.buffer_bytes(), bytes);
    }
    Ok(())
}

#[test]
#[ignore = "requires the pinned Lean toolchain"]
fn lean_disjoint_supports_preserve_the_sign_of_zero() -> Result<()> {
    let output = std::process::Command::new("lean")
        .current_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("proofs"))
        .args(["--run", "ZeroSign.lean"])
        .output()?;
    ensure!(output.status.success(), "{output:?}");
    let fixtures = std::str::from_utf8(&output.stdout)?;
    assert_eq!(fixtures.lines().count(), 464);
    let mut negative = 0;
    for line in fixtures.lines() {
        let fields = line
            .split_ascii_whitespace()
            .map(str::parse::<u8>)
            .collect::<Result<Vec<_>, _>>()?;
        let mut x = vec![];
        let mut q = vec![];
        for (i, &code) in fields[1..].iter().enumerate() {
            match code {
                0 => (),
                1 | 2 => x.push((i, if code == 1 { 1. } else { -1. })),
                3 | 4 => q.push((i, if code == 3 { 1. } else { -1. })),
                _ => panic!("bad column code"),
            }
        }
        let items = CsrMatrix::from_sorted_rows(4, [x])?;
        let queries = CsrMatrix::from_sorted_rows(4, [q])?;
        let dense = CosineIndex::from_embeddings(items.to_dense(16)?)?;
        let sparse = SparseCosineIndex::new(items)?;
        let mut search = sparse.session(1, 256)?;
        let expected = if fields[0] == 1 {
            negative += 1;
            -0.
        } else {
            0.
        };
        same(
            &dense.search(queries.to_dense(16)?.row(0)?, 1)?,
            &[(0, expected)],
        );
        same(search.search(queries.row(0)?)?, &[(0, expected)]);
        let words = sparse.into_inverted(256)?;
        let mut search = words.session(1, 256)?;
        same(search.search(queries.row(0)?)?, &[(0, expected)]);
        let explained = search.explain(queries.row(0)?, 0, |_| unreachable!())?;
        assert_eq!(explained.to_bits(), expected.to_bits());
    }
    assert_eq!(negative, 14);
    Ok(())
}

fn compare(items: &CsrMatrix, queries: &CsrMatrix) -> Result<()> {
    let products = items.to_dense(8 << 20)?;
    let profiles = queries.to_dense(8 << 20)?;
    let n = products.shape().0;
    for (dense, sparse) in [
        (
            CosineIndex::new(products.rows())?,
            SparseCosineIndex::new(items.clone())?,
        ),
        (
            CosineIndex::quantized(products.rows())?,
            SparseCosineIndex::quantized(items)?,
        ),
    ] {
        assert_eq!(sparse.shape(), dense.shape());
        assert_eq!(sparse.precision(), dense.precision());
        let words = inverted(items, sparse.precision())?;
        for k in [1, 5, 65_536] {
            let bytes = sparse.session_bytes(k)?;
            assert!(sparse.session(k, bytes - 1).is_err());
            let mut session = sparse.session(k, bytes)?;
            assert_eq!(session.buffer_bytes(), bytes);
            let budget = words.session_bytes(k)?;
            assert!(words.session(k, budget - 1).is_err());
            let mut postings = words.session(k, budget)?;
            assert_eq!(postings.buffer_bytes(), budget);
            let tiled_bytes = words.tiled_session_bytes(k, 3)?;
            let mut tiled = words.tiled_session(k, 3, tiled_bytes)?;
            for (i, q) in profiles.rows().enumerate() {
                let row = queries.row(i)?;
                let all = dense.search(q, n)?;
                let expected = &all[..n.min(k)];
                for s in [&mut session, &mut postings, &mut tiled] {
                    same(s.search(row)?, expected);
                    s.set_positive_only(true);
                    same(s.search(row)?, positive(expected));
                }
                if k == 1 {
                    // Explain any product, including those outside the top k.
                    for &(id, score) in &all {
                        let mut terms = [vec![], vec![], vec![]];
                        for (s, out) in [&mut session, &mut postings, &mut tiled]
                            .into_iter()
                            .zip(&mut terms)
                        {
                            let explained = s.explain(row, id, |term| {
                                out.push(term);
                                Ok(())
                            })?;
                            assert_eq!(explained.to_bits(), score.to_bits());
                        }
                        assert_eq!(terms[0], terms[1]);
                        assert_eq!(terms[0], terms[2]);
                    }
                }
                for divisor in [1, 2, 5] {
                    let ids = (0..n)
                        .filter(|&j| !(j + i).is_multiple_of(divisor))
                        .collect::<Vec<_>>();
                    let expected = all
                        .iter()
                        .copied()
                        .filter(|h| ids.contains(&h.0))
                        .take(k)
                        .collect::<Vec<_>>();
                    for s in [&mut session, &mut postings, &mut tiled] {
                        s.set_positive_only(true);
                        same(s.search_within(row, &ids)?, positive(&expected));
                        s.set_positive_only(false);
                        same(s.search_within(row, &ids)?, &expected);
                    }
                }
            }
            assert_eq!(session.buffer_bytes(), bytes);
            assert_eq!(postings.buffer_bytes(), budget);
            assert_eq!(tiled.buffer_bytes(), tiled_bytes);
        }
    }
    Ok(())
}

#[test]
fn all_nonzero_ternary_vectors_preserve_signed_zero_and_boundary_ties() -> Result<()> {
    let rows = (1..81).map(|x| {
        (0..4).filter_map(move |j| {
            let v = [0., -1., 1.][(x / 3_usize.pow(j)) % 3];
            (v != 0.).then_some((j as usize, v))
        })
    });
    let items = CsrMatrix::from_sorted_rows(4, rows)?;
    compare(&items, &items)
}

fn signed_row() -> impl Strategy<Value = std::collections::BTreeMap<usize, f32>> {
    let magnitude = prop_oneof![
        (1u32..=f32::MAX.to_bits()).prop_map(f32::from_bits),
        prop::sample::select(vec![0.999_999_94, 1., 1.000_000_1, 254., 0.25, 0.5]),
    ];
    let value = (magnitude, any::<bool>()).prop_map(|(x, neg)| if neg { -x } else { x });
    prop::collection::btree_map(0usize..31, value, 1..11)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]
    #[test]
    fn signed_sparse_lists_and_ranks_agree_at_both_precisions(
        items in prop::collection::vec(signed_row(), 1..16),
        queries in prop::collection::vec(signed_row(), 1..7),
    ) {
        let items = CsrMatrix::from_sorted_rows(31, items).unwrap();
        let queries = CsrMatrix::from_sorted_rows(31, queries).unwrap();
        compare(&items, &queries).unwrap();
        for precision in [IndexPrecision::F32, IndexPrecision::Int8] {
            let index = inverted(&items, precision).unwrap();
            // An Int8 weight survives at exactly half a code or above.
            let survives = |row: &[Cell], x: f32| precision == IndexPrecision::F32
                || row.iter().all(|&(_, y)| 254. * f64::from(x.abs()) >= f64::from(y.abs()));
            for i in 0..queries.shape().0 {
                let q = queries.row(i).unwrap();
                let mut actual = index.posting_lists(q).unwrap();
                for &(j, x) in q.iter().filter(|&&(_, x)| survives(q, x)) {
                    let mut expected = vec![];
                    for id in 0..items.shape().0 {
                        let row = items.row(id).unwrap();
                        if row.iter().any(|&(col, y)| col == j && survives(row, y)) {
                            expected.push(id as u32);
                        }
                    }
                    prop_assert_eq!(actual.next(), Some((j, expected.as_slice())), "weight {}", x);
                }
                prop_assert_eq!(actual.next(), None);
            }
        }
    }
}

#[test]
fn posting_work_counts_each_shared_coordinate_after_rowwise_rounding() -> Result<()> {
    let items = CsrMatrix::from_sorted_rows(
        6,
        [
            vec![(1, 254.), (2, -1.), (4, 0.99)],
            vec![(2, 0.99), (4, -254.)],
            vec![(1, -1.), (5, 1.)],
        ],
    )?;
    let q = [(1, 1.), (2, -254.), (3, 1.), (4, 0.99)];
    let float = inverted(&items, IndexPrecision::F32)?;
    let codes = inverted(&items, IndexPrecision::Int8)?;
    let offsets = size_of::<usize>() * 7;
    assert_eq!(float.storage_bytes(), offsets + 7 * 8 + 3 * 12);
    assert_eq!(codes.storage_bytes(), offsets + 5 * 5 + 3 * 8);
    assert_eq!(float.posting_counts(&q)?, (4, 6));
    assert_eq!(codes.posting_counts(&q)?, (3, 3));
    let lists = codes.posting_lists(&q)?.collect::<Vec<_>>();
    assert_eq!(lists, [(1, &[0, 2][..]), (2, &[0]), (3, &[])]);
    for index in [float, codes] {
        assert_eq!(index.posting_counts(&[(0, -1.)])?, (1, 0));
        assert_eq!(index.posting_tiles_within(&q, &[], 1)?.count(), 0);
        assert!(index.posting_tiles_within(&q, &[], 0).is_err());
        for invalid in [&[0, 0], &[2, 1], &[0, 3]] {
            assert!(index.posting_tiles_within(&q, invalid, 2).is_err());
        }
        let parts = index
            .posting_tiles_within(&q, &[0, 2], 2)?
            .collect::<Vec<_>>();
        let (lists, visits) = index.posting_counts(&q)?;
        let (first, last) = if index.precision() == IndexPrecision::F32 {
            (3, 1)
        } else {
            (2, 1)
        };
        assert_eq!(
            parts,
            [
                PostingTile {
                    span: 0..1,
                    eligible: 1,
                    lists,
                    visits: first
                },
                PostingTile {
                    span: 2..3,
                    eligible: 1,
                    lists,
                    visits: last
                },
            ]
        );
        assert_eq!(
            index
                .posting_tiles_within(&q, &[1], usize::MAX)?
                .collect::<Vec<_>>(),
            [PostingTile {
                span: 0..3,
                eligible: 1,
                lists,
                visits
            }]
        );
        for bad in [&[][..], &[(3, 0.)], &[(6, 1.)], &[(2, -1.), (2, 1.)]] {
            assert!(index.posting_lists(bad).is_err());
            assert!(index.posting_counts(bad).is_err());
            assert!(index.posting_tiles_within(bad, &[], 1).is_err());
        }
        let mut s = index.session(3, 1024)?;
        let error = s.explain(&q, 0, |t| {
            assert_eq!(t.column, 1);
            anyhow::bail!("stop")
        });
        assert_eq!(error.unwrap_err().to_string(), "stop");
        // A query with no matching feature cannot retain old sums.
        assert_eq!(s.search(&q)?.len(), 3);
        same(s.search(&[(0, -1.)])?, &[(0, 0.), (1, 0.), (2, 0.)]);
    }
    Ok(())
}

#[test]
fn extreme_magnitudes_cancellation_and_last_int8_column() -> Result<()> {
    let last = 65_535;
    let tiny = f32::from_bits(1);
    let large = f32::MAX;
    let data = CsrMatrix::from_sorted_rows(
        65_536,
        [
            vec![(0, large), (17, tiny), (last, -large)],
            vec![(0, large), (17, 1.), (last, large)],
            vec![(0, -tiny), (17, tiny), (last, tiny)],
            vec![(last, -tiny)],
            vec![(17, 1.), (last, 254.)],
            vec![(17, -1.), (last, 254.)],
            vec![(17, 0.998), (last, 254.)],
        ],
    )?;
    compare(&data, &data)?;
    let exact = SparseCosineIndex::new(data.clone())?;
    let packed = SparseCosineIndex::quantized(&data)?;
    let rows = data.shape().0;
    let overhead = (rows + 1) * size_of::<usize>() + rows * size_of::<f64>();
    assert_eq!(exact.storage_bytes(), overhead + 16 * size_of::<Cell>());
    assert_eq!(
        packed.storage_bytes(),
        overhead + 13 * size_of::<(u16, i8)>()
    );
    Ok(())
}

#[test]
fn positive_prefix_tests_the_encoded_dot_after_cancellation() -> Result<()> {
    let tiny = f32::from_bits(1);
    let items = CsrMatrix::from_sorted_rows(
        3,
        [
            vec![(0, 1.), (1, -1.)],        // cancels
            vec![(0, -1.), (1, 2.)],        // recovers after a negative term
            vec![(0, tiny), (2, f32::MAX)], // survives only in Float32
            vec![(0, 1.), (1, -2.)],        // finishes negative
            vec![(2, -1.)],                 // disjoint
        ],
    )?;
    let q = [(0, 1.), (1, 1.)];
    for rows in [
        SparseCosineIndex::new(items.clone())?,
        SparseCosineIndex::quantized(&items)?,
    ] {
        let words = inverted(&items, rows.precision())?;
        for mut s in [
            rows.session(5, 512)?,
            words.session(5, 512)?,
            words.tiled_session(5, 1, 512)?,
        ] {
            s.set_positive_only(true);
            let hits = s.search(&q)?;
            assert_eq!(hits[0].0, 1);
            if rows.precision() == IndexPrecision::F32 {
                assert_eq!(hits.len(), 2);
                assert_eq!(hits[1].0, 2);
                assert!(hits[1].1 > 0. && hits[1].1 < f64::from(tiny));
            } else {
                assert_eq!(hits.len(), 1);
            }
            assert!(s.search_within(&q, &[0, 3, 4])?.is_empty());
            assert!(s.search_within(&[], &[]).is_err());
            assert!(s.search_within(&q, &[1, 1]).is_err());
            let negative = [(0, -1.), (1, -1.)];
            assert!(s.search_within(&negative, &[4])?.is_empty());
            let zero = if rows.precision() == IndexPrecision::F32 {
                -0.
            } else {
                0.
            };
            same(
                &[(4, s.explain(&negative, 4, |_| unreachable!())?)],
                &[(4, zero)],
            );
            s.set_positive_only(false);
            same(s.search_within(&negative, &[4])?, &[(4, zero)]);
        }
    }
    Ok(())
}

#[test]
fn reject_invalid_rows_even_with_no_candidates_then_reuse_without_stale_hits() -> Result<()> {
    let empty = CsrMatrix::from_sorted_rows(4, [vec![(3, 1.)], vec![]])?;
    assert!(SparseCosineIndex::new(empty.clone()).is_err());
    assert!(SparseCosineIndex::quantized(&empty).is_err());
    let items = CsrMatrix::from_sorted_rows(4, [vec![(0, -1.)], vec![(1, 2.)], vec![(2, 1.)]])?;
    for index in [
        SparseCosineIndex::quantized(&items)?,
        SparseCosineIndex::new(items.clone())?,
    ] {
        let words = inverted(&items, index.precision())?;
        for k in [0, 65_537] {
            assert!(index.session(k, usize::MAX).is_err());
            assert!(words.session(k, usize::MAX).is_err());
        }
        let mut postings = words.session(5, 4096)?;
        let mut s = index.session(5, 4096)?;
        let q = [(2, -3.)];
        assert_eq!(s.search(&q)?, [(0, 0.), (1, 0.), (2, -1.)]);
        for bad in [
            vec![],
            vec![(4, 1.)],
            vec![(0, 0.)],
            vec![(0, -0.)],
            vec![(0, f32::NAN)],
            vec![(0, f32::INFINITY)],
            vec![(1, 1.), (1, 2.)],
            vec![(1, -1.), (0, 1.)],
        ] {
            assert!(s.search_within(&bad, &[]).is_err());
            assert!(s.search(&bad).is_err());
            assert!(postings.search_within(&bad, &[]).is_err());
            assert!(postings.search(&bad).is_err());
        }
        for bad in [&[0, 0], &[1, 0], &[0, 3], &[usize::MAX, 0]] {
            assert!(s.search_within(&q, bad).is_err());
            assert!(postings.search_within(&q, bad).is_err());
        }
        assert!(postings.search_within(&q, &[])?.is_empty());
        assert_eq!(postings.search(&q)?, [(0, 0.), (1, 0.), (2, -1.)]);
        assert!(s.search_within(&q, &[])?.is_empty());
        assert_eq!(s.search_within(&[(0, -2.)], &[0, 2])?, [(0, 1.), (2, 0.)]);
        assert_eq!(s.search(&[(1, 1.)])?, [(1, 1.), (0, 0.), (2, 0.)]);
    }
    Ok(())
}

#[test]
fn wide_catalog_checks_the_workspace_budget_before_expanding_a_query() -> Result<()> {
    let width = i32::MAX as usize;
    let matrix = CsrMatrix::from_sorted_rows(width, [vec![(width - 1, 1.)]])?;
    assert!(SparseCosineIndex::quantized(&matrix).is_err());
    let catalog = SparseCosineIndex::new(matrix)?;
    assert!(catalog.storage_bytes() < 64);
    assert!(catalog.session(1, 64 << 20).is_err());
    assert!(catalog.into_inverted(64 << 20).is_err());
    #[cfg(target_pointer_width = "32")]
    {
        let items = CsrMatrix::from_sorted_rows(1 << 29, [[(0, 1.)]])?;
        let index = SparseCosineIndex::new(items)?;
        assert!(index.session_bytes(1).is_err());
        assert!(index.session(1, usize::MAX).is_err());
    }
    Ok(())
}

#[test]
fn product_tiles_handle_long_gaps_nonzero_origins_and_cross_tile_ties() -> Result<()> {
    // The last two tied winners straddle a boundary. A gap inside the
    // first tile contains another winner, which is not eligible.
    let items = CsrMatrix::from_sorted_rows(
        3,
        (0..1025).map(|id| match id {
            2 | 4 | 1024 => [(1, -1.)],
            3 | 8 | 11 | 1023 => [(0, -1.)],
            _ => [(0, 1.)],
        }),
    )?;
    let ids = [2, 4, 8, 11, 1023, 1024];
    let q = [(0, -1.), (2, -1.)];
    for (precision, slot) in [(IndexPrecision::F32, 8), (IndexPrecision::Int8, 4)] {
        let index = inverted(&items, precision)?;
        assert!(index.tiled_session_bytes(3, 0).is_err());
        assert!(index.tiled_session(3, 0, usize::MAX).is_err());
        for k in [0, 65_537] {
            assert!(index.tiled_session(k, 1, usize::MAX).is_err());
        }
        let mut whole = index.session(5, 16_384)?;
        let reference = whole.search_within(&q, &ids)?;
        let zero: f64 = if precision == IndexPrecision::F32 {
            -0.
        } else {
            0.
        };
        assert_eq!(
            reference.iter().map(|h| h.0).collect::<Vec<_>>(),
            [8, 11, 1023, 2, 4]
        );
        assert_eq!(reference[4].1.to_bits(), zero.to_bits());
        for width in [1, 2, 3, 6, 7, 9, 10, 513, 1024, 1025, usize::MAX] {
            let bytes = index.tiled_session_bytes(5, width)?;
            assert_eq!(
                bytes,
                5 * (size_of::<Entry<usize>>() + size_of::<Hit>()) + width.min(1025) * slot
            );
            assert!(index.tiled_session(5, width, bytes - 1).is_err());
            let mut s = index.tiled_session(5, width, bytes)?;
            assert!(s.search_within(&q, &[4, 8, 2]).is_err());
            assert!(s.search_within(&q, &[1025]).is_err());
            assert!(s.search_within(&[], &[]).is_err());
            same(s.search_within(&q, &ids)?, reference);
            assert!(s.search_within(&q, &[])?.is_empty());
            same(s.search_within(&q, &[1024])?, &[(1024, zero)]);
            s.set_positive_only(true);
            same(s.search_within(&q, &ids)?, positive(reference));
            assert_eq!(s.buffer_bytes(), bytes);
        }
    }
    Ok(())
}

#[test]
fn maximum_heap_replaces_only_the_last_tied_row() -> Result<()> {
    let k = 65_536;
    let rows = (0..=k).map(|i| [(0, if i == k { 1. } else { -1. })]);
    let items = CsrMatrix::from_sorted_rows(1, rows)?;
    for index in [
        SparseCosineIndex::quantized(&items)?,
        SparseCosineIndex::new(items)?,
    ] {
        let bytes = index.session_bytes(k)?;
        assert!(index.session(k, bytes - 1).is_err());
        let mut search = index.session(k, bytes)?;
        let hits = search.search(&[(0, 1.)])?;
        assert_eq!(hits.len(), k);
        assert_eq!(hits[0], (k, 1.));
        assert!(hits[1..].iter().copied().eq((0..k - 1).map(|id| (id, -1.))));
        assert_eq!(search.buffer_bytes(), bytes);
        let inverted = index.into_inverted(2 << 20)?;
        let mut postings = inverted.session(k, 4 << 20)?;
        let hits = postings.search(&[(0, 1.)])?;
        assert_eq!(hits[0], (k, 1.));
        assert_eq!(hits.len(), k);
        assert!(hits[1..].iter().copied().eq((0..k - 1).map(|id| (id, -1.))));
        assert_eq!(postings.explain(&[(0, 1.)], k, |_| Ok(()))?, 1.);
    }
    Ok(())
}

#[test]
fn explanations_use_full_lengths_and_skip_only_zero_products() -> Result<()> {
    let items = CsrMatrix::from_sorted_rows(
        5,
        [
            vec![(0, 3.), (2, -4.)],
            vec![(0, 2.), (2, 2.)],
            vec![(3, -1.)],
            vec![(0, 1.), (1, 0.001), (2, -0.5), (4, 1.)],
        ],
    )?;
    let float = SparseCosineIndex::new(items.clone())?;
    let mut search = float.session(1, 128)?;
    let query = [(0, -3.), (1, 4.)];
    let mut shared = vec![];
    let score = search.explain(&query, 0, |t| {
        shared.push(t);
        Ok(())
    })?;
    assert_eq!(score, -9. / 25.);
    assert_eq!(
        shared,
        [CosineTerm {
            column: 0,
            query: -3.,
            item: 3.,
            contribution: score,
        }]
    );
    let packed = SparseCosineIndex::quantized(&items)?;
    let mut codes = packed.session(1, 128)?;
    let mut values = vec![];
    // Column 1 vanishes on the item side and 4 on the query side.
    codes.explain(&[(0, -1.), (1, 1.), (2, 2.), (4, -0.001)], 3, |t| {
        values.push((t.column, t.query, t.item));
        Ok(())
    })?;
    assert_eq!(values, [(0, -64., 127.), (2, 127., -64.)]);
    for s in [&mut search, &mut codes] {
        let mut parts = vec![];
        let q = [(0, 1.), (2, -1.)];
        let score = s.explain(&q, 1, |term| {
            parts.push(term.contribution);
            Ok(())
        })?;
        assert_eq!(score, 0.);
        assert_eq!(parts.len(), 2);
        assert!(parts[0] > 0. && parts[0] == -parts[1]);
        assert_eq!(s.explain(&q, 2, |_| unreachable!())?, 0.);
        assert!(s.explain(&q, usize::MAX, |_| unreachable!()).is_err());
        assert!(
            s.explain(&[(0, 1.), (2, f32::NAN)], 0, |_| unreachable!())
                .is_err()
        );
        let err = s
            .explain(&q, 1, |t| {
                assert_eq!(t.column, 0);
                anyhow::bail!("stop")
            })
            .unwrap_err();
        assert_eq!(err.to_string(), "stop");
        assert_eq!(s.search(&[(3, -2.)])?, [(2, 1.)]);
    }
    Ok(())
}

#[test]
fn csr_batches_match_dense_scores_at_the_exact_output_budget() -> Result<()> {
    let catalog = CsrMatrix::from_sorted_rows(
        4,
        [
            vec![(0, 1.), (3, -0.001)],
            vec![(0, 1.)],
            vec![(1, -2.)],
            vec![(2, 1.), (3, 1.)],
            vec![(1, -2.)],
        ],
    )?;
    let queries = CsrMatrix::from_sorted_rows(
        4,
        [
            vec![(0, -1.), (2, -3.), (3, -1.)],
            vec![(1, 1.)],
            vec![(3, -1.)],
        ],
    )?;
    let items = catalog.to_dense(128)?;
    let profiles = queries.to_dense(128)?;
    let rows = queries.shape().0;
    let k = 3;
    let budget = |n: usize| rows * (size_of::<Vec<Hit>>() + k.min(n) * size_of::<Hit>());
    for (dense, sparse) in [
        (
            CosineIndex::new(items.rows())?,
            SparseCosineIndex::new(catalog.clone())?,
        ),
        (
            CosineIndex::quantized(items.rows())?,
            SparseCosineIndex::quantized(&catalog)?,
        ),
    ] {
        let inverted = inverted(&catalog, sparse.precision())?;
        for mut search in [
            sparse.session(k, sparse.session_bytes(k)?)?,
            inverted.session(k, inverted.session_bytes(k)?)?,
            inverted.tiled_session(k, 2, inverted.tiled_session_bytes(k, 2)?)?,
        ] {
            let workspace = search.buffer_bytes();
            let full = budget(5);
            let expected = dense.search_batch(&profiles, k, full)?;
            assert!(search.search_batch(&queries, full - 1).is_err());
            let all = search.search_batch(&queries, full)?;
            let mut seen = 0;
            search.search_each(&queries, |i, hits| {
                assert_eq!(i, seen);
                same(hits, &expected[i]);
                same(&all[i], &expected[i]);
                seen += 1;
                Ok(())
            })?;
            assert_eq!(seen, rows);
            for ids in [&[1, 2, 3, 4][..], &[2, 4], &[], &[0]] {
                let bytes = budget(ids.len());
                let expected = dense.search_batch_within(&profiles, ids, k, bytes)?;
                assert!(
                    search
                        .search_batch_within(&queries, ids, bytes - 1)
                        .is_err()
                );
                let all = search.search_batch_within(&queries, ids, bytes)?;
                let mut seen = 0;
                search.search_each_within(&queries, ids, |i, hits| {
                    assert_eq!(i, seen);
                    same(hits, &expected[i]);
                    same(&all[i], &expected[i]);
                    seen += 1;
                    Ok(())
                })?;
                assert_eq!(seen, rows);
                search.set_positive_only(true);
                assert!(
                    search
                        .search_batch_within(&queries, ids, bytes - 1)
                        .is_err()
                );
                let short = search.search_batch_within(&queries, ids, bytes)?;
                assert_eq!(short.len(), rows);
                let mut received = 0;
                search.search_each_within(&queries, ids, |i, hits| {
                    assert_eq!(i, received);
                    same(hits, positive(&expected[i]));
                    same(hits, &short[i]);
                    received += 1;
                    Ok(())
                })?;
                assert_eq!(received, rows);
                search.set_positive_only(false);
                assert_eq!(search.buffer_bytes(), workspace);
            }
        }
    }
    Ok(())
}

#[test]
fn csr_stream_preflights_every_row_and_stops_on_the_first_callback_error() -> Result<()> {
    let queries = CsrMatrix::from_sorted_rows(3, [[(0, 1.)], [(1, 1.)], [(2, 1.)]])?;
    let index = SparseCosineIndex::new(queries.clone())?;
    let inverted = inverted(&queries, IndexPrecision::F32)?;
    for mut search in [
        index.session(2, 1024)?,
        inverted.session(2, 1024)?,
        inverted.tiled_session(2, 1, 1024)?,
    ] {
        for invalid in [
            CsrMatrix::from_sorted_rows(4, [[(0, 1.)]])?,
            CsrMatrix::from_sorted_rows(3, [vec![(1, 1.)], vec![(0, 1.)], vec![]])?,
        ] {
            assert!(search.search_each(&invalid, |_, _| unreachable!()).is_err());
            assert!(
                search
                    .search_each_within(&invalid, &[], |_, _| unreachable!())
                    .is_err()
            );
            assert!(search.search_batch_within(&invalid, &[], 1024).is_err());
        }
        for bad in [&[2, 1], &[1, 1], &[0, 3]] {
            assert!(
                search
                    .search_each_within(&queries, bad, |_, _| unreachable!())
                    .is_err()
            );
            assert!(search.search_batch_within(&queries, bad, 1024).is_err());
        }
        for ids in [&[0, 2][..], &[]] {
            search.set_positive_only(true);
            let mut seen = vec![];
            let error = search
                .search_each_within(&queries, ids, |i, _| {
                    seen.push(i);
                    ensure!(i != 1, "closed receiver");
                    Ok(())
                })
                .unwrap_err();
            assert_eq!(error.to_string(), "closed receiver");
            assert_eq!(seen, [0, 1]);
            same(search.search(queries.row(2)?)?, &[(2, 1.)]);
            search.set_positive_only(false);
            same(search.search(queries.row(2)?)?, &[(2, 1.), (0, 0.)]);
        }
    }
    Ok(())
}
