use super::*;
use crate::Embeddings;
use std::sync::atomic::{AtomicUsize, Ordering};

type Hit = (usize, f64);

fn bits(hits: &[Hit]) -> Vec<(usize, u64)> {
    hits.iter().map(|&(id, s)| (id, s.to_bits())).collect()
}

#[test]
#[ignore = "requires the pinned Lean toolchain"]
fn lean_dense_shortlists_keep_zero_negative_and_tied_scores() -> Result<()> {
    use crate::{matrix::CsrMatrix, ranking::SparseCosineIndex};
    let out = std::process::Command::new("lean")
        .current_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("proofs"))
        .args(["--run", "Within.lean", "dense"])
        .output()?;
    ensure!(out.status.success(), "{out:?}");
    let text = std::str::from_utf8(&out.stdout)?;
    assert_eq!(text.lines().count(), 128 * 4);
    let directions = [[-1., 0.], [-1., 1.], [0., 1.], [1., 1.], [1., 0.]];
    let query = [1., 0.];
    for line in text.lines() {
        let v = line
            .split_ascii_whitespace()
            .map(str::parse::<usize>)
            .collect::<Result<Vec<_>, _>>()?;
        let k = v[0];
        let (keys, v) = v[2..].split_at(v[1]);
        let (ids, v) = v[1..].split_at(v[0]);
        let (after, v) = v[1..].split_at(v[0]);
        let (within, rest) = v[1..].split_at(v[0]);
        assert!(rest.is_empty());
        let rows = keys.iter().map(|&i| directions[i]);
        let items = CsrMatrix::from_sorted_rows(
            2,
            rows.clone()
                .map(|row| row.into_iter().enumerate().filter(|&(_, x)| x != 0.)),
        )?;
        for (index, sparse) in [
            (
                CosineIndex::new(rows.clone())?,
                SparseCosineIndex::new(items.clone())?,
            ),
            (
                CosineIndex::quantized(rows)?,
                SparseCosineIndex::quantized(&items)?,
            ),
        ] {
            let mut post = index.search(&query, k)?;
            post.retain(|(id, _)| ids.contains(id));
            let hits = index.search_within(&query, ids, k)?;
            assert!(post.iter().map(|p| p.0).eq(after.iter().copied()));
            assert!(hits.iter().map(|p| p.0).eq(within.iter().copied()));
            assert!(bits(&hits).starts_with(&bits(&post)));
            let mut session = sparse.session(k, 1024)?;
            assert_eq!(bits(session.search_within(&[(0, 1.)], ids)?), bits(&hits));
        }
    }
    Ok(())
}

// Filter the *entire* ranking, never a truncated global top k. Include the
// bit patterns because a tiny change in cosine can change a boundary tie.
fn compare(index: &CosineIndex, queries: &Embeddings, ids: &[usize], k: usize) -> Result<()> {
    let n = queries.shape().0;
    let bytes = n * (size_of::<Vec<Hit>>() + ids.len().min(k) * size_of::<Hit>());
    assert!(
        index
            .search_batch_within(queries, ids, k, bytes - 1)
            .is_err()
    );
    let lists = index.search_batch_within(queries, ids, k, bytes)?;
    assert_eq!(lists.len(), n);
    let caller = std::thread::current().id();
    let mut count = 0;
    index.search_each_within(queries, ids, k, |i, hits| {
        assert_eq!(i, count);
        assert_eq!(std::thread::current().id(), caller);
        let q = queries.row(i)?;
        let mut expected = index.search(q, index.shape().0)?;
        expected.retain(|(id, _)| ids.contains(id));
        expected.truncate(k);
        let reference = bits(&expected);
        assert_eq!(bits(&index.search_within(q, ids, k)?), reference);
        assert_eq!(bits(hits), reference);
        assert_eq!(bits(&lists[i]), reference);
        count += 1;
        Ok(())
    })?;
    assert_eq!(count, n);
    Ok(())
}

#[test]
fn changing_candidates_keep_original_ids_and_bits_across_tiles_and_tails() -> Result<()> {
    for (width, rows) in [(7, 65), (1024, 9), (1025, 3)] {
        let values = [f32::MAX, -1., -0., 0., f32::from_bits(1), -f32::MAX, 0.01];
        let values = (0..rows)
            .flat_map(|i| {
                (0..width).map(move |j| {
                    if j == 0 {
                        1.
                    } else {
                        values[(i * 3 + j * (i + 1)) % values.len()]
                    }
                })
            })
            .collect();
        let queries = Embeddings::from_flat(width, values)?;
        let catalog = queries.rows().cycle().take(19).collect::<Vec<_>>();
        for threads in [1, 4] {
            for index in [
                CosineIndex::new(&catalog)?,
                CosineIndex::quantized(&catalog)?,
            ] {
                let index = index.with_threads(threads)?;
                let all = (0..19).collect::<Vec<_>>();
                for (ids, k) in [
                    (&[2, 5, 7, 11, 15, 18][..], 3),
                    (&[], 65_536),
                    (&[4], 2),
                    (&all[8..15], 65_536),
                    (&all, 4),
                    (&[2, 5, 7, 11, 15, 18], 3),
                ] {
                    compare(&index, &queries, ids, k)?;
                }
            }
        }
    }
    Ok(())
}

#[test]
fn parallel_shards_score_only_eligible_rows_and_keep_the_first_negative_ties() -> Result<()> {
    let index = CosineIndex::new((0..2055).map(|i| [-(i as f32 + 1.)]))?.with_threads(4)?;
    let Coordinates::F32(catalog) = &index.vectors else {
        unreachable!()
    };
    let visits: Vec<_> = (0..catalog.len()).map(|_| AtomicUsize::new(0)).collect();
    for ids in [
        (11..1310).collect::<Vec<_>>(),
        (1..2055).step_by(2).collect(),
    ] {
        let candidates = index.candidates(&ids)?;
        let best = index.search_one(catalog, &[1.], 1., &candidates, 263, |q, item| {
            visits[(-item[0]) as usize - 1].fetch_add(1, Ordering::Relaxed);
            dot(q, item)
        })?;
        for (id, count) in visits.iter().enumerate() {
            assert_eq!(
                count.swap(0, Ordering::Relaxed),
                usize::from(ids.contains(&id))
            );
        }
        assert!(
            best.iter()
                .copied()
                .eq(ids.iter().take(263).map(|&i| (i, -1.)))
        );
        let queries = Embeddings::from_flat(1, vec![1.; 3])?;
        compare(&index, &queries, &ids, 1025)?;
        let packed = CosineIndex::quantized(catalog.as_chunks::<1>().0)?.with_threads(4)?;
        compare(&packed, &queries, &ids, 263)?;
    }
    Ok(())
}

#[test]
fn refills_skipped_winners_and_preserves_quantized_ties_and_signed_zero() -> Result<()> {
    let rows = [
        [1., 0.],
        [1., 0.001],
        [1., 0.],
        [1., 0.],
        [-0., -1.],
        [0., 1.],
    ];
    let query = [1., 0.];
    let exact = CosineIndex::new(rows)?;
    let packed = CosineIndex::quantized(rows)?;
    assert_eq!(exact.search_within(&query, &[1, 3], 1)?, [(3, 1.)]);
    assert_eq!(packed.search_within(&query, &[1, 3], 1)?, [(1, 1.)]);
    let queries = Embeddings::from_flat(2, query.repeat(9))?;
    for index in [&exact, &packed] {
        assert!(index.search(&query, 2)?.iter().all(|h| h.0 < 4));
        compare(index, &queries, &[1, 3, 4, 5], 3)?;
        assert_eq!(index.search_within(&query, &[4, 5], 2)?, [(4, 0.), (5, 0.)]);
    }
    assert_eq!(
        exact.search_within(&query, &[4, 5], 1)?[0].1.to_bits(),
        (-0f64).to_bits()
    );
    Ok(())
}

#[test]
fn invalid_requests_never_deliver_and_empty_lists_still_obey_cancellation() -> Result<()> {
    let rows = [[1., 0.], [0., 1.], [1., -1.]];
    let valid = Embeddings::from_flat(2, vec![1.; 68])?;
    let wrong = Embeddings::from_flat(1, vec![1.])?;
    let zero = Embeddings::from_flat(2, [valid.as_flat(), &[0., -0.]].concat())?;
    for index in [CosineIndex::new(rows)?, CosineIndex::quantized(rows)?] {
        let index = index.with_threads(4)?;
        for ids in [[1, 1], [2, 1], [0, 3], [0, usize::MAX], [usize::MAX, 0]] {
            assert!(index.search_within(&rows[0], &ids, 1).is_err());
            assert!(
                index
                    .search_each_within(&valid, &ids, 1, |_, _| panic!())
                    .is_err()
            );
            assert!(
                index
                    .search_batch_within(&valid, &ids, 1, usize::MAX)
                    .is_err()
            );
        }
        for ids in [&[][..], &[0, 2]] {
            for q in [&[1.][..], &[0., -0.], &[f32::NAN, 1.], &[1., f32::INFINITY]] {
                assert!(index.search_within(q, ids, 1).is_err());
            }
            for k in [0, 65_537, usize::MAX] {
                assert!(index.search_within(&rows[0], ids, k).is_err());
            }
            for (q, k) in [(&zero, 1), (&wrong, 1), (&valid, 0), (&valid, 65_537)] {
                assert!(
                    index
                        .search_each_within(q, ids, k, |_, _| panic!())
                        .is_err()
                );
                assert!(index.search_batch_within(q, ids, k, usize::MAX).is_err());
            }
            let mut seen = Vec::new();
            let err = index
                .search_each_within(&valid, ids, 1, |i, hits| {
                    assert_eq!(hits.is_empty(), ids.is_empty());
                    seen.push(i);
                    ensure!(i != 9, "stop");
                    Ok(())
                })
                .unwrap_err();
            assert_eq!(err.to_string(), "stop");
            assert_eq!(seen, (0..10).collect::<Vec<_>>());
        }
    }
    Ok(())
}
