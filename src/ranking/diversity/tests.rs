use super::*;
use proptest::prelude::*;

#[test]
fn missing_signals_are_not_evidence_of_variety() -> Result<()> {
    let x = DenseMatrix::from_flat(2, vec![1., 0., -1., 0., 0., 0., 2., 0.])?;
    let d = Diversifier::dense(&x)?;
    assert_eq!(d.storage_bytes(), 32);
    assert_eq!(d.positive_cosine(0, 0)?, Some(1.));
    assert_eq!(d.positive_cosine(2, 2)?, None);
    assert_eq!(d.positive_cosine(1, 0)?, Some(0.));
    assert_eq!(d.positive_cosine(0, 2)?, None);
    assert!(d.with_pair_cache(79).is_err());
    let d = Diversifier::dense(&x)?.with_pair_cache(80)?;
    assert_eq!(d.storage_bytes(), 80);
    let rows = [vec![0, 1, 3, 2], vec![3, 0], vec![2], vec![]];
    assert_eq!(
        d.report_overlap(&rows, 4)?,
        Overlap {
            lists: 4,
            pairs: 7,
            missing_pairs: 3,
            mean_positive_cosine: Some(0.5),
        }
    );
    assert_eq!(d.report_overlap(&rows, 1)?.mean_positive_cosine, None);
    assert_eq!(d.report_overlap([[0, 2]], 2)?.mean_positive_cosine, None);
    assert_eq!(d.rerank(&[3, 0, 2], 2, 3)?, [3, 2]);
    assert!(d.with_pair_cache(79).is_err());
    Ok(())
}

#[test]
fn prefix_boundary_is_tight_and_stable() -> Result<()> {
    // First two items are identical; the next has no overlap.
    let vectors = CsrMatrix::from_triplets(
        4,
        i32::MAX as usize,
        [(0, 1, 1.), (1, 1, 2.), (2, i32::MAX as usize - 1, 1.)],
    )?;
    let d = Diversifier::sparse(&vectors)?;
    assert_eq!(Diversifier::prefix_len(2, 2)?, 3);
    assert_eq!(d.rerank(&[1, 0, 2, 3], 2, 2)?, [1, 2]);
    assert_eq!(d.rerank(&[1, 0], 2, 2)?, [1, 0]);
    assert_eq!(d.rerank(&[1, 0, 2], 2, 1)?, [1, 0]);
    assert_eq!(d.rerank(&[1, 0, 2, u32::MAX], 2, 2)?, [1, 2]);
    assert_eq!(d.rerank(&[2, 1, 0], 1, 65536)?, [2]);
    assert!(d.rerank(&[1, 0, 1], 2, 2).is_err());
    assert!(d.rerank(&[1, 0, 4], 2, 2).is_err());
    assert!(d.report_overlap([[1, 1]], 2).is_err());
    assert!(d.report_overlap([[0, 5]], 2).is_err());
    assert!(d.positive_cosine(3, 4).is_err());
    assert!(d.rerank(&[], 0, 0).is_err());
    assert!(d.rerank(&[], 65537, 0).is_err());
    assert!(d.rerank(&[], 3, usize::MAX).is_err());
    assert!(d.with_threads(0).is_err());
    Ok(())
}

// Independent full-list search: recompute the worst overlap to *all*
// chosen items for every candidate on every iteration, including ties.
fn reference(rows: &[Vec<i8>], ids: &[u32], k: usize, penalty: usize) -> Vec<u32> {
    let dot = |a: u32, b: u32| {
        rows[a as usize]
            .iter()
            .zip(&rows[b as usize])
            .map(|(&x, &y)| f64::from(x) * f64::from(y))
            .sum::<f64>()
    };
    let mut picks = Vec::new();
    while picks.len() < k.min(ids.len()) {
        let cost = |(rank, &id): (usize, &u32)| {
            let worst = picks
                .iter()
                .map(|&other| {
                    let denom = dot(id, id).sqrt() * dot(other, other).sqrt();
                    if denom == 0. {
                        0.
                    } else {
                        (dot(id, other) / denom).min(1.)
                    }
                })
                .fold(0., f64::max);
            rank as f64 + penalty as f64 * worst
        };
        let (_, &winner) = ids
            .iter()
            .enumerate()
            .filter(|(_, id)| !picks.contains(id))
            .min_by(|&a, &b| cost(a).total_cmp(&cost(b)))
            .unwrap();
        picks.push(winner);
    }
    picks
}

proptest! {
    #[test]
    fn sparse_dense_and_packed_match_exhaustive_greedy_search(
        data in prop::collection::vec(prop::collection::vec(-2i8..=2, 5), 1..21),
        order in prop::collection::vec(0u32..100, 0..50),
        k in 1usize..25,
        penalty in 0usize..15,
    ) {
        let mut ids = Vec::new();
        for id in order {
            let id = id % data.len() as u32;
            if !ids.contains(&id) { ids.push(id); }
        }
        let dense = DenseMatrix::from_flat(5, data.iter().flatten().map(|&x| f32::from(x)).collect()).unwrap();
        let sparse = CsrMatrix::from_sorted_rows(5, dense.rows().map(|r| r.iter().copied().enumerate())).unwrap();
        let expected = reference(&data, &ids, k, penalty);
        let mut overlap = None;
        for d in [Diversifier::dense(&dense).unwrap(), Diversifier::sparse(&sparse).unwrap()] {
            let got = d.rerank(&ids, k, penalty).unwrap();
            prop_assert_eq!(&got, &expected);
            let report = d.report_overlap([&got], k).unwrap();
            prop_assert_eq!(*overlap.get_or_insert(report), report);
            let cached = d.with_pair_cache(4096).unwrap();
            prop_assert_eq!(cached.rerank(&ids, k, penalty).unwrap(), got);
            prop_assert_eq!(cached.report_overlap([&expected], k).unwrap(), report);
        }
    }
}

#[test]
fn parallel_batches_preserve_order_and_reject_bad_rows() -> Result<()> {
    let x = DenseMatrix::from_flat(2, vec![1., 1., 2., 2., 0., -1., -1., 1.])?;
    let mut rows: Vec<_> = [vec![1, 0, 2, 3], vec![], vec![0, 2, 1], vec![2, 3], vec![2]]
        .into_iter()
        .cycle()
        .take(371)
        .collect();
    let d = Diversifier::dense(&x)?;
    let expected = rows
        .iter()
        .map(|r| d.rerank(r, 3, 8))
        .collect::<Result<Vec<_>>>()?;
    assert_eq!(d.rerank_lists(&rows, 3, 8)?, expected);
    let parallel = d.with_pair_cache(80)?.with_threads(4)?;
    assert_eq!(parallel.rerank_lists(&rows, 3, 8)?, expected);
    rows[278].push(2);
    assert!(parallel.rerank_lists(&rows, 3, 8).is_err());
    Ok(())
}

#[test]
#[ignore = "requires the pinned Lean toolchain"]
fn lean_diversify_matches_bounded_search() -> Result<()> {
    let out = std::process::Command::new("lean")
        .current_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("proofs"))
        .args(["--run", "Diversify.lean"])
        .output()?;
    ensure!(
        out.status.success(),
        "Lean failed: {}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let text = std::str::from_utf8(&out.stdout)?;
    let mut lines = text.lines();
    let items = CsrMatrix::from_sorted_rows(3, (0..6).map(|i| [(i / 2, 1.)]))?;
    let d = Diversifier::sparse(&items)?;
    for mask in 0..64u32 {
        let ids = [1u32, 0, 3, 2, 5, 4]
            .into_iter()
            .filter(|&id| mask & (1 << id) != 0)
            .collect::<Vec<_>>();
        for k in 1..=7 {
            for p in 0..=6 {
                let row = lines
                    .next()
                    .context("missing Lean output")?
                    .split_whitespace()
                    .map(str::parse::<u32>)
                    .collect::<Result<Vec<_>, _>>()?;
                assert_eq!(&row[..3], [mask, k as u32, p as u32]);
                assert_eq!(d.rerank(&ids, k, p)?, row[3..]);
            }
        }
    }
    assert!(lines.next().is_none());
    Ok(())
}
