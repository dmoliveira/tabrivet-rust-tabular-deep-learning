use super::*;
use crate::matrix::{HybridIndex, sparse_product::highest_first};

#[test]
#[ignore = "requires the pinned Lean toolchain"]
fn lean_dense_candidates_match_rust() -> Result<()> {
    let out = std::process::Command::new("lean")
        .current_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("proofs"))
        .args(["--run", "Hybrid.lean"])
        .output()?;
    ensure!(out.status.success(), "{out:?}");
    let text = std::str::from_utf8(&out.stdout)?;
    assert_eq!(text.lines().count(), 4);
    let (mut work, mut blocks) = (Vec::new(), Vec::new());
    for line in text.lines() {
        let v = line
            .split_ascii_whitespace()
            .map(str::parse::<usize>)
            .collect::<Result<Vec<_>, _>>()?;
        let (k, n) = (v[0], v[1]);
        let (row, expected) = v[2..].split_at(n);
        let (expanded, top) = expected[1..].split_at(expected[0]);
        let slots: Vec<_> = row.iter().map(|&x| (x as f32).to_bits()).collect();
        assert!(dense_candidates(&slots, &mut work, &mut blocks, k));
        work.sort_unstable_by_key(rank_key);
        let ids: Vec<_> = work.iter().map(|&(id, _)| id as usize).collect();
        assert_eq!(ids, expanded);
        assert_eq!(&ids[..k.min(ids.len())], top);
    }
    Ok(())
}

#[test]
fn block_cutoff_includes_ties_subnormals_and_every_tail_length() {
    let (mut work, mut blocks) = (vec![], vec![]);
    for n in 512..528 {
        let mut slots: Vec<_> = (0..n)
            .map(|i| match i % 7 {
                0 | 2 => 1, // smallest positive subnormal
                1 => (-0.0_f32).to_bits(),
                3 => (-1.0_f32).to_bits(),
                _ => (i as f32 % 3.).to_bits(),
            })
            .collect();
        slots[n - 1] = f32::MAX.to_bits();
        let mut expected: Vec<_> = slots
            .iter()
            .enumerate()
            .map(|(i, &v)| (i as u32, f32::from_bits(v)))
            .filter(|v| v.1 > 0.)
            .collect();
        expected.sort_unstable_by(highest_first);
        for k in [1, 2, 7, 15, 16, 31, 32, 33, 50, 512] {
            assert!(dense_candidates(&slots, &mut work, &mut blocks, k));
            assert!(blocks.is_empty() && work.len() <= BLOCK * k);
            work.sort_unstable_by(highest_first);
            work.truncate(k);
            assert_eq!(work, expected[..k.min(expected.len())]);
        }
        for v in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            slots[n - 1] = v.to_bits();
            assert!(!dense_candidates(&slots, &mut work, &mut blocks, 1));
        }
    }
}

#[test]
fn reused_sources_match_full_products_after_partial_runs_and_cancellation() -> Result<()> {
    // The second posting repeats a prefix, then jumps to a new offset.
    // A later broad posting can cross the switch with a nonempty workspace.
    for n in [511, 512, 527, 1025, 2399, 2400, 2401, 2877, 4097] {
        let rhs = CsrMatrix::from_sorted_rows(
            n,
            [
                (0..n / 6).map(|j| (3 * j, 1.)).collect::<Vec<_>>(),
                (0..n / 6)
                    .map(|j| (3 * j + usize::from(j >= n / 12), -1.))
                    .collect(),
                vec![],
                (0..n).map(|j| (j, j as f32 % 11. - 5.)).collect(),
                (0..n).map(|j| (j, f32::from_bits(1))).collect(),
                (0..n / 3).map(|j| (j, 1.)).collect(),
            ],
        )?;
        let mut positions = Positions::new(n);
        let (mut work, mut row) = (vec![], vec![]);
        for k in [1, 10, 50, n / 4, n / 4 + 1, 3] {
            for mask in 0..64u32 {
                let input: Vec<_> = (0..6)
                    .filter(|&i| mask & (1 << i) != 0)
                    .map(|i| (i, if i == 5 { -1. } else { 1. }))
                    .collect();
                for excluded in [&[][..], input.as_slice()] {
                    let mut dense = vec![0_f32; n];
                    for &(inner, weight) in &input {
                        for &(id, value) in rhs.row(inner as usize)? {
                            dense[id as usize] += value * weight;
                        }
                    }
                    for &(id, _) in excluded {
                        dense[id as usize] = 0.;
                    }
                    let mut expected: Vec<_> = dense
                        .into_iter()
                        .enumerate()
                        .filter(|&(_, x)| x > 0.)
                        .map(|(j, x)| (j as u32, x))
                        .collect();
                    expected.sort_unstable_by(highest_first);
                    expected.truncate(k);
                    Source {
                        positions: &mut positions,
                        work: &mut work,
                        excluded: excluded.iter().map(|e| e.0),
                        i: 0,
                        k,
                    }
                    .shortlist(&input, &rhs, &mut row)?;
                    row.sort_unstable_by_key(rank_key);
                    assert_eq!(row, expected, "width {n} k {k} mask {mask}");
                }
            }
        }
    }
    Ok(())
}

#[test]
fn hidden_overflow_fails_and_session_recovers_in_both_representations() -> Result<()> {
    let n = 513;
    let items = CsrMatrix::from_triplets(n, 1, [])?;
    let graph = CsrMatrix::from_sorted_rows(
        n,
        (0..n).map(|i| match i {
            0 => vec![(0, f32::MAX)],
            1 => (0..n)
                .map(|j| (j, if j == 1 { -f32::MAX } else { 1. }))
                .collect(),
            2 => vec![(0, 1.), (3, 1.)],
            _ => vec![],
        }),
    )?;
    let index = HybridIndex::new(items, graph, 1 << 20)?
        .with_fusion([0., 1.], 0)?
        .exclude_seen();
    let mut session = index.session();
    for item in [0, 1] {
        assert!(
            session
                .search(&[(item, 2.)], 1)
                .unwrap_err()
                .to_string()
                .contains("overflow")
        );
        assert_eq!(session.search(&[(2, 1.)], 1)?, [(0, 1.)]);
    }
    Ok(())
}
