use anyhow::Result;
use tabrivet::features::{GapWindows, SignalStats, Transitions, gap_window_ends};

#[test]
fn triples_and_transition_pairs_match_separate_contiguous_slices() -> Result<()> {
    let rows = [
        (1_u64, 1, Some(2_usize)),
        (1, 2, Some(8)),
        (1, 3, Some(2)),
        (1, 4, Some(8)),
        (1, 6, Some(2)),
        (1, 7, None),
        (1, 8, Some(2)),
        (4, 1, Some(8)),
        (4, 2, Some(2)),
        (4, 3, Some(9)),
        (4, 4, Some(2)),
    ];
    let mut triples = GapWindows::new(3, 2 * size_of::<usize>())?;
    let mut found = Vec::new();
    for part in rows.chunks(2) {
        triples.extend(part.iter().copied(), |window| {
            found.push(window.copied().collect::<Vec<_>>());
            Ok(())
        })?;
    }
    assert_eq!(
        found,
        [vec![2, 8, 2], vec![8, 2, 8], vec![8, 2, 9], vec![2, 9, 2]]
    );
    assert_eq!(
        found
            .iter()
            .filter(|w| w[0] == w[2] && w[0] != w[1])
            .count(),
        3
    );
    assert_eq!(
        gap_window_ends(&rows, 3)?.collect::<Result<Vec<_>>>()?,
        [2, 3, 9, 10]
    );

    let mut streamed = Transitions::new(10)?;
    let mut pairs = GapWindows::new(2, size_of::<usize>())?;
    for part in rows.chunks(1) {
        pairs.extend(part.iter().copied(), |mut window| {
            let first = *window.next().unwrap();
            let second = *window.next().unwrap();
            streamed.observe(first, second)
        })?;
    }
    let mut independent = Transitions::new(10)?;
    for segment in [&[2_usize, 8, 2, 8][..], &[2], &[2], &[8, 2, 9, 2]] {
        for pair in segment.windows(2) {
            independent.observe(pair[0], pair[1])?;
        }
    }
    assert_eq!(streamed.totals(), independent.totals());
    for event in 0..10 {
        assert_eq!(streamed.counts(event)?, independent.counts(event)?);
    }
    assert_eq!(streamed.counts(0)?, [0; 10]);
    Ok(())
}

#[test]
fn split_reset_prevents_cross_fold_windows_with_matching_keys() -> Result<()> {
    let mut stream = GapWindows::new(2, size_of::<i32>())?;
    let mut found = Vec::new();
    stream.push(7_u64, 0, Some(3), |_| unreachable!())?;
    stream.reset();
    stream.extend([(7, 0, Some(11)), (7, 1, Some(12))], |window| {
        found.push(window.copied().collect::<Vec<_>>());
        Ok(())
    })?;
    assert_eq!(found, [vec![11, 12]]);
    Ok(())
}

#[test]
fn owned_session_keys_and_sessions_without_matches() -> Result<()> {
    use std::collections::BTreeMap;

    let rows = vec![
        ("alpha".to_owned(), 1, Some(2_u8)),
        ("alpha".to_owned(), 2, Some(8)),
        ("beta".to_owned(), 10, Some(3)),
        ("beta".to_owned(), 11, Some(4)),
        ("gamma".to_owned(), 0, Some(7)),
    ];
    assert_eq!(
        gap_window_ends(&rows, 2)?.collect::<Result<Vec<_>>>()?,
        [1, 3]
    );
    let mut stream = GapWindows::new(2, size_of::<u8>())?;
    let mut counts = BTreeMap::<String, usize>::new();
    let mut found = Vec::new();
    for (session, tick, value) in rows {
        counts.entry(session.clone()).or_default();
        let current = session.clone();
        stream.push(session, tick, value, |window| {
            *counts.get_mut(&current).unwrap() += 1;
            found.push(window.copied().collect::<Vec<_>>());
            Ok(())
        })?;
    }
    assert_eq!(found, [vec![2, 8], vec![3, 4]]);
    assert_eq!(counts["alpha"], 1);
    assert_eq!(counts["beta"], 1);
    assert_eq!(counts["gamma"], 0);
    Ok(())
}

#[test]
fn completed_signal_windows_can_feed_signal_stats() -> Result<()> {
    let rows = [
        (1_u64, 1, Some(1_f32)),
        (1, 2, Some(2.)),
        (1, 3, Some(4.)),
        (1, 4, Some(8.)),
        (1, 5, None),
        (1, 6, Some(16.)),
    ];
    let mut stream = GapWindows::new(3, 2 * size_of::<f32>())?;
    let mut means = Vec::new();
    stream.extend(rows, |mut window| {
        let samples = [
            *window.next().unwrap(),
            *window.next().unwrap(),
            *window.next().unwrap(),
        ];
        means.push(SignalStats::from_samples(&samples)?.mean);
        Ok(())
    })?;
    assert_eq!(means.len(), 2);
    assert!((means[0] - 7. / 3.).abs() < 1e-6);
    assert!((means[1] - 14. / 3.).abs() < 1e-6);

    let mut failed = GapWindows::new(1, 0)?;
    assert!(
        failed
            .push(1_u64, 1, Some(f32::NAN), |mut window| {
                SignalStats::from_samples(&[*window.next().unwrap()]).map(|_| ())
            })
            .is_err()
    );
    assert!(failed.push(1, 2, Some(3.), |_| Ok(())).is_err());
    failed.reset();
    assert!(failed.push(1, 1, Some(3.), |_| Ok(()))?);
    Ok(())
}

#[test]
fn manual_guide_example_counts_only_observed_training_pairs() -> Result<()> {
    let mut windows = GapWindows::new(2, size_of::<usize>())?;
    let mut counts = Transitions::new(3)?;
    let chunks: [&[(u64, u64, Option<usize>)]; 2] = [
        &[(1, 1, Some(0)), (1, 2, Some(1))],
        &[
            (1, 3, Some(0)),
            (1, 5, Some(2)),
            (1, 6, None),
            (1, 7, Some(1)),
        ],
    ];
    for chunk in chunks {
        windows.extend(chunk.iter().copied(), |mut pair| {
            let first = *pair.next().expect("a complete pair");
            let second = *pair.next().expect("a complete pair");
            counts.observe(first, second)
        })?;
    }
    assert_eq!(counts.counts(0)?, [0, 1, 0]);
    assert_eq!(counts.counts(1)?, [1, 0, 0]);
    windows.reset();
    Ok(())
}
