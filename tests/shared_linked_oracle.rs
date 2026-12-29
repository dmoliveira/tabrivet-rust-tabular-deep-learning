use anyhow::Result;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
};
use tabrivet::data::{CsvFolds, MissingLink};

fn random(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

fn connected(a: (usize, usize), b: (usize, usize)) -> bool {
    a.0 == b.0 || a.0 == b.1 || a.1 == b.0 || a.1 == b.1
}

// A slow row graph traversal, independent of the planner's union-find.
fn row_components(edges: &[(usize, usize)]) -> (Vec<usize>, usize) {
    let mut component = vec![usize::MAX; edges.len()];
    let mut next = 0;
    for start in 0..edges.len() {
        if component[start] != usize::MAX {
            continue;
        }
        component[start] = next;
        let mut stack = vec![start];
        while let Some(i) = stack.pop() {
            for j in 0..edges.len() {
                if component[j] == usize::MAX && connected(edges[i], edges[j]) {
                    component[j] = next;
                    stack.push(j);
                }
            }
        }
        next += 1;
    }
    (component, next)
}

#[test]
fn varied_small_graphs_match_a_row_traversal() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("generated.csv");
    let mut state = 0x71a9_4826_25d1_f26bu64;
    for case in 0..128 {
        let nodes = 6 + (random(&mut state) % 7) as usize;
        let sides: [Vec<_>; 2] = [
            (0..nodes).filter(|i| i % 2 == 0).collect(),
            (0..nodes).filter(|i| i % 2 == 1).collect(),
        ];
        let mut edges = vec![(0, 2), (1, 3)];
        let extra = 3 + (random(&mut state) % 12) as usize;
        for _ in 0..extra {
            let side = (random(&mut state) % 2) as usize;
            let choices = &sides[side];
            let a = choices[(random(&mut state) as usize) % choices.len()];
            let b = choices[(random(&mut state) as usize) % choices.len()];
            edges.push((a, b));
        }
        let (expected, count) = row_components(&edges);
        assert!(count >= 2);
        let mut csv = String::from("src,dst\n");
        for (a, b) in &edges {
            csv.push_str(&format!("p{a},p{b}\n"));
        }
        fs::write(&path, csv)?;
        let plan = CsvFolds::from_linked_csv_with_spaces(
            &path,
            "src",
            &[&["src", "dst"]],
            MissingLink::Reject,
            count,
            case,
        )?;
        let unique: BTreeSet<_> = edges.iter().flat_map(|&(a, b)| [a, b]).collect();
        assert_eq!(plan.components, count, "case {case}");
        assert_eq!(plan.distinct_keys, unique.len(), "case {case}");
        let folds: Vec<_> = edges
            .iter()
            .map(|(a, _)| plan.plan.plan().fold(format!("p{a}").as_str()).unwrap())
            .collect();
        for i in 0..edges.len() {
            for j in 0..edges.len() {
                assert_eq!(
                    folds[i] == folds[j],
                    expected[i] == expected[j],
                    "case {case}"
                );
            }
        }
        let audit = plan
            .plan
            .audit_shared_links(&[&["src", "dst"]], MissingLink::Reject)?;
        assert_eq!(
            (audit[0].divided, audit[0].affected_rows),
            (0, 0),
            "case {case}"
        );
    }
    Ok(())
}

#[test]
fn multiple_spaces_and_audits_match_independent_row_counts() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("generated-spaces.csv");
    let mut state = 0xf0a5_2489_65d1_072bu64;
    for case in 0..128 {
        let nodes = 6 + (random(&mut state) % 7) as usize;
        let sides: [Vec<_>; 2] = [
            (0..nodes).filter(|i| i % 2 == 0).collect(),
            (0..nodes).filter(|i| i % 2 == 1).collect(),
        ];
        let mut rows = vec![(0, 2, 2, 0), (1, 3, 3, 1)];
        let extra = 3 + (random(&mut state) % 12) as usize;
        for _ in 0..extra {
            let choices = &sides[(random(&mut state) % 2) as usize];
            let mut pick = || choices[(random(&mut state) as usize) % choices.len()];
            rows.push((pick(), pick(), pick(), pick()));
        }
        let touches = |a: &(usize, usize, usize, usize), b: &(usize, usize, usize, usize)| {
            connected((a.0, a.1), (b.0, b.1)) || connected((a.2, a.3), (b.2, b.3))
        };
        let mut components = vec![usize::MAX; rows.len()];
        let mut count = 0;
        for start in 0..rows.len() {
            if components[start] != usize::MAX {
                continue;
            }
            components[start] = count;
            let mut stack = vec![start];
            while let Some(i) = stack.pop() {
                for j in 0..rows.len() {
                    if components[j] == usize::MAX && touches(&rows[i], &rows[j]) {
                        components[j] = count;
                        stack.push(j);
                    }
                }
            }
            count += 1;
        }
        assert!(count >= 2);
        let mut csv = String::from("src,dst,tool,backup\n");
        for (a, b, c, d) in &rows {
            csv.push_str(&format!("p{a},p{b},p{c},p{d}\n"));
        }
        fs::write(&path, csv)?;
        let spaces: &[&[&str]] = &[&["src", "dst"], &["tool", "backup"]];
        let linked = CsvFolds::from_linked_csv_with_spaces(
            &path,
            "src",
            spaces,
            MissingLink::Reject,
            count,
            case,
        )?;
        assert_eq!(linked.components, count, "case {case}");
        let folds: Vec<_> = rows
            .iter()
            .map(|r| {
                linked
                    .plan
                    .plan()
                    .fold(format!("p{}", r.0).as_str())
                    .unwrap()
            })
            .collect();
        for i in 0..rows.len() {
            for j in 0..rows.len() {
                assert_eq!(
                    folds[i] == folds[j],
                    components[i] == components[j],
                    "case {case}"
                );
            }
        }

        let legacy = CsvFolds::from_csv(&path, "src", 2, case)?;
        let legacy_folds: Vec<_> = rows
            .iter()
            .map(|r| legacy.plan().fold(format!("p{}", r.0).as_str()).unwrap())
            .collect();
        let mut exposure: [BTreeMap<usize, BTreeSet<usize>>; 2] = Default::default();
        for (row, &fold) in rows.iter().zip(&legacy_folds) {
            for (space, ids) in [[row.0, row.1], [row.2, row.3]].into_iter().enumerate() {
                for id in ids {
                    exposure[space].entry(id).or_default().insert(fold);
                }
            }
        }
        let audit = legacy.audit_shared_links(spaces, MissingLink::Reject)?;
        for space in 0..2 {
            let divided: BTreeSet<_> = exposure[space]
                .iter()
                .filter_map(|(&id, folds)| (folds.len() > 1).then_some(id))
                .collect();
            let affected = rows
                .iter()
                .filter(|row| {
                    let ids = if space == 0 {
                        [row.0, row.1]
                    } else {
                        [row.2, row.3]
                    };
                    ids.into_iter().any(|id| divided.contains(&id))
                })
                .count() as u64;
            assert_eq!(
                (
                    audit[space].distinct,
                    audit[space].divided,
                    audit[space].affected_rows
                ),
                (exposure[space].len(), divided.len(), affected),
                "case {case}, space {space}",
            );
        }
    }
    Ok(())
}

#[test]
fn singleton_spaces_match_legacy_on_varied_inputs() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("legacy-parity.csv");
    let mut state = 0xe902_2489_6500_0017u64;
    for case in 0..128 {
        let mut csv = String::from("src,dst,relay\np0,p0,p0\np1,p1,p1\n");
        for _ in 0..18 {
            let side = (random(&mut state) % 2) as usize;
            let source = side + 2 * (random(&mut state) % 4) as usize;
            let first = side + 2 * (random(&mut state) % 5) as usize;
            let second = side + 2 * (random(&mut state) % 5) as usize;
            let dst = if random(&mut state).is_multiple_of(5) {
                String::new()
            } else {
                format!("p{first}")
            };
            let relay = if random(&mut state).is_multiple_of(7) {
                String::new()
            } else {
                format!("p{second}")
            };
            csv.push_str(&format!("p{source},{dst},{relay}\n"));
        }
        fs::write(&path, csv)?;
        let old = CsvFolds::from_linked_csv(
            &path,
            "src",
            &["dst", "relay"],
            MissingLink::Ignore,
            2,
            case,
        )?;
        let spaces: &[&[&str]] = &[&["dst"], &["relay"]];
        let new = CsvFolds::from_linked_csv_with_spaces(
            &path,
            "src",
            spaces,
            MissingLink::Ignore,
            2,
            case,
        )?;
        assert_eq!(old.plan.plan(), new.plan.plan(), "case {case}");
        assert_eq!(
            (
                old.components,
                old.largest_component,
                old.distinct_keys,
                old.key_bytes
            ),
            (
                new.components,
                new.largest_component,
                new.distinct_keys,
                new.key_bytes
            ),
            "case {case}",
        );
        let previous = old
            .plan
            .audit_links(&["dst", "relay"], MissingLink::Ignore)?;
        let shared = old.plan.audit_shared_links(spaces, MissingLink::Ignore)?;
        for (a, b) in previous.iter().zip(shared) {
            assert_eq!(
                (a.distinct, a.divided, a.affected_rows, a.missing_rows),
                (b.distinct, b.divided, b.affected_rows, b.missing_cells),
                "case {case}",
            );
        }
    }
    Ok(())
}
