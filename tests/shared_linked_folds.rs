use anyhow::Result;
use std::{collections::BTreeSet, fs};
use tabrivet::data::{
    CsvFolds,
    MissingLink::{Ignore, Reject},
};

const ROUTES: &str = "src,dst\n10,20\n20,30\n30,40\n50,60\n60,70\n80,90\n";

#[test]
fn shared_roles_join_cross_column_chains_and_audit_rows_once() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("routes.csv");
    fs::write(&path, ROUTES)?;
    let legacy = CsvFolds::from_linked_csv(&path, "src", &["dst"], Reject, 4, 17)?;
    let assignments: Vec<_> = ["10", "20", "30", "50", "60", "80"]
        .map(|id| legacy.plan.plan().fold(id).unwrap())
        .into();
    assert_eq!(assignments, [1, 0, 3, 2, 0, 1]);
    assert_eq!(legacy.components, 6);
    assert_eq!(legacy.plan.audit_links(&["dst"], Reject)?[0].divided, 0);

    let audit = legacy.plan.audit_shared_links(&[&["src", "dst"]], Reject)?;
    assert_eq!(audit.len(), 1);
    assert_eq!(audit[0].columns, ["src", "dst"]);
    assert_eq!(
        (
            audit[0].distinct,
            audit[0].divided,
            audit[0].affected_rows,
            audit[0].missing_cells
        ),
        (9, 3, 5, 0)
    );
    let error =
        CsvFolds::from_linked_csv_with_spaces(&path, "src", &[&["src", "dst"]], Reject, 4, 17)
            .unwrap_err();
    assert!(error.to_string().contains("3 connected components"));
    let linked =
        CsvFolds::from_linked_csv_with_spaces(&path, "src", &[&["src", "dst"]], Reject, 3, 17)?;
    assert_eq!(
        (
            linked.components,
            linked.largest_component,
            linked.distinct_keys,
            linked.key_bytes
        ),
        (3, 3, 9, 18)
    );
    let folds: Vec<_> = ["10", "20", "30", "50", "60", "80"]
        .map(|id| linked.plan.plan().fold(id).unwrap())
        .into();
    assert_eq!(folds[0], folds[1]);
    assert_eq!(folds[1], folds[2]);
    assert_eq!(folds[3], folds[4]);
    assert_eq!(
        [folds[0], folds[3], folds[5]]
            .into_iter()
            .collect::<BTreeSet<_>>()
            .len(),
        3
    );
    let mut rows: Vec<_> = linked.plan.summary().folds.iter().map(|f| f.rows).collect();
    rows.sort_unstable();
    assert_eq!(rows, [1, 2, 3]);
    assert_eq!(
        linked.plan.audit_shared_links(&[&["src", "dst"]], Reject)?[0].divided,
        0
    );
    let mut held = Vec::new();
    for fold in 0..3 {
        let output = tmp.path().join(format!("fold-{fold}"));
        linked.plan.write(fold, &output)?;
        let read = |name: &str| -> Result<Vec<String>> {
            Ok(fs::read_to_string(output.join(name))?
                .lines()
                .skip(1)
                .map(str::to_owned)
                .collect())
        };
        let train = read("train.csv")?;
        let validation = read("validation.csv")?;
        assert_eq!(train.len() + validation.len(), 6);
        let train_ids: BTreeSet<_> = train.iter().flat_map(|row| row.split(',')).collect();
        let validation_ids: BTreeSet<_> =
            validation.iter().flat_map(|row| row.split(',')).collect();
        assert!(train_ids.is_disjoint(&validation_ids));
        held.extend(validation);
    }
    held.sort_unstable();
    let mut expected: Vec<_> = ROUTES.lines().skip(1).map(str::to_owned).collect();
    expected.sort_unstable();
    assert_eq!(held, expected);
    assert_eq!(fs::read_to_string(&path)?, ROUTES);
    Ok(())
}

#[test]
fn namespaces_missing_cells_and_invalid_columns_are_explicit() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("routes.csv");
    fs::write(
        &path,
        "src,dst,tag\n10,20,a\n20,30,b\n30,40,c\n50,60,d\n60,70,e\n80,90,20\n",
    )?;
    let spaces: &[&[&str]] = &[&["src", "dst"], &["tag"]];
    let linked = CsvFolds::from_linked_csv_with_spaces(&path, "src", spaces, Reject, 3, 17)?;
    assert_eq!(linked.components, 3);
    assert_eq!(linked.distinct_keys, 15);
    let audit = linked.plan.audit_shared_links(spaces, Reject)?;
    assert_eq!(audit.len(), 2);
    assert!(audit.iter().all(|x| x.divided == 0 && x.affected_rows == 0));

    fs::write(&path, "src,dst,tag\nA,,one\nB,,two\nC,X,three\nD,Y,four\n")?;
    assert!(CsvFolds::from_linked_csv_with_spaces(&path, "src", spaces, Reject, 4, 0).is_err());
    let ignored = CsvFolds::from_linked_csv_with_spaces(&path, "src", spaces, Ignore, 4, 0)?;
    assert_eq!(ignored.components, 4);
    let audit = ignored.plan.audit_shared_links(spaces, Ignore)?;
    assert_eq!(audit[0].missing_cells, 2);
    assert_eq!(audit[1].missing_cells, 0);
    assert!(
        CsvFolds::from_linked_csv_with_spaces(
            &path,
            "src",
            &[&["src", "dst"], &["dst"]],
            Ignore,
            2,
            0,
        )
        .is_err()
    );
    assert!(CsvFolds::from_linked_csv_with_spaces(&path, "src", &[&[]], Ignore, 2, 0,).is_err());
    assert!(
        ignored
            .plan
            .audit_shared_links(&[&["dst", "dst"]], Ignore)
            .is_err()
    );
    for row in [",X,z", "A, X,z", "A, ,z"] {
        fs::write(&path, format!("src,dst,tag\n{row}\nB,Y,q\n"))?;
        assert!(CsvFolds::from_linked_csv_with_spaces(&path, "src", spaces, Ignore, 2, 0).is_err());
    }
    Ok(())
}

#[test]
fn singleton_spaces_match_the_existing_namespaced_plan() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("routes.csv");
    fs::write(&path, ROUTES)?;
    for seed in 0..64 {
        let old = CsvFolds::from_linked_csv(&path, "src", &["dst"], Reject, 4, seed)?;
        let new =
            CsvFolds::from_linked_csv_with_spaces(&path, "src", &[&["dst"]], Reject, 4, seed)?;
        assert_eq!(old.plan.plan(), new.plan.plan());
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
            )
        );
    }
    fs::write(
        &path,
        "src,dst,relay\na,x,m\nb,x,n\nc,y,m\nd,z,p\ne,w,q\nf,v,r\n",
    )?;
    for seed in 0..32 {
        let old = CsvFolds::from_linked_csv(&path, "src", &["dst", "relay"], Reject, 3, seed)?;
        let new = CsvFolds::from_linked_csv_with_spaces(
            &path,
            "src",
            &[&["dst"], &["relay"]],
            Reject,
            3,
            seed,
        )?;
        assert_eq!(old.plan.plan(), new.plan.plan());
        assert_eq!(
            (old.distinct_keys, old.key_bytes),
            (new.distinct_keys, new.key_bytes)
        );
    }
    Ok(())
}

#[test]
fn reversing_and_shuffling_routes_preserves_components() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("routes.csv");
    let edges = [
        ("10", "20"),
        ("20", "30"),
        ("30", "40"),
        ("50", "60"),
        ("60", "70"),
        ("80", "90"),
        ("20", "20"),
        ("10", "20"),
    ];
    let assign = |rows: &[(&str, &str)]| -> Result<Vec<usize>> {
        let mut csv = String::from("src,dst\n");
        for (a, b) in rows {
            csv.push_str(&format!("{a},{b}\n"));
        }
        fs::write(&path, csv)?;
        let plan =
            CsvFolds::from_linked_csv_with_spaces(&path, "src", &[&["src", "dst"]], Reject, 3, 17)?;
        assert_eq!((plan.components, plan.largest_component), (3, 5));
        assert_eq!(plan.plan.summary().input.rows, rows.len() as u64);
        Ok(rows
            .iter()
            .map(|(a, _)| plan.plan.plan().fold(*a).unwrap())
            .collect())
    };
    let first = assign(&edges)?;
    let reversed: Vec<_> = edges.iter().rev().map(|&(a, b)| (b, a)).collect();
    let second = assign(&reversed)?;
    for i in 0..edges.len() {
        for j in 0..edges.len() {
            assert_eq!(
                first[i] == first[j],
                second[edges.len() - 1 - i] == second[edges.len() - 1 - j]
            );
        }
    }
    Ok(())
}

#[test]
fn shared_secondary_roles_and_changed_sources_are_checked() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("roles.csv");
    fs::write(&path, "src,dst,relay,tag\nA,B,P,x\nC,D,B,y\nE,F,G,B\n")?;
    let spaces: &[&[&str]] = &[&["src", "dst", "relay"], &["tag"]];
    let plan = CsvFolds::from_linked_csv_with_spaces(&path, "src", spaces, Reject, 2, 0)?;
    assert_eq!((plan.components, plan.largest_component), (2, 2));
    assert_eq!(plan.plan.plan().fold("A"), plan.plan.plan().fold("C"));
    assert_ne!(plan.plan.plan().fold("A"), plan.plan.plan().fold("E"));
    let serialized = serde_json::to_string(&plan.plan.audit_shared_links(spaces, Reject)?)?;
    assert!(!serialized.contains("\"A\"") && !serialized.contains("\"B\""));
    fs::write(&path, "src,dst,relay,tag\nA,B,P,x\nC,D,B,y\nE,F,G,Q\n")?;
    assert!(plan.plan.audit_shared_links(spaces, Reject).is_err());
    Ok(())
}
