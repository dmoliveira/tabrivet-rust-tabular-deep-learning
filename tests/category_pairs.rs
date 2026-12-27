use anyhow::Result;
use std::fs;
use tabrivet::{
    Schema, Task,
    data::{describe_csv, describe_csv_with_pairs},
};

#[test]
fn new_routes_with_unchanged_marginals_and_training_only_support() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let a = tmp.path().join("train.csv");
    let b = tmp.path().join("later.csv");
    let mut schema = Schema::new(Task::Binary, "y", vec![]);
    schema.categorical = vec!["line".into(), "dock".into(), "bay".into()];
    schema.min_frequency = Some(3);
    fs::write(
        &a,
        "line,dock,bay,y\nred,east,A,0\nblue,west,B,1\nred,east,A,1\nblue,west,B,0\n",
    )?;
    fs::write(
        &b,
        "line,dock,bay\nred,west,B\nblue,east,A\nblue,west,B\nred,east,A\n",
    )?;
    let old = describe_csv(&schema, &a, &b, &[])?;
    assert_eq!(old.row_shift.novel_input, 0);
    assert!(serde_json::to_value(&old)?.get("pair_shift").is_none());
    let scan = |pairs: &[(&str, &str)]| describe_csv_with_pairs(&schema, &a, &b, &[], pairs);
    let pairs = [("line", "dock"), ("line", "bay")];
    let joint = scan(&pairs)?.pair_shift.unwrap();
    assert_eq!(joint.novel_rows, 2);
    for p in joint.pairs {
        assert_eq!(
            (
                p.train_distinct,
                p.train_complete,
                p.new_pair_known_levels,
                p.comparison_rows
            ),
            (2, 4, 2, 4)
        );
    }
    for bad in [
        vec![("line", "line")],
        vec![("y", "bay")],
        vec![("line", "bay"), ("bay", "line")],
    ] {
        assert!(scan(&bad).is_err());
    }
    fs::write(
        &b,
        "line,dock,bay\nred,west,B\nred,west,B\nnew,east,A\n,west,B\nnew,,\n",
    )?;
    let p = scan(&pairs)?.pair_shift.unwrap();
    let q = &p.pairs[0];
    assert_eq!(
        (
            p.novel_rows,
            q.missing,
            q.unknown_constituent,
            q.new_pair_known_levels
        ),
        (3, 2, 1, 2)
    );
    fs::write(
        &b,
        "line,dock,bay\nnew,,\n,west,B\nnew,east,A\nred,west,B\nred,west,B\n",
    )?;
    assert_eq!(p, scan(&pairs)?.pair_shift.unwrap());
    schema.hash_buckets.insert("line".into(), 1);
    let hashed = describe_csv_with_pairs(&schema, &a, &b, &[], &pairs)?
        .pair_shift
        .unwrap();
    assert_eq!(hashed.novel_rows, 0);
    assert!(hashed.pairs[0].uses_hash_buckets);
    Ok(())
}
