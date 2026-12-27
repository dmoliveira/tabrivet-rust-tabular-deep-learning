use anyhow::Result;
use std::fs;
use tabrivet::data::{
    CsvFolds,
    MissingLink::{Ignore, Reject},
};

#[test]
fn links_are_transitive_stable_and_namespaced() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("labs.csv");
    let table = |rev: bool| {
        let mut csv = String::from("lab,tool\n");
        for i in 0..16 {
            let j = if rev { 15 - i } else { i };
            let tool = 2 * (j / 4) + j % 2;
            csv += &format!("{},{}\n", j / 2, if rev { 7 - tool } else { tool });
        }
        fs::write(&path, csv)
    };
    table(false)?;
    let old = CsvFolds::from_csv(&path, "lab", 4, 42)?;
    let audit = old.audit_links(&["tool"], Reject)?;
    assert_eq!((audit[0].divided, audit[0].affected_rows), (4, 8));
    let plan = |seed| CsvFolds::from_linked_csv(&path, "lab", &["tool"], Reject, 4, seed);
    let linked = plan(42)?;
    assert_eq!(
        (
            linked.components,
            linked.largest_component,
            linked.distinct_keys
        ),
        (4, 4, 16)
    );
    for seed in 0..64 {
        let p = plan(seed)?;
        assert!(
            p.plan
                .summary()
                .folds
                .iter()
                .all(|s| s.rows == 4 && s.groups == 2)
        );
        assert_eq!(p.plan.audit_links(&["tool"], Reject)?[0].divided, 0);
    }
    table(true)?;
    assert_eq!(linked.plan.plan(), plan(42)?.plan.plan());
    assert!(linked.plan.audit_links(&["tool"], Reject).is_err());
    assert!(linked.plan.write(0, &tmp.path().join("changed")).is_err());
    Ok(())
}

#[test]
fn chains_singletons_missing_and_malformed_ids() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("chain.csv");
    let plan = |policy| CsvFolds::from_linked_csv(&path, "a", &["b", "c"], policy, 2, 0);
    let chain = "a,b,c\na,x,y\nb,x,z\nc,w,z\nc,w,z\n";
    fs::write(&path, chain)?;
    assert!(
        plan(Reject)
            .unwrap_err()
            .to_string()
            .contains("largest component: 4")
    );
    fs::write(&path, format!("{chain}x,,\nq,,\n"))?;
    assert!(plan(Reject).is_err());
    let s = plan(Ignore)?;
    assert_eq!((s.components, s.largest_component), (3, 4));
    assert_eq!(s.plan.plan().fold("a"), s.plan.plan().fold("c"));
    assert!(
        s.plan
            .audit_links(&["b", "c"], Ignore)?
            .iter()
            .all(|x| x.missing_rows == 2 && x.divided == 0)
    );
    assert!(s.plan.audit_links(&["b", "b"], Ignore).is_err());
    for row in [",x,y", "q, z,r", "q,z, "] {
        fs::write(&path, format!("{chain}{row}\n"))?;
        assert!(plan(Ignore).is_err());
    }
    Ok(())
}
