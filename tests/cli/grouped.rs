//! Exercise group alignment across batch boundaries on the fitted CLI fixtures.
use super::{Backend, Path, Predictor, Result, Value, exec, fs, reject, run};

pub(super) fn tabular(root: &Path, model: &str, binary: bool) -> Result<()> {
    let header = "sepal_length,sepal_width,petal_length,petal_width,species,virginica,site\n";
    let rows = [
        "6,3.3,1,0.3,0,0,02\n",
        "5.5,2.3,4.0,1.3,1,0,2\n",
        "7.7,3,6.1,2.3,2,1,02\n",
        "6.1,2.8,4.7,1.2,1,0,02\n",
        "6.9,3.1,5.4,2.1,2,1,2\n",
    ];
    let path = root.join("by-site.csv");
    fs::write(&path, format!("{header}{}", rows.concat()))?;
    let reader = Predictor::load(&root.join(model), Backend::Cpu)?;
    let budgets: &[u8] = if binary { &[50, 100] } else { &[] };
    let mut args = vec![
        "evaluate",
        model,
        "by-site.csv",
        "--group-by",
        "site",
        "--batch-size",
        "2",
    ];
    if binary {
        args.extend(["--review-percent", "50,100"]);
    }
    let cli = run(root, &args)?;
    let report = reader.grouped_classification_report(&path, "site", 2, budgets)?;
    assert_eq!(cli, serde_json::to_value(&report)?);
    let mut chart = args.clone();
    let output = if binary {
        "sites-bin.svg"
    } else {
        "sites-multi.svg"
    };
    chart.extend(["--group-chart", output]);
    assert_eq!(run(root, &chart)?, cli);
    assert_eq!(fs::read_to_string(root.join(output))?, report.loss_svg()?);
    reject(root, &chart, "choose a new output")?;
    chart.extend(["--reliability", "also.svg"]);
    reject(root, &chart, "cannot be used with")?;
    reject(
        root,
        &[
            "evaluate",
            model,
            "by-site.csv",
            "--group-chart",
            "absent.svg",
        ],
        "--group-by",
    )?;
    assert_eq!(
        report.overall,
        reader.classification_report_with_review(&path, 2, budgets)?
    );
    assert_eq!(report.groups.len(), 2);
    let single = reader.grouped_classification_report(&path, "site", 1, budgets)?;
    for (index, site) in ["02", "2"].into_iter().enumerate() {
        let mut only = header.to_owned();
        for line in rows {
            if line.trim_end().rsplit(',').next() == Some(site) {
                only.push_str(line);
            }
        }
        let file = root.join("subset.csv");
        fs::write(&file, only)?;
        assert_eq!(single.groups[index].group, site);
        assert_eq!(
            single.groups[index].scores,
            reader.classification_report_with_review(&file, 1, budgets)?
        );
    }
    let target = if binary { "virginica" } else { "species" };
    for (key, expected) in [("absent", "missing CSV group"), (target, "target column")] {
        args[4] = key;
        reject(root, &args, expected)?;
    }
    args[4] = "site";
    args.extend(["--reliability", "incomplete.svg"]);
    for last in [" north", "", "A\tB", "\"broken"] {
        fs::write(
            &path,
            format!("{header}{}6,3.3,1,0.3,0,0,{last}\n", rows.concat()),
        )?;
        let out = exec(root, &args)?;
        assert!(!out.status.success() && out.stdout.is_empty());
        assert!(!String::from_utf8_lossy(&out.stderr).contains("panicked"));
        assert!(!root.join("incomplete.svg").exists());
    }
    Ok(())
}

pub(super) fn text(
    root: &Path,
    model: &str,
    reader: &tabrivet::text::Predictor,
    overall: &Value,
) -> Result<()> {
    let path = root.join("by-shop.csv");
    let header = "shop,body,tone\n";
    let short = "西,Slow service but excellent dumplings,positive\n";
    let empty = "\"a,b\",Delightful soup,negative\n";
    let last = "西,excellent,positive\n";
    fs::write(&path, format!("{header}{short}{empty}{last}"))?;
    let mut args = [
        "text",
        "evaluate",
        model,
        "by-shop.csv",
        "--text",
        "body",
        "--target",
        "tone",
        "--group-by",
        "shop",
        "--review-percent",
        "34,100",
        "--batch-size",
        "2",
        "--review-chart",
        "by-shop.svg",
    ];
    let report = run(root, &args)?;
    let sdk = reader.evaluate_grouped_csv(&path, "body", "tone", "shop", 1, &[34, 100])?;
    assert_eq!(report["scores"], serde_json::to_value(&sdk.scores)?);
    let plain = reader.evaluate_csv(&path, "body", "tone", 3, &[34, 100])?;
    assert_eq!(sdk.input, plain.input);
    assert_eq!(sdk.active_entries, plain.active_entries);
    assert_eq!(sdk.empty_rows, 1);
    assert_eq!(report["scores"]["overall"], *overall);
    assert_eq!(
        fs::read(root.join("by-shop.svg"))?,
        fs::read(root.join("review.svg"))?
    );
    for (i, (shop, rows)) in [("a,b", empty.to_owned()), ("西", format!("{short}{last}"))]
        .into_iter()
        .enumerate()
    {
        let subset = root.join("one-shop.csv");
        fs::write(&subset, format!("{header}{rows}"))?;
        assert_eq!(sdk.scores.groups[i].group, shop);
        assert_eq!(
            sdk.scores.groups[i].scores,
            reader
                .evaluate_csv(&subset, "body", "tone", 2, &[34, 100])?
                .scores
        );
    }
    args[15] = "failed.svg";
    for (name, expected) in [
        ("tone", "different columns"),
        ("body", "different columns"),
        ("city", "missing CSV group"),
    ] {
        args[9] = name;
        reject(root, &args, expected)?;
    }
    args[9] = "shop";
    fs::write(&path, format!("{header}{short}{empty} {last}"))?;
    reject(root, &args, "data row 3")?;
    assert!(!root.join("failed.svg").exists());
    Ok(())
}
