use super::{Path, Result, check_peak_ram, exec, fs, reject, run};
use tabrivet::{Ensemble, ReviewReport};

#[test]
fn independent_ensemble_diagnostics_score_the_mean_and_publish_one_chart() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let p = dir.path();
    let iris = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/iris");
    let csv = iris.join("validation.csv");
    fs::write(p.join("pair.yaml"), "seeds: [42, 7]\n")?;
    let search = run(
        p,
        &[
            "tune",
            iris.join("binary.toml").to_str().unwrap(),
            "--grid",
            "pair.yaml",
            "--run",
            "fits",
        ],
    )?;
    let fits = &search["leaderboard"][0]["runs"];
    let paths = [0, 1].map(|i| fits[i]["model"].as_str().unwrap());
    let models = Ensemble::load(&paths.map(|path| p.join(path)))?;
    let base = &[
        "ensemble",
        csv.to_str().unwrap(),
        "--model",
        paths[0],
        "--model",
        paths[1],
        "--batch-size",
        "7",
    ][..];
    let args = |extra: &[&'static str]| [base, extra].concat();
    let pooled = models.classification_report(&csv, 7)?;
    let summary = run(p, base)?;
    assert_eq!(summary["metrics"], serde_json::to_value(&pooled.metrics)?);
    let full = run(p, &args(&["-o", "all.csv"]))?;
    let top = run(p, &args(&["--top-k", "1", "--stream", "-o", "best.csv"]))?;
    assert_eq!(top["rows"], 30);
    assert_eq!(top["stream"], true);
    assert_eq!(top["member_sha256"], full["member_sha256"]);
    let mut all = csv::Reader::from_path(p.join("all.csv"))?;
    let mut best = csv::Reader::from_path(p.join("best.csv"))?;
    let top = best
        .deserialize::<(usize, f64)>()
        .collect::<Result<Vec<_>, _>>()?;
    let full = all
        .deserialize::<(usize, f64, f64)>()
        .collect::<Result<Vec<_>, _>>()?;
    assert_eq!((top.len(), full.len()), (30, 30));
    for ((id, probability), (winner, p0, p1)) in top.into_iter().zip(full) {
        assert_eq!(id, winner);
        assert_eq!(probability.to_bits(), [p0, p1][id].to_bits());
    }
    for k in ["0", "3", "1,2"] {
        reject(p, &args(&["--top-k", k, "-o", "bad.csv"]), "top-k")?;
    }
    reject(p, &args(&["--top-k", "1"]), "add -o FILE")?;
    let detailed = run(p, &args(&["--detailed"]))?;
    assert_eq!(detailed["metrics"], serde_json::to_value(&pooled)?);
    let grouped = models.grouped_classification_report(
        &csv,
        "petal_width",
        7,
        ReviewReport::DEFAULT_PERCENTAGES,
    )?;
    let review = args(&[
        "--stream",
        "--group-by",
        "petal_width",
        "--review-chart",
        "queue.svg",
    ]);
    let report = run(p, &review)?;
    check_peak_ram(&report);
    assert_eq!(report["metrics"], serde_json::to_value(&grouped)?);
    assert_eq!(
        report["member_sha256"],
        serde_json::json!(models.member_sha256())
    );
    assert_eq!(report["stream"], true);
    assert_eq!(report["threads"], 1);
    assert_eq!(report["batch_size"], 7);
    assert_eq!(report["rows"], 30);
    for field in ["load_seconds", "evaluate_seconds", "elapsed_seconds"] {
        assert!(report[field].as_f64().unwrap() > 0.);
    }
    let svg = grouped.overall.review.as_ref().unwrap().svg()?;
    assert_eq!(fs::read_to_string(p.join("queue.svg"))?, svg);
    reject(p, &review, "choose a new output")?;
    assert_eq!(fs::read_to_string(p.join("queue.svg"))?, svg);
    let by_width = run(
        p,
        &args(&[
            "--group-by",
            "petal_width",
            "--review-percent",
            "10,50",
            "--group-chart",
            "widths.svg",
        ]),
    )?;
    assert_eq!(
        by_width["metrics"]["overall"]["review"]["budgets"][0]["percent"],
        10
    );
    assert_eq!(
        fs::read_to_string(p.join("widths.svg"))?,
        grouped.loss_svg()?
    );
    run(p, &args(&["--reliability", "confidence.svg"]))?;
    assert_eq!(
        fs::read_to_string(p.join("confidence.svg"))?,
        pooled.reliability_svg()?
    );
    for bad in [
        &["-o", "bad.csv", "--detailed"][..],
        &[
            "-o",
            "bad.csv",
            "--item",
            "species",
            "--group-by",
            "petal_width",
        ],
        &["--top-k", "1", "--group-by", "petal_width"],
        &["--top-k", "2", "--review-chart", "bad.svg"],
        &["--review-chart", "bad.svg", "--reliability", "other.svg"],
    ] {
        reject(p, &args(bad), "cannot be used with")?;
    }
    reject(
        p,
        &args(&["--review-percent", "30,10", "--review-chart", "bad.svg"]),
        "increase strictly",
    )?;
    let mut rows = fs::read_to_string(&csv)?;
    rows.push_str("6.3,2.5,4.9,1.5,2,invalid\n");
    fs::write(p.join("broken.csv"), &rows)?;
    let mut bad = args(&["--group-by", "petal_width", "--group-chart", "bad.svg"]);
    bad[1] = "broken.csv";
    let fail = exec(p, &bad)?;
    assert!(!fail.status.success() && fail.stdout.is_empty());
    // A malformed label does not affect an export. A bad feature in the
    // final batch must keep the whole file from being published.
    let mut shortlist = args(&["--top-k", "2", "-o", "unlabeled.csv"]);
    shortlist[1] = "broken.csv";
    assert_eq!(run(p, &shortlist)?["rows"], 31);
    rows.push_str("invalid,2.5,4.9,1.5,2,1\n");
    fs::write(p.join("broken.csv"), rows)?;
    *shortlist.last_mut().unwrap() = "bad.csv";
    let fail = exec(p, &shortlist)?;
    assert!(!fail.status.success() && fail.stdout.is_empty());
    for name in ["bad.csv", "bad.svg", "other.svg"] {
        assert!(!p.join(name).exists());
    }
    Ok(())
}
