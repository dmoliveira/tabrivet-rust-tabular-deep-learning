#![cfg(feature = "train")]

//! Exercise the installed interface via fresh processes, including actual crash recovery.
use anyhow::{Context, Result};
use serde_json::Value;
use std::{
    fs,
    path::Path,
    process::{Command, Output},
};
use tabrivet::{Predictor, artifact, device::Backend, metrics::Prediction};

#[path = "cli/backtest.rs"]
mod backtest;
#[path = "cli/cross_validation.rs"]
mod cross_validation;
#[path = "cli/ensemble.rs"]
mod ensemble;
#[path = "cli/grouped.rs"]
mod grouped;
#[path = "cli/run_root.rs"]
mod run_root;
#[path = "cli/search.rs"]
mod search;
#[path = "cli/search_extension.rs"]
mod search_extension;
#[cfg(not(feature = "torch"))]
#[path = "cli/shared.rs"]
mod shared;
#[path = "cli/stopping.rs"]
mod stopping;

fn exec(path: &Path, args: &[&str]) -> Result<Output> {
    Ok(Command::new(env!("CARGO_BIN_EXE_tabrivet"))
        .args(args)
        .current_dir(path)
        .output()?)
}

fn run(path: &Path, args: &[&str]) -> Result<Value> {
    let o = exec(path, args)?;
    assert!(
        o.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&o.stderr)
    );
    Ok(serde_json::from_slice(&o.stdout)?)
}

fn check_peak_ram(report: &Value) {
    if cfg!(any(target_os = "macos", target_os = "linux", windows)) {
        let bytes = report["peak_rss_bytes"].as_u64().expect("missing peak RSS");
        let mib = report["peak_rss_mib"].as_f64().expect("missing MiB");
        assert!(bytes > 0 && (bytes as f64 / 1_048_576. - mib).abs() <= 0.005001);
    } else {
        assert_eq!(report.get("peak_rss_bytes"), Some(&Value::Null));
        assert_eq!(report.get("peak_rss_mib"), Some(&Value::Null));
    }
}

fn reject(path: &Path, args: &[&str], expected: &str) -> Result<()> {
    let o = exec(path, args)?;
    let error = String::from_utf8_lossy(&o.stderr);
    assert!(
        !o.status.success() && error.contains(expected) && !error.contains("panicked"),
        "{args:?}: {error}"
    );
    Ok(())
}

#[test]
fn group_folds_preview_and_portable_ranking_split() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path();
    let base = concat!(env!("CARGO_MANIFEST_DIR"), "/examples/cars/ranking.yaml");
    let preview = run(path, &["group-folds", base])?;
    assert_eq!(preview["input"]["groups"], 32);
    assert_eq!(preview["folds"][0]["rows"], 252);
    assert!(preview.get("output").is_none());
    assert_eq!(fs::read_dir(path)?.count(), 0);
    reject(
        path,
        &["group-folds", base, "--group", "option"],
        "configured query",
    )?;
    reject(path, &["group-folds", base, "--holdout", "1"], "--output")?;
    let args = ["group-folds", base, "--holdout", "2", "-o", "part"];
    let split = run(path, &args)?;
    check_peak_ram(&split);
    assert_eq!(split["input"], preview["input"]);
    assert_eq!(split["folds"], preview["folds"]);
    assert_eq!(split["holdout"], 2);
    reject(path, &args, "choose a new directory")?;
    fs::rename(path.join("part"), path.join("moved"))?;
    let check = run(path, &["check", "moved/config.yaml"])?;
    assert_eq!(check["inputs"]["train"]["groups"], 26);
    assert_eq!(check["inputs"]["validation"]["groups"], 6);
    assert_eq!(check["inputs"]["validation"]["rows"], 216);
    let raw = run(
        path,
        &[
            "group-folds",
            "--input",
            "moved/validation.csv",
            "--group",
            "query",
            "--folds",
            "3",
            "--seed",
            "7",
        ],
    )?;
    assert_eq!(raw["input"], check["inputs"]["validation"]);
    assert_eq!(raw["folds"][0]["rows"], 72);
    Ok(())
}

#[test]
fn text_search_keeps_empty_queries_and_excludes_only_the_requested_rows() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    fs::write(
        root.join("docs.csv"),
        "id,title\na,Tea\nb,tea\nc,ice\nd,---\n",
    )?;
    let args = [
        "text", "search", "docs.csv", "--text", "title", "--top-k", "1", "-o", "out.csv",
    ];
    let report = run(root, &args)?;
    check_peak_ram(&report);
    assert_eq!(report["catalog"], report["queries"]);
    assert_eq!(report["catalog"]["rows"], 4);
    assert_eq!(report["empty_lists"], 2);
    assert_eq!(report["output_rows"], 2);
    assert_eq!(report["exclude_self"], true);
    assert_eq!(report["options"]["method"]["bm25"]["b"], 0.75);
    let hits = fs::read_to_string(root.join("out.csv"))?;
    assert!(hits.starts_with("query_index,rank,index,score\n0,1,1,"));
    assert!(hits.contains("\n1,1,0,"));
    reject(root, &args, "exists")?;
    let mut args = args.to_vec();
    args.pop();
    args.extend(["matches.csv", "--query", "q.csv", "--method", "tfidf"]);
    fs::write(root.join("q.csv"), "title\nTea\nunknown\n\n\"\"\nice\n")?;
    let report = run(root, &args)?;
    assert_eq!(report["empty_lists"], 2);
    assert_eq!(report["queries"]["rows"], 4);
    assert_eq!(
        fs::read_to_string(root.join("matches.csv"))?,
        "query_index,rank,index,score\n0,1,0,1.0\n3,1,2,1.0\n"
    );
    fs::remove_file(root.join("matches.csv"))?;
    fs::write(
        root.join("q.csv"),
        format!("title\nTea\n{}\n", "x".repeat(257)),
    )?;
    reject(root, &args, "term exceeds")?;
    assert!(!root.join("matches.csv").exists());
    args.extend(["--b", "0.5"]);
    reject(root, &args, "require BM25")?;
    assert_eq!(fs::read_to_string(root.join("out.csv"))?, hits);
    Ok(())
}

#[test]
fn candidate_csv_applies_before_selection_and_keeps_original_row_ids() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let p = dir.path();
    fs::write(
        p.join("catalog"),
        "text\ntea\ntea\ntea\ntea\niced tea\ncoffee\n",
    )?;
    fs::write(p.join("queries"), "text\ntea\nunknown\n")?;
    fs::write(p.join("ids"), "index\n2\n4\n")?;
    let one = run(
        p,
        &[
            "text", "search", "catalog", "--within", "ids", "--top-k", "1", "-o", "related",
        ],
    )?;
    assert_eq!(one["within"]["rows"], 2);
    assert_eq!(one["exclude_self"], true);
    let read = |file: &str| -> Result<Vec<(usize, usize, usize, f32)>> {
        Ok(csv::Reader::from_path(p.join(file))?
            .deserialize()
            .collect::<csv::Result<_>>()?)
    };
    let related = read("related")?;
    assert_eq!(
        related.iter().map(|r| r.2).collect::<Vec<_>>(),
        [2, 2, 4, 2, 2]
    );
    let args = [
        "text", "query", "saved", "queries", "--within", "ids", "--top-k", "2", "-o", "out",
    ];
    for method in ["bm25", "tfidf"] {
        run(
            p,
            &[
                "text", "index", "catalog", "--method", method, "-o", "saved",
            ],
        )?;
        run(p, &["text", "query", "saved", "queries", "-o", "all"])?;
        let full = read("all")?;
        let report = run(p, &args)?;
        assert_eq!(one["within"], report["within"]);
        assert_eq!(report["empty_lists"], 1);
        assert_eq!(read("out")?, [(0, 1, 2, full[2].3), (0, 2, 4, full[4].3)]);
        for file in ["saved", "all", "out"] {
            fs::remove_file(p.join(file))?;
        }
    }
    run(p, &["text", "index", "catalog", "-o", "saved"])?;
    fs::remove_file(p.join("catalog"))?;
    for (content, message) in [
        ("item\n1\n", "one candidate column"),
        ("index\n1,2\n", "one candidate ID"),
        ("index\n3\n3\n", "strictly increasing"),
        ("index\n3\n1\n", "strictly increasing"),
        ("index\n6\n", "in bounds"),
        ("index\n\"\"\n", "invalid candidate ID"),
    ] {
        fs::write(p.join("ids"), content)?;
        reject(p, &args, message)?;
        assert!(!p.join("out").exists());
    }
    fs::write(p.join("ids"), "index\n")?;
    let report = run(p, &args)?;
    assert_eq!(report["within"]["rows"], 0);
    assert_eq!(report["empty_lists"], 2);
    assert!(read("out")?.is_empty());
    Ok(())
}

#[test]
fn text_index_is_portable_and_does_not_need_the_original_catalog() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let p = dir.path();
    let csv = "id,title\n1,Tea\n2,green tea\n3,tea\n4,\n";
    fs::write(p.join("queries"), "word\nTea tea\nunknown\n\"\"\n")?;
    fs::write(p.join("same"), "title\nTea tea\nunknown\n\"\"\n")?;
    for method in ["tfidf", "bm25"] {
        fs::write(p.join("catalog"), csv)?;
        let create = [
            "text", "index", "catalog", "--text", "title", "--method", method, "-o", "saved",
        ];
        let saved = run(p, &create)?;
        check_peak_ram(&saved);
        reject(p, &create, "exists")?;
        let before = run(
            p,
            &[
                "text", "search", "catalog", "--query", "same", "--text", "title", "--method",
                method, "-o", "expected",
            ],
        )?;
        fs::remove_file(p.join("catalog"))?;
        fs::rename(p.join("saved"), p.join("moved"))?;
        let info = run(p, &["text", "inspect-index", "moved"])?;
        assert_eq!(info["catalog"], before["catalog"]);
        assert_eq!(info["documents"], 4);
        assert_eq!(info["text"], "title");
        assert_eq!(info["method"], before["options"]["method"]);
        let after = run(
            p,
            &[
                "text", "query", "moved", "queries", "--text", "word", "-o", "result",
            ],
        )?;
        assert_eq!(after["query_text"], "word");
        assert_eq!(after["empty_lists"], 2);
        assert_eq!(after["output_rows"], 3);
        for field in [
            "catalog",
            "method",
            "index_bytes",
            "content_sha256",
            "artifact_bytes",
        ] {
            assert_eq!(saved[field], info[field]);
            assert_eq!(after[field], info[field]);
        }
        let default = run(p, &["text", "query", "moved", "same", "-o", "inferred"])?;
        assert_eq!(default["queries"], before["queries"]);
        for name in ["inferred", "result"] {
            assert_eq!(fs::read(p.join("expected"))?, fs::read(p.join(name))?);
        }
        let search = ["text", "query", "moved", "same", "-o", "new"];
        reject(
            p,
            &[&search[..], &["--max-index-mib", "0"]].concat(),
            "budget",
        )?;
        reject(
            p,
            &[&search[..], &["--method", "bm25"]].concat(),
            "unexpected argument",
        )?;
        fs::write(p.join("bad"), "title\nTea\nTea,unexpected\n")?;
        reject(
            p,
            &["text", "query", "moved", "bad", "-o", "new"],
            "columns",
        )?;
        let mut bytes = fs::read(p.join("moved"))?;
        *bytes.last_mut().unwrap() = b'b';
        fs::write(p.join("moved"), bytes)?;
        reject(p, &search, "checksum")?;
        assert!(!p.join("new").exists());
        for name in ["expected", "moved", "inferred", "result"] {
            fs::remove_file(p.join(name))?;
        }
    }
    Ok(())
}

#[test]
fn text_exports_match_individual_reviews_and_leave_no_partial_results() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let config = concat!(env!("CARGO_MANIFEST_DIR"), "/examples/reviews/words.yaml");
    let model = "words.safetensors";
    let preflight = run(root, &["text", "check", config])?;
    let fit = run(root, &["text", "train", config, "-o", model])?;
    check_peak_ram(&fit);
    assert_eq!(preflight["train"], fit["train"]);
    assert_eq!(fit["train"]["class_counts"], serde_json::json!([16, 16]));
    let reader = tabrivet::text::Predictor::load(&root.join(model))?;
    let info = run(root, &["text", "inspect", model])?;
    check_peak_ram(&info);
    for key in [
        "terms",
        "labels",
        "features",
        "parameters",
        "artifact_bytes",
        "content_sha256",
    ] {
        assert_eq!(info[key], fit[key], "{key}");
    }
    assert_eq!(info["architecture"]["kind"], "logistic");
    assert_eq!(info["embedding_width"], 2);
    assert_eq!(info["parameter_bytes"], 680);
    assert_eq!(info["content_sha256"], reader.content_sha256());
    reject(root, &["inspect", model], "text inspect")?;
    let lookup_bytes = reader.vocabulary().lookup_bytes();
    assert_eq!(lookup_bytes, 8 * 84);
    assert_eq!(fit["lookup_bytes"], lookup_bytes);
    assert_eq!(preflight["lookup_bytes"], lookup_bytes);
    let docs = [
        "Slow service but excellent dumplings",
        "Delightful soup",
        "excellent",
    ];
    let input = "reviews.csv";
    fs::write(
        root.join(input),
        format!(
            "body,tone\n{},positive\n{},negative\n{},positive\n",
            docs[0], docs[1], docs[2]
        ),
    )?;
    let mut reports = Vec::new();
    for (mode, batch) in [("predict", "2"), ("embed", "1"), ("explain", "3")] {
        let file = format!("{mode}.csv");
        let mut args = vec![
            "text",
            mode,
            model,
            input,
            "--text",
            "body",
            "--batch-size",
            batch,
            "-o",
            &file,
        ];
        if mode == "explain" {
            args.extend(["--class", "positive"]);
        }
        let report = run(root, &args)?;
        check_peak_ram(&report);
        assert_eq!(report["content_sha256"], fit["content_sha256"]);
        assert_eq!(report["lookup_bytes"], lookup_bytes);
        assert_eq!(report["empty_rows"], 1);
        assert_eq!(report["input"]["rows"], 3);
        reports.push(report);
        reject(root, &args, "exists")?;
    }
    assert_eq!(reports[0]["input"], reports[2]["input"]);
    let combined = [
        "text",
        "predict",
        model,
        input,
        "--text",
        "body",
        "--batch-size",
        "2",
        "--with-embeddings",
        "-o",
        "both.csv",
    ];
    let report = run(root, &combined)?;
    for key in [
        "input",
        "labels",
        "content_sha256",
        "active_entries",
        "empty_rows",
        "output_rows",
    ] {
        assert_eq!(report[key], reports[0][key]);
    }
    // The simple labels in this fixture contain no separators or quotes.
    let preds = fs::read_to_string(root.join("predict.csv"))?;
    let vectors = fs::read_to_string(root.join("embed.csv"))?;
    let expected: String = preds
        .lines()
        .zip(vectors.lines())
        .map(|(p, v)| format!("{p},{v}\n"))
        .collect();
    assert_eq!(fs::read_to_string(root.join("both.csv"))?, expected);
    reject(root, &combined, "exists")?;
    let mut out = csv::Reader::from_path(root.join("predict.csv"))?;
    assert!(
        out.headers()?
            .iter()
            .eq(["prediction", "p_negative", "p_positive"])
    );
    let probabilities = out
        .deserialize::<(String, f32, f32)>()
        .collect::<csv::Result<Vec<_>>>()?;
    let evaluation = run(
        root,
        &[
            "text",
            "evaluate",
            model,
            input,
            "--text",
            "body",
            "--target",
            "tone",
            "--batch-size",
            "2",
            "--review-percent",
            "34,100",
            "--review-chart",
            "review.svg",
        ],
    )?;
    check_peak_ram(&evaluation);
    assert_eq!(evaluation["input"], reports[0]["input"]);
    assert_eq!(evaluation["lookup_bytes"], lookup_bytes);
    assert_eq!(evaluation["empty_rows"], 1);
    let scores = &evaluation["scores"];
    let loss = [probabilities[0].2, probabilities[1].1, probabilities[2].2]
        .into_iter()
        .map(|v| -f64::from(v).ln())
        .sum::<f64>()
        / 3.;
    assert!((scores["log_loss"].as_f64().unwrap() - loss).abs() < 1e-12);
    assert_eq!(scores["review"]["budgets"][0]["min_positives"], 1);
    assert_eq!(scores["review"]["budgets"][1]["reviewed"], 3);
    assert!(fs::read_to_string(root.join("review.svg"))?.contains("<desc"));
    grouped::text(root, model, &reader, scores)?;
    let logits = csv::Reader::from_path(root.join("embed.csv"))?
        .deserialize::<[f32; 2]>()
        .collect::<csv::Result<Vec<_>>>()?;
    for (i, doc) in docs.iter().enumerate() {
        let p = reader.predict_one(doc)?;
        let (label, negative, positive) = &probabilities[i];
        assert_eq!(p, [*negative, *positive]);
        assert_eq!(label, &reader.labels()[usize::from(positive > negative)]);
        let expected = 1. / (1. + (logits[i][0] - logits[i][1]).exp());
        assert!((expected - positive).abs() < 1e-6);
    }
    let mut seen = Vec::new();
    let mut effects = csv::Reader::from_path(root.join("explain.csv"))?;
    for record in effects.deserialize::<(usize, String, String, f32, Option<f32>, Option<f32>)>() {
        let (row, label, term, baseline, masked, difference) = record?;
        assert_eq!(label, "positive");
        assert_eq!(baseline, probabilities[row - 1].2);
        if term.is_empty() {
            assert_eq!((row, masked, difference), (2, None, None));
        } else {
            let edited = docs[row - 1].to_lowercase().replace(&term, "");
            let expected = reader.predict_one(&edited)?[1];
            assert_eq!(masked, Some(expected));
            assert_eq!(difference, Some(baseline - expected));
        }
        seen.push(row);
    }
    assert_eq!(
        seen.len() as u64,
        reports[2]["output_rows"].as_u64().unwrap()
    );
    assert!(seen.contains(&1) && seen.ends_with(&[2, 3]));
    let bad = "partial.csv";
    reject(
        root,
        &[
            "text",
            "explain",
            model,
            input,
            "--text",
            "body",
            "--class",
            "positive",
            "--max-work",
            "1",
            "-o",
            bad,
        ],
        "work units",
    )?;
    fs::write(root.join(input), "text\nexcellent\n\"truncated")?;
    reject(
        root,
        &[
            "text",
            "predict",
            model,
            input,
            "--with-embeddings",
            "--batch-size",
            "1",
            "-o",
            bad,
        ],
        "unterminated",
    )?;
    assert!(!root.join(bad).exists());
    reject(
        root,
        &[
            "text",
            "predict",
            model,
            input,
            "--batch-size",
            "1",
            "-o",
            bad,
        ],
        "unterminated",
    )?;
    assert!(!root.join(bad).exists());
    // A full first batch must not publish a chart if a later label is invalid.
    fs::write(
        root.join(input),
        "label,text\npositive,excellent\nunknown,slow\n",
    )?;
    reject(
        root,
        &[
            "text",
            "evaluate",
            model,
            input,
            "--batch-size",
            "1",
            "--reliability",
            "partial.svg",
        ],
        "unknown target label",
    )?;
    assert!(!root.join("partial.svg").exists());
    Ok(())
}

fn fixture(path: &Path) -> Result<()> {
    use std::fmt::Write;
    fs::create_dir(path.join("tables"))?;
    let mut train = String::from("x,x2,y\n");
    for i in 0..40 {
        writeln!(train, "{i},{},{}", i % 3, 3 * i - 2 * (i % 3) + 1)?;
    }
    fs::write(path.join("tables/train.csv"), train)?;
    let mut val = String::from("x2,y,x\n");
    for j in (0..40).step_by(3) {
        let x = f64::from(j) + 0.5;
        writeln!(val, "{},{},{x}", x % 3., 3. * x - 2. * (x % 3.) + 1.)?;
    }
    fs::write(path.join("tables/val.csv"), val)?;
    fs::write(
        path.join("tables/reg.toml"),
        r#"
version = 1
[data]
train = "train.csv"
validation = "val.csv"
[schema]
task = "regression"
target = "y"
features = ["x", "x2"]
[training]
batch_size = 8
shuffle_batches = 3
epochs = 4
patience = 0
checkpoint_steps = 4
"#,
    )?;
    Ok(())
}

#[test]
fn benchmark_identifies_the_loaded_fit_across_renames() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let p = dir.path();
    fixture(p)?;
    let bench = |model: &str| {
        run(
            p,
            &["benchmark", model, "tables/val.csv", "--batch-size", "8"],
        )
    };
    run(p, &["train", "tables/reg.toml", "--run", "first"])?;
    let original = "first/best.safetensors";
    let first = bench(original)?;
    let predictor = Predictor::load(&p.join(original), Backend::Cpu)?;
    assert_eq!(first["content_sha256"], predictor.content_sha256());
    drop(predictor);
    fs::rename(p.join(original), p.join("renamed.safetensors"))?;
    assert_eq!(
        bench("renamed.safetensors")?["content_sha256"],
        first["content_sha256"]
    );

    let config = p.join("tables/reg.toml");
    fs::write(
        &config,
        format!("{}\nseed = 93\n", fs::read_to_string(&config)?),
    )?;
    run(p, &["train", "tables/reg.toml", "--run", "second"])?;
    let second = bench("second/best.safetensors")?;
    assert_ne!(second["content_sha256"], first["content_sha256"]);
    assert_eq!(second["timings"]["rows"], 14);
    Ok(())
}

#[test]
fn ensemble_reuses_one_tuning_trial_and_checks_member_order() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let p = dir.path();
    fixture(p)?;
    fs::write(p.join("seeds.yaml"), "seeds: [42, 7, 123]\n")?;
    let search = run(
        p,
        &[
            "tune",
            "tables/reg.toml",
            "--grid",
            "seeds.yaml",
            "--run",
            "tuned",
        ],
    )?;
    let fits = search["leaderboard"][0]["runs"].as_array().unwrap();
    let mut args = vec!["ensemble", "tables/val.csv", "--batch-size", "5"];
    let mut hashes = vec![];
    for fit in fits {
        let model = fit["model"].as_str().unwrap();
        args.extend(["--model", model]);
        hashes.push(run(p, &["inspect", model])?["content_sha256"].clone());
    }
    assert_eq!(search["selected_model"], fits[0]["model"]);
    let report = run(p, &args)?;
    check_peak_ram(&report);
    assert_eq!(report["member_sha256"], Value::Array(hashes));
    assert_eq!(report["metrics"]["rows"], 14);
    let mut detailed = args.clone();
    detailed.push("--detailed");
    reject(p, &detailed, "binary or multiclass classifier")?;
    args.extend(["--stream", "-o", "mean.csv"]);
    let export = run(p, &args)?;
    assert_eq!(export["member_sha256"], report["member_sha256"]);
    assert_eq!(export["stream"], true);
    let mut predictions = csv::Reader::from_path(p.join("mean.csv"))?;
    let mut squared = 0.;
    for (i, value) in predictions.deserialize::<[f64; 1]>().enumerate() {
        let x = (3 * i) as f64 + 0.5;
        squared += (value?[0] - (3. * x - 2. * (x % 3.) + 1.)).powi(2);
    }
    let rmse = report["metrics"]["rmse"].as_f64().unwrap();
    assert!((rmse - (squared / 14.).sqrt()).abs() < 1e-12);
    reject(p, &args, "exists")?;
    args.extend(["--model", fits[0]["model"].as_str().unwrap()]);
    reject(p, &args, "duplicate model content")?;
    Ok(())
}

#[test]
fn ranking_ensemble_shortlists_agree_with_export_and_complete_query_metrics() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let p = dir.path();
    let shelf = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/shelf");
    let recipe = shelf.join("recommend.yaml");
    let validation = shelf.join("validation.csv");
    let input = validation.to_str().unwrap();
    fs::write(p.join("pair.yaml"), "seeds: [42, 7]\n")?;
    let search = run(
        p,
        &[
            "tune",
            recipe.to_str().unwrap(),
            "--grid",
            "pair.yaml",
            "--run",
            "visits",
        ],
    )?;
    let fits = &search["leaderboard"][0]["runs"];
    let args = &[
        "ensemble",
        input,
        "--batch-size",
        "2",
        "--model",
        fits[0]["model"].as_str().unwrap(),
        "--model",
        fits[1]["model"].as_str().unwrap(),
    ][..];
    let score = run(p, &[args, &["--top-k", "3,1,10"]].concat())?;
    check_peak_ram(&score);
    let explicit = run(p, &[args, &["--detailed", "--top-k", "3,1,10"]].concat())?;
    assert_eq!(explicit["metrics"], score["metrics"]);
    assert_eq!(score["metrics"]["groups"], 3);
    assert_eq!(score["metrics"]["at_k"][0]["k"], 1);
    let detailed = run(p, &[args, &["--detailed"]].concat())?;
    assert_eq!(
        detailed["metrics"]["at_k"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| m["k"].as_u64().unwrap())
            .collect::<Vec<_>>(),
        [1, 3, 5, 10]
    );
    reject(
        p,
        &[args, &["--group-by", "visit"]].concat(),
        "binary or multiclass classifier",
    )?;
    let export = run(p, &[args, &["--stream", "-o", "mean.csv"]].concat())?;
    assert_eq!(export["member_sha256"], score["member_sha256"]);
    assert_eq!(export["rows"], 9);
    let external = run(
        p,
        &[
            "score-ranking",
            input,
            "--group",
            "visit",
            "--target",
            "relevance",
            "--scores",
            "mean.csv",
            "--top-k",
            "1,3,10",
        ],
    )?;
    for (key, value) in score["metrics"].as_object().unwrap() {
        assert_eq!(&external[key], value);
    }
    let recommend = [
        args,
        &[
            "--stream", "--item", "title", "--top-k", "1", "-o", "top.csv",
        ],
    ]
    .concat();
    let top = run(p, &recommend)?;
    assert_eq!(top["rows"], 3);
    let mut reader = csv::Reader::from_path(&validation)?;
    let mut means = csv::Reader::from_path(p.join("mean.csv"))?;
    let mut best = std::collections::BTreeMap::new();
    for (record, score) in reader.records().zip(means.deserialize::<[f64; 1]>()) {
        let r = record?;
        let [v] = score?;
        let first = best.entry(r[0].to_owned()).or_insert((r[2].to_owned(), v));
        if v > first.1 {
            *first = (r[2].to_owned(), v);
        }
    }
    let mut output = csv::Reader::from_path(p.join("top.csv"))?;
    for row in output.deserialize::<(String, usize, String, f64)>() {
        let (id, rank, item, value) = row?;
        assert_eq!(rank, 1);
        assert_eq!(best.remove(&id), Some((item, value)));
    }
    assert!(best.is_empty());
    reject(
        p,
        &[args, &["--top-k", "1", "-o", "bad.csv"]].concat(),
        "use --item",
    )?;
    reject(
        p,
        &[
            args,
            &["--top-k", "1,3", "--item", "title", "-o", "bad.csv"],
        ]
        .concat(),
        "single --top-k",
    )?;
    reject(p, &[args, &["--item", "title"]].concat(), "--output")?;
    assert!(!p.join("bad.csv").exists());
    Ok(())
}

#[test]
fn preview_addresses_the_last_block_without_training() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let p = dir.path();
    fixture(p)?;
    let check = |batch, epoch| {
        [
            "check",
            "tables/reg.toml",
            "--preview-batch",
            batch,
            "--epoch",
            epoch,
        ]
    };
    let report = run(p, &check("5", "4"))?;
    let preview = &report["preview"];
    assert_eq!(preview["block_start"], 24);
    assert_eq!(preview["block_rows"], 16);
    assert_eq!(preview["epoch"], 4);
    assert_eq!(preview["batch"], 5);
    let other = run(p, &check("4", "4"))?;
    let mut ids: Vec<u64> = [preview, &other["preview"]]
        .into_iter()
        .flat_map(|b| {
            b["row_ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|i| i.as_u64().unwrap())
        })
        .collect();
    ids.sort_unstable();
    assert_eq!(ids, (24..40).collect::<Vec<_>>());
    reject(
        p,
        &check("18446744073709551615", "1"),
        "batch must be in 1..=5",
    )?;
    reject(p, &check("1", "0"), "epoch must be in 1..=4")?;
    reject(p, &check("1", "5"), "epoch must be in 1..=4")?;
    Ok(())
}

#[test]
fn baseline_compares_labeled_data_without_refitting_the_reference() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let p = dir.path();
    fixture(p)?;
    let first = run(p, &["baseline", "tables/reg.toml"])?;
    fs::write(p.join("incoming.csv"), "x,y,x2\n,0,1\n")?;
    let second = run(
        p,
        &["baseline", "tables/reg.toml", "--compare", "incoming.csv"],
    )?;
    assert_eq!(first["comparison"]["data"]["rows"], 14);
    assert_eq!(second["comparison"]["data"]["rows"], 1);
    assert_eq!(second["comparison"]["missing_inputs"], 1);
    assert_eq!(first["train"], second["train"]);
    assert_eq!(
        first["train"]["target"]["numeric"]["mean"],
        second["reference"]["prediction"]
    );
    assert_eq!(
        second["reference"]["rmse"],
        second["reference"]["prediction"]
    );
    fs::write(p.join("incoming.csv"), "x,x2\n0,1\n")?;
    reject(
        p,
        &["baseline", "tables/reg.toml", "--compare", "incoming.csv"],
        "missing CSV column y",
    )?;
    Ok(())
}

#[test]
fn describe_keeps_training_references_when_comparing_unlabeled_inputs() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let p = dir.path();
    fixture(p)?;
    let check = run(p, &["check", "tables/reg.toml"])?;
    let report = run(p, &["describe", "tables/reg.toml", "--correlate", "x,x2,y"])?;
    check_peak_ram(&report);
    assert_eq!(report["train"], check["inputs"]["train"]);
    assert_eq!(report["comparison"], check["inputs"]["validation"]);
    assert_eq!(
        report["numeric"][0]["train"]["mean"],
        check["profile"]["columns"][0]["mean"]
    );
    fs::write(p.join("batch.csv"), "x2,x\n,100\n2,200\n")?;
    let other = run(
        p,
        &[
            "describe",
            "tables/reg.toml",
            "--compare",
            "batch.csv",
            "--correlate",
            "x,x2,y",
            "--heatmap",
            "pairs.svg",
        ],
    )?;
    assert_eq!(other["correlations"], report["correlations"]);
    assert_eq!(other["target"], report["target"]);
    assert_eq!(other["comparison"]["rows"], 2);
    assert_eq!(other["numeric"][0]["above_train_max"], 2);
    assert_eq!(other["numeric"][1]["comparison"]["missing"], 1);
    assert_eq!(other["row_shift"]["novel_input"], 2);
    assert_eq!(other["row_shift"]["missing_input"], 1);
    let svg = fs::read_to_string(p.join("pairs.svg"))?;
    assert!(svg.contains("x and y:") && svg.contains("(40 pairs)"));
    reject(
        p,
        &[
            "describe",
            "tables/reg.toml",
            "--correlate",
            "x,y",
            "--heatmap",
            "pairs.svg",
        ],
        "exists",
    )?;
    assert_eq!(fs::read_to_string(p.join("pairs.svg"))?, svg);
    reject(
        p,
        &["describe", "tables/reg.toml", "--correlate", "x"],
        "2..32",
    )?;
    Ok(())
}

#[test]
fn vocabulary_cli_checks_training_alone_and_prints_a_partial_report_on_overflow() -> Result<()> {
    use std::fmt::Write;
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    fs::write(
        root.join("recipe.yaml"),
        "version: 1\ndata: {train: source.csv, validation: missing.csv}\nschema: {task: binary, target: y, categorical: [lane, dock], min_frequency: 3}\n",
    )?;
    let mut train = String::from("lane,dock,y\n");
    for i in 0..2048 {
        writeln!(&mut train, "L{i:05},D{i:05},{}", i % 2)?;
    }
    let path = root.join("source.csv");
    fs::write(&path, &train)?;
    let args = ["describe", "recipe.yaml", "--vocabulary"];
    let summary = run(root, &args)?;
    check_peak_ram(&summary);
    assert_eq!(summary["exact"]["levels"], 4096);
    assert_eq!(summary["columns"][1]["below_min_frequency"], 2048);
    assert_eq!(summary["columns"][1]["encoding"], "exact");
    assert!(summary.get("comparison").is_none());
    let err = exec(
        root,
        &[
            "describe",
            "recipe.yaml",
            "--vocabulary",
            "--compare",
            "source.csv",
        ],
    )?;
    assert!(!err.status.success());
    assert!(String::from_utf8_lossy(&err.stderr).contains("cannot be used with"));
    assert!(err.stdout.is_empty());

    // The next row after the over-budget key has invalid fields; it must
    // never be examined by the vocabulary report.
    train.push_str(",sensitive-token,0\ninvalid,tail,bad-label\n");
    fs::write(path, train)?;
    let out = exec(root, &args)?;
    assert!(!out.status.success());
    let partial: Value = serde_json::from_slice(&out.stdout)?;
    assert_eq!(partial["feature"], "dock");
    assert_eq!(partial["row"], 2049);
    assert_eq!(partial["exceeded"], "levels");
    assert_eq!(partial["attempted"]["levels"], 4097);
    assert_eq!(partial["partial"]["exact"]["levels"], 4096);
    assert_eq!(partial["partial"]["columns"][0]["missing_rows"], 1);
    assert_eq!(partial["largest_by_levels"][0]["name"], "lane");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("schema.hash_buckets") && stderr.contains("\"dock\": 256"));
    assert!(!stderr.contains("sensitive-token"));
    assert!(!String::from_utf8_lossy(&out.stdout).contains("sensitive-token"));
    assert_eq!(fs::read_dir(root)?.count(), 2);
    Ok(())
}

#[test]
fn category_shift_includes_rare_swaps_and_escapes_user_labels() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let p = dir.path();
    fs::write(
        p.join("data.yaml"),
        r#"version: 1
data: {train: a.csv, validation: b.csv}
schema:
  task: regression
  target: y
  categorical: ["x<&>", style]
  min_frequency: 2
"#,
    )?;
    fs::write(
        p.join("a.csv"),
        "x<&>,style,y\na,book,1\na,book,1\nb,book,1\nc,book,1\n",
    )?;
    fs::write(p.join("b.csv"), "style,x<&>\nnovel,a\nbook,b\n")?;
    let args = ["describe", "data.yaml", "--category-shift", "shift.svg"];
    let report = run(p, &args)?;
    let shift = &report["categorical"][0]["shift"];
    assert_eq!(shift["total_variation"], 0.25);
    assert_eq!(shift["encoded_total_variation"], 0.);
    assert_eq!(shift["largest"]["kind"], "level");
    assert_eq!(shift["largest"]["value"], "b");
    assert_eq!(shift["largest"]["share_change"], 0.25);
    let svg = fs::read_to_string(p.join("shift.svg"))?;
    let first = svg
        .find("style: raw 50.00%, encoded 50.00%, unseen 50.00%")
        .unwrap();
    let next = svg
        .find("x&lt;&amp;&gt;: raw 25.00%, encoded 0.00%, unseen 0.00%")
        .unwrap();
    assert!(next > first && !svg.contains("x<&>") && !svg.contains("novel"));
    reject(p, &args, "exists")?;
    assert_eq!(fs::read_to_string(p.join("shift.svg"))?, svg);
    fixture(p)?;
    reject(
        p,
        &[
            "describe",
            "tables/reg.toml",
            "--category-shift",
            "other.svg",
        ],
        "categorical input",
    )?;
    assert!(!p.join("other.svg").exists());
    Ok(())
}

#[test]
fn describe_can_plot_both_charts_in_one_scan() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let p = dir.path();
    let recipe = concat!(env!("CARGO_MANIFEST_DIR"), "/examples/bikes/poisson.yaml");
    let mut args = [
        "describe",
        recipe,
        "--correlate",
        "temp,cnt",
        "--heatmap",
        "r.svg",
        "--category-shift",
        "./r.svg",
    ];
    reject(p, &args, "distinct chart paths")?;
    assert!(!p.join("r.svg").exists());
    args[7] = "categories.svg";
    let report = run(p, &args)?;
    assert_eq!(report["correlations"][0]["pairs"], 547);
    assert_eq!(report["categorical"][2]["shift"]["largest"]["value"], "7");
    assert!(fs::read_to_string(p.join("categories.svg"))?.contains("mnth: raw 83.18%"));
    assert!(fs::read_to_string(p.join("r.svg"))?.contains("temp and cnt:"));
    args[5] = "another.svg";
    reject(p, &args, "exists")?;
    assert!(!p.join("another.svg").exists());
    Ok(())
}

fn same_tensors(a: &Path, b: &Path) -> Result<()> {
    let left = fs::read(a)?;
    let right = fs::read(b)?;
    let contents = |buffer: &[u8]| -> Result<(Value, Vec<u8>)> {
        let header_size = u64::from_le_bytes(buffer[..8].try_into()?) as usize;
        Ok((
            serde_json::from_slice(&buffer[8..header_size + 8])?,
            buffer[8 + header_size..].to_vec(),
        ))
    };
    let (meta_a, data_a) = contents(&left)?;
    let (meta_b, data_b) = contents(&right)?;
    assert_eq!(meta_a, meta_b);
    assert!(data_a == data_b, "tensor bytes differ");
    Ok(())
}

fn compare_restart(device: &str) -> Result<()> {
    let dir = tempfile::tempdir()?;
    let p = dir.path();
    fixture(p)?;
    let check = run(p, &["check", "tables/reg.toml"])?;
    assert_eq!(check["inputs"]["train"]["rows"], 40);
    let full = run(
        p,
        &[
            "train",
            "tables/reg.toml",
            "--run",
            "full",
            "--device",
            device,
        ],
    )?;
    assert_eq!(full["updates"], 20);
    assert!(full["best"]["metrics"]["r2"].as_f64().unwrap() > 0.5);
    let part = run(
        p,
        &[
            "train",
            "tables/reg.toml",
            "--run",
            "part",
            "--max-steps",
            "7",
            "--device",
            device,
        ],
    )?;
    assert_eq!(part["updates"], 7);
    assert_eq!(part["rows_in_epoch"], 16);
    assert_eq!(part["status"], "paused");
    let end = run(p, &["resume", "part"])?;
    for report in [&full, &part, &end] {
        check_peak_ram(report);
    }
    let events = fs::read_to_string(p.join("part/metrics.jsonl"))?;
    let mut stops = Vec::new();
    for line in events.lines() {
        let event: Value = serde_json::from_str(line)?;
        if matches!(
            event["event"].as_str(),
            Some("checkpoint" | "epoch" | "stop")
        ) {
            let peak = event.get("peak_rss_bytes").context("missing peak RSS")?;
            if event["event"] == "stop" {
                stops.push(peak.clone());
            } else if cfg!(any(target_os = "macos", target_os = "linux", windows)) {
                assert!(peak.as_u64().is_some_and(|n| n > 0));
            }
        }
    }
    assert_eq!(
        stops,
        [
            part["peak_rss_bytes"].clone(),
            end["peak_rss_bytes"].clone()
        ]
    );
    assert_eq!(end["updates"], 20);
    assert_eq!(end["rows_this_invocation"], 104);
    assert_eq!(end["best"], full["best"]);
    assert_eq!(end["last"], full["last"]);
    assert_eq!(end["device"], device);
    for file in ["best.safetensors", "latest.safetensors"] {
        same_tensors(&p.join("full").join(file), &p.join("part").join(file))?;
    }
    let m = "part/best.safetensors";
    let bench = run(p, &["benchmark", m, "tables/val.csv", "--batch-size", "8"])?;
    check_peak_ram(&bench["timings"]);
    assert_eq!(bench["timings"]["rows"], 14);
    let validation = run(
        p,
        &[
            "evaluate",
            m,
            "tables/val.csv",
            "--batch-size",
            "8",
            "--device",
            device,
        ],
    )?;
    assert_eq!(validation, end["best"]["metrics"]);
    let result = run(
        p,
        &["predict", m, "tables/val.csv", "--output", "results.csv"],
    )?;
    assert_eq!(result["rows"], 14);
    let predictor = Predictor::load(&p.join(m), Backend::Cpu)?;
    let prediction = predictor.predict(&[Some(0.5), Some(0.5)])?;
    let Prediction::Regression { prediction } = prediction else {
        unreachable!()
    };
    let first: f64 = fs::read_to_string(p.join("results.csv"))?
        .lines()
        .nth(1)
        .context("no output")?
        .parse()?;
    assert!((first - prediction).abs() < 1e-4);
    let rows = [[Some(0.5), Some(0.5)], [None, Some(1.)], [Some(-1.), None]];
    let batch = predictor.predict_batch(&rows)?;
    assert_eq!(rows.len(), batch.len());
    for (row, item) in rows.iter().zip(batch) {
        let Prediction::Regression { prediction: one } = predictor.predict(row)? else {
            unreachable!()
        };
        let Prediction::Regression { prediction: many } = item else {
            unreachable!()
        };
        assert!((one - many).abs() < 1e-4);
    }
    assert!(predictor.predict_batch(&rows[..0]).is_err());
    assert!(predictor.predict_batch(&[[None]]).is_err());
    assert!(predictor.predict(&[Some(f32::INFINITY), None]).is_err());
    let again = run(p, &["resume", "part"])?;
    assert_eq!(again["rows_this_invocation"], 0);
    let extended = run(p, &["resume", "part", "--epochs", "5"])?;
    assert_eq!(extended["updates"], 25);
    let warm = run(
        p,
        &[
            "train",
            "tables/reg.toml",
            "--from",
            m,
            "--run",
            "other",
            "--max-steps",
            "1",
        ],
    )?;
    assert_eq!(warm["updates"], 1);
    for line in fs::read_to_string(p.join("part/metrics.jsonl"))?.lines() {
        assert!(serde_json::from_str::<Value>(line)?["event"].is_string());
    }
    Ok(())
}

#[test]
fn seven_plus_thirteen_matches_twenty() -> Result<()> {
    compare_restart("cpu")
}

#[test]
fn scoring_matches_training_despite_ambient_thread_settings() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let p = dir.path();
    fixture(p)?;
    let training = run(p, &["train", "tables/reg.toml", "--run", "model"])?;
    let mut args = vec![
        "evaluate",
        "model/best.safetensors",
        "tables/val.csv",
        "--batch-size",
        "8",
    ];
    let scored = Command::new(env!("CARGO_BIN_EXE_tabrivet"))
        .current_dir(p)
        .args(&args)
        .env("OMP_NUM_THREADS", "4")
        .env("MKL_NUM_THREADS", "4")
        .output()?;
    assert!(
        scored.status.success(),
        "{}",
        String::from_utf8_lossy(&scored.stderr)
    );
    let metrics: Value = serde_json::from_slice(&scored.stdout)?;
    assert_eq!(metrics, training["best"]["metrics"]);
    args.extend(["--threads", "1"]);
    assert_eq!(metrics, run(p, &args)?);
    args.pop();
    for number in ["0", "257"] {
        args.push(number);
        reject(p, &args, "--threads")?;
        args.pop();
    }
    Ok(())
}

#[cfg(feature = "torch")]
#[test]
#[ignore = "requires a working Apple MPS runtime"]
fn mps_restart() -> Result<()> {
    compare_restart("mps")
}

#[cfg(feature = "torch")]
#[test]
#[ignore = "requires a CUDA-enabled LibTorch installation and GPU"]
fn cuda_restart() -> Result<()> {
    compare_restart("cuda")
}

#[test]
fn killed_process_resumes_from_the_last_committed_update() -> Result<()> {
    use std::{
        io::{BufRead, BufReader},
        process::Stdio,
    };
    let dir = tempfile::tempdir()?;
    let p = dir.path();
    fixture(p)?;
    let config = p.join("tables/reg.toml");
    fs::write(
        &config,
        fs::read_to_string(&config)?.replace("epochs = 4", "epochs = 1000"),
    )?;
    let mut worker = Command::new(env!("CARGO_BIN_EXE_tabrivet"))
        .current_dir(p)
        .args(["train", "tables/reg.toml", "--run", "interrupted"])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()?;
    let stderr = worker.stderr.take().context("missing child stderr")?;
    let mut progress = BufReader::new(stderr).lines();
    let saved = progress.any(|line| line.is_ok_and(|line| line.starts_with("saved update ")));
    // Kill the child we own without invoking its graceful interrupt handler.
    let killed = worker.kill();
    let status = worker.wait()?;
    killed?;
    assert!(saved && !status.success());
    let previous = run(p, &["inspect", "interrupted/latest.safetensors"])?;
    let committed = previous["progress"]["updates"]
        .as_u64()
        .context("missing step")?;
    assert!(committed >= 4);
    let resumed = run(p, &["resume", "interrupted", "--max-steps", "13"])?;
    assert_eq!(resumed["updates"], committed + 13);
    let steps = (committed + 13).to_string();
    run(
        p,
        &[
            "train",
            "tables/reg.toml",
            "--run",
            "reference",
            "--max-steps",
            &steps,
        ],
    )?;
    for name in ["latest.safetensors", "best.safetensors"] {
        same_tensors(
            &p.join("reference").join(name),
            &p.join("interrupted").join(name),
        )?;
    }
    Ok(())
}

#[test]
fn fine_tuning_reuses_fitted_transforms_and_starts_a_new_history() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let p = dir.path();
    fixture(p)?;
    run(p, &["train", "tables/reg.toml", "--run", "source"])?;
    let model = "source/best.safetensors";
    let original = run(p, &["inspect", model])?;
    let source = fs::read(p.join(model))?;
    fs::write(p.join("tables/train.csv"), "x,x2,y\n50,1,149\n55,0,166\n")?;
    let config = p.join("tables/reg.toml");
    let settings = format!("{}\nlearning_rate = 0.0001\n", fs::read_to_string(&config)?);
    fs::write(&config, &settings)?;
    let fresh = run(p, &["check", "tables/reg.toml"])?;
    assert_ne!(fresh["profile"]["columns"], original["profile"]["columns"]);
    run(
        p,
        &[
            "train",
            "tables/reg.toml",
            "--run",
            "adapted",
            "--from",
            model,
            "--max-steps",
            "1",
        ],
    )?;
    let warm = run(p, &["inspect", "adapted/latest.safetensors"])?;
    assert_eq!(warm["profile"], original["profile"]);
    assert_eq!(warm["progress"]["settings"]["learning_rate"], 0.0001);
    assert_eq!(warm["progress"]["inputs"], fresh["inputs"]);
    assert_eq!(warm["progress"]["updates"], 1);
    assert_eq!(warm["progress"]["completed_epochs"], 1);
    // A fine-tuning window can have a completely missing column. Only a
    // fresh fit would need to estimate a replacement mean from these rows.
    fs::write(p.join("tables/train.csv"), "x,x2,y\n50,,149\n55,,166\n")?;
    reject(p, &["check", "tables/reg.toml"], "no observed values")?;
    let checked = run(p, &["check", "tables/reg.toml", "--from", model])?;
    assert_eq!(checked["profile"], original["profile"]);
    run(
        p,
        &[
            "train",
            "tables/reg.toml",
            "--run",
            "window",
            "--from",
            model,
        ],
    )?;
    let window = run(p, &["inspect", "window/latest.safetensors"])?;
    assert_eq!(window["progress"]["inputs"], checked["inputs"]);
    // A shape mismatch should be reported before scanning training data.
    fs::write(p.join("tables/train.csv"), "invalid\n")?;
    fs::write(
        &config,
        settings.replace("[training]", "[model]\nwidth = 8\n[training]"),
    )?;
    reject(
        p,
        &[
            "train",
            "tables/reg.toml",
            "--run",
            "incompatible",
            "--from",
            model,
        ],
        "warm-start schema or model differs",
    )?;
    assert!(!p.join("incompatible").exists());
    assert_eq!(source, fs::read(p.join(model))?);
    Ok(())
}

#[test]
fn corrupt_latest_falls_back_without_losing_the_backup() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let p = dir.path();
    fixture(p)?;
    run(p, &["train", "tables/reg.toml", "--run", "good"])?;
    run(
        p,
        &[
            "train",
            "tables/reg.toml",
            "--run",
            "broken",
            "--max-steps",
            "7",
        ],
    )?;
    fs::write(p.join("broken/latest.safetensors"), b"interrupted")?;
    fs::remove_file(p.join("broken/best.safetensors"))?;
    let report = run(p, &["resume", "broken"])?;
    assert_eq!(report["recovered_previous"], true);
    assert_eq!(report["rows_this_invocation"], 120);
    for file in ["latest.safetensors", "best.safetensors"] {
        same_tensors(&p.join("good").join(file), &p.join("broken").join(file))?;
    }
    // Even a verified model cannot replace the optimizer and cursor. A
    // misplaced inference bundle must take the same recovery path.
    fs::copy(
        p.join("broken/best.safetensors"),
        p.join("broken/latest.safetensors"),
    )?;
    let report = run(p, &["resume", "broken"])?;
    assert_eq!(report["recovered_previous"], true);
    same_tensors(
        &p.join("good/latest.safetensors"),
        &p.join("broken/latest.safetensors"),
    )?;
    for file in ["latest.safetensors", "previous.safetensors"] {
        fs::write(p.join("broken").join(file), b"unusable")?;
    }
    reject(p, &["resume", "broken"], "no usable checkpoint")
}

#[test]
fn resume_keeps_complete_events_and_repairs_only_a_partial_tail() -> Result<()> {
    use std::io::Write;
    let dir = tempfile::tempdir()?;
    let p = dir.path();
    fixture(p)?;
    run(
        p,
        &[
            "train",
            "tables/reg.toml",
            "--run",
            "run",
            "--max-steps",
            "2",
        ],
    )?;
    let log = p.join("run/metrics.jsonl");
    let prefix = fs::read_to_string(&log)?;
    fs::OpenOptions::new()
        .append(true)
        .open(&log)?
        .write_all(b"{\"event\"")?;
    run(p, &["resume", "run", "--max-steps", "1"])?;
    let repaired = fs::read_to_string(&log)?;
    assert!(repaired.starts_with(&prefix));
    let repair: Value = serde_json::from_str(repaired[prefix.len()..].lines().next().unwrap())?;
    assert_eq!(repair["event"], "log_repaired");
    assert_eq!(repair["discarded_bytes"], 8);
    // An intact last object without its newline is still a committed event.
    fs::write(&log, repaired.trim_end())?;
    run(p, &["resume", "run"])?;
    let contents = fs::read_to_string(&log)?;
    assert!(contents.starts_with(&repaired));
    let preview = run(p, &["preview-stopping", "run"])?;
    assert_eq!(preview["previews"][0]["completed_epochs"], 4);
    for line in contents.lines() {
        assert!(serde_json::from_str::<Value>(line)?["event"].is_string());
    }
    Ok(())
}

#[test]
fn refuses_changed_inputs_writers_and_overwrites() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let p = dir.path();
    fixture(p)?;
    run(
        p,
        &[
            "train",
            "tables/reg.toml",
            "--run",
            "run",
            "--max-steps",
            "5",
        ],
    )?;
    let file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(p.join("run/run.lock"))?;
    file.lock()?;
    reject(p, &["resume", "run"], "already in use")?;
    drop(file);
    reject(
        p,
        &["train", "tables/reg.toml", "--run", "run"],
        "already exists",
    )?;
    let model = "run/best.safetensors";
    assert!(artifact::inspect(&p.join(model))?.header.progress.is_none());
    let info = run(p, &["inspect", model])?;
    assert_eq!(info["content_sha256"].as_str().unwrap().len(), 64);
    assert_eq!(info["profile"]["schema"]["task"], "regression");
    reject(
        p,
        &["predict", model, "tables/val.csv", "-o", "tables/train.csv"],
        "exists",
    )?;
    fs::write(p.join("bad.csv"), "x,x2\n1,1\n2,no\n")?;
    reject(
        p,
        &[
            "predict",
            model,
            "bad.csv",
            "-o",
            "out.csv",
            "--batch-size",
            "1",
        ],
        "finite number",
    )?;
    assert!(!p.join("out.csv").exists());
    let path = p.join("tables/train.csv");
    let original = fs::read(&path)?;
    fs::write(&path, b"x,x2,y\n1,1,2\n")?;
    reject(p, &["resume", "run"], "training data changed")?;
    fs::write(path, original)?;
    let config = p.join("run/config.toml");
    fs::write(
        &config,
        fs::read_to_string(&config)?.replace("seed = 42", "seed = 43"),
    )?;
    reject(p, &["resume", "run"], "config differs")
}

#[test]
fn tuning_uses_paired_validation_means_and_protects_the_test_split() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let p = dir.path();
    fixture(p)?;
    let args = [
        "tune",
        "tables/reg.toml",
        "--grid",
        "grid.yaml",
        "--run",
        "search",
    ];
    for (spec, expected) in [
        ("width: [8, 8]", "duplicate width"),
        ("shuffle_batches: [3, 3]", "duplicate shuffle_batches"),
        ("shuffle_batches: [2, 0]", "shuffle_batches must be"),
        (
            "batch_size: [8, 65536]\nshuffle_batches: [64, 65]",
            "shuffle buffer exceeds 64 MiB",
        ),
        ("seeds: []", "seeds cannot be empty"),
        ("huber_delta: [null, null]", "duplicate huber_delta"),
        (
            "target_scaling: [robust, robust]",
            "duplicate target_scaling",
        ),
        ("huber_delta: [null, 0]", "huber_delta requires regression"),
        ("width: [8, 0]", "model width"),
        ("seeds: [1, 2]\ntest: missing.csv", "invalid YAML"),
        ("drop_features: [[], [y]]", "unique names from the base"),
        ("drop_features: [[x, x], []]", "unique names from the base"),
        ("drop_features: [[x, x2], []]", "provide 1 to"),
        ("drop_features: [[], []]", "duplicate drop_features"),
        (
            "width: [8,16,32,64,128]\nblocks: [0,1,2,3,4]\nseeds: [1,2,3,4,5,6,7,8,9,10,11]",
            "256 fits",
        ),
    ] {
        fs::write(p.join("grid.yaml"), spec)?;
        reject(p, &args, expected)?;
        assert!(!p.join("search").exists());
    }
    fs::write(
        p.join("grid.yaml"),
        "width: [8, 16]\ndropout: [0, 0.2]\nshuffle_batches: [2, 5]\nseeds: [99, 7]\n",
    )?;
    // Only train and validation exist. The runner cannot depend on a test set.
    let report = run(p, &args)?;
    assert_eq!(
        report,
        serde_json::from_slice::<Value>(&fs::read(p.join("search/report.json"))?)?
    );
    assert_eq!(report["metric"], "rmse");
    check_peak_ram(&report);
    let trials = report["leaderboard"].as_array().unwrap();
    assert_eq!(trials.len(), 8);
    let mut last = 0.;
    for trial in trials {
        let blocks = trial["training"]["shuffle_batches"].as_u64().unwrap();
        assert!(matches!(blocks, 2 | 5));
        assert_eq!(trial["buffers"]["shuffle_bytes"], blocks * 8 * 16);
        assert_eq!(trial["buffers"]["batch_bytes"], 8 * 5 * 4);
        let mut scores = Vec::new();
        for (i, seed) in [99, 7].into_iter().enumerate() {
            let fit = &trial["runs"][i];
            assert_eq!(fit["seed"], seed);
            let score = run(
                p,
                &[
                    "evaluate",
                    fit["model"].as_str().unwrap(),
                    "tables/val.csv",
                    "--batch-size",
                    "8",
                ],
            )?;
            assert_eq!(score["rmse"], fit["score"]);
            assert_eq!(score["mae"], fit["metrics"]["mae"]);
            assert_eq!(score["r2"], fit["metrics"]["r2"]);
            assert!(fit["elapsed_seconds"].as_f64().unwrap() >= 0.);
            scores.push(score["rmse"].as_f64().unwrap());
        }
        let mean = (scores[0] + scores[1]) * 0.5;
        assert!(mean >= last);
        assert_eq!(trial["mean_score"], mean);
        assert!(
            (trial["stddev"].as_f64().unwrap() - (scores[0] - scores[1]).abs() * 0.5).abs() < 1e-10
        );
        last = mean;
    }
    assert_eq!(report["selected_model"], trials[0]["runs"][0]["model"]);
    let selected = tabrivet::Config::load(&p.join("search/selected.yaml"))?;
    assert_eq!(selected.training.seed, 99);
    assert_eq!(
        trials[0]["training"]["shuffle_batches"],
        selected.training.shuffle_batches
    );
    let replay = run(p, &["train", "search/selected.yaml", "--run", "repeat"])?;
    assert_eq!(replay["buffers"], trials[0]["buffers"]);
    assert_eq!(
        replay["best"]["metrics"]["rmse"],
        trials[0]["runs"][0]["score"]
    );
    reject(p, &args, "choose a new tuning directory")
}

#[test]
fn huber_resumes_exactly_and_competes_with_squared_error_on_rmse() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let p = dir.path();
    fixture(p)?;
    let mut base = tabrivet::Config::load(&p.join("tables/reg.toml"))?;
    base.training.huber_delta = Some(0.5);
    base.write_new(&p.join("robust.yaml"))?;
    fs::write(p.join("grid.yaml"), "huber_delta: [null, 0.5]\n")?;
    let report = run(
        p,
        &[
            "tune",
            "robust.yaml",
            "--grid",
            "grid.yaml",
            "--run",
            "search",
        ],
    )?;
    assert_eq!(report["metric"], "rmse");
    let trials = report["leaderboard"].as_array().unwrap();
    assert_eq!(trials.len(), 2);
    assert_ne!(trials[0]["mean_score"], trials[1]["mean_score"]);
    for trial in trials {
        let huber = trial["number"] == 2;
        assert_eq!(
            trial["training"]["huber_delta"].as_f64(),
            huber.then_some(0.5)
        );
        let expected = &trial["runs"][0];
        let scores = run(
            p,
            &[
                "evaluate",
                expected["model"].as_str().unwrap(),
                "tables/val.csv",
                "--batch-size",
                "8",
            ],
        )?;
        assert_eq!(scores["rmse"], trial["mean_score"]);
    }
    let selected = tabrivet::Config::load(&p.join("search/selected.yaml"))?;
    assert_eq!(
        selected.training.huber_delta,
        trials[0]["training"]["huber_delta"].as_f64()
    );
    run(
        p,
        &["train", "robust.yaml", "--run", "part", "--max-steps", "7"],
    )?;
    run(p, &["resume", "part"])?;
    for name in ["best.safetensors", "latest.safetensors"] {
        same_tensors(
            &p.join("part").join(name),
            &p.join("search/trial-002/seed-42").join(name),
        )?;
    }
    Ok(())
}

#[test]
fn huber_cutoff_uses_the_frozen_robust_scale_through_recovery() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let p = dir.path();
    fixture(p)?;
    let mut cfg = tabrivet::Config::load(&p.join("tables/reg.toml"))?;
    cfg.schema.target_scaling = tabrivet::TargetScaling::Robust;
    cfg.training.epochs = 1;
    cfg.write_new(&p.join("source.yaml"))?;
    let source = run(p, &["train", "source.yaml", "--run", "source"])?;
    assert!(source.get("huber").is_none());
    let model = "source/best.safetensors";
    let scale = Predictor::load(&p.join(model), Backend::Cpu)?
        .profile()
        .target
        .std;

    // Change the label spread and leave three batches before the first validation.
    let mut rows = String::from("x,x2,y\n");
    for i in 0..24 {
        rows.push_str(&format!("{i},{},{}\n", i % 3, 45 + i));
    }
    fs::write(&cfg.data.train, rows)?;
    cfg.training.checkpoint_steps = 1;
    cfg.training.huber_cutoff = Some(scale / 2.);
    cfg.write_new(&p.join("raw.yaml"))?;
    let expected = serde_json::json!({"delta": 0.5, "cutoff": scale / 2.});
    let checked = run(p, &["check", "raw.yaml", "--from", model])?;
    assert_eq!(checked["huber"], expected);
    let paused = run(
        p,
        &[
            "train",
            "raw.yaml",
            "--from",
            model,
            "--run",
            "raw",
            "--max-steps",
            "2",
        ],
    )?;
    assert_eq!(paused["huber"], expected);
    fs::write(p.join("raw/latest.safetensors"), b"interrupted")?;
    let resumed = run(p, &["resume", "raw"])?;
    assert_eq!(resumed["recovered_previous"], true);
    assert_eq!(resumed["huber"], expected);

    cfg.training.huber_cutoff = None;
    cfg.training.huber_delta = Some(0.5);
    cfg.write_new(&p.join("scaled.yaml"))?;
    let scaled = run(
        p,
        &["train", "scaled.yaml", "--from", model, "--run", "scaled"],
    )?;
    assert_eq!(scaled["huber"], expected);
    same_tensors(
        &p.join("raw/best.safetensors"),
        &p.join("scaled/best.safetensors"),
    )
}

#[test]
fn cutoff_grid_reports_target_units_and_replays_the_selected_loss() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let p = dir.path();
    fixture(p)?;
    let mut cfg = tabrivet::Config::load(&p.join("tables/reg.toml"))?;
    cfg.training.epochs = 1;
    cfg.training.huber_delta = Some(0.5);
    cfg.write_new(&p.join("base.yaml"))?;
    fs::write(p.join("grid.yaml"), "huber_cutoff: [null, 1]\n")?;
    let report = run(
        p,
        &[
            "tune",
            "base.yaml",
            "--grid",
            "grid.yaml",
            "--run",
            "search",
        ],
    )?;
    let trials = report["leaderboard"].as_array().unwrap();
    assert_eq!(trials.len(), 2);
    for trial in trials {
        if trial["number"] == 1 {
            assert!(trial.get("huber").is_none());
        } else {
            let path = trial["runs"][0]["model"].as_str().unwrap();
            let model = Predictor::load(&p.join(path), Backend::Cpu)?;
            assert_eq!(trial["huber"]["cutoff"], 1.);
            assert_eq!(trial["huber"]["delta"], 1. / model.profile().target.std);
        }
    }
    let selected = run(p, &["check", "search/selected.yaml"])?;
    assert_eq!(selected.get("huber"), trials[0].get("huber"));
    Ok(())
}

#[test]
fn regression_grid_freezes_the_selected_scale_and_rejects_a_changed_resume_mode() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let p = dir.path();
    fixture(p)?;
    let mut base = tabrivet::Config::load(&p.join("tables/reg.toml"))?;
    base.schema.target_scaling = tabrivet::TargetScaling::Robust;
    base.training.huber_delta = Some(0.25);
    base.write_new(&p.join("robust.yaml"))?;
    let checked = run(p, &["check", "robust.yaml"])?;
    check_peak_ram(&checked);
    assert!(checked["elapsed_seconds"].as_f64().unwrap() > 0.);
    assert_eq!(checked["target_quartiles"]["median"], 56.5);
    assert_eq!(checked["profile"]["target"]["mean"], 56.5);
    fs::write(
        p.join("grid.yaml"),
        "target_scaling: [standard, robust]\nseeds: [42, 7]\n",
    )?;
    let report = run(
        p,
        &[
            "tune",
            "robust.yaml",
            "--grid",
            "grid.yaml",
            "--run",
            "grid",
        ],
    )?;
    let board = report["leaderboard"].as_array().unwrap();
    assert_eq!(board.len(), 2);
    for trial in board {
        let robust = trial["number"] == 2;
        assert_eq!(
            trial["target_scaling"],
            if robust { "robust" } else { "standard" }
        );
        for fit in trial["runs"].as_array().unwrap() {
            let model = Predictor::load(&p.join(fit["model"].as_str().unwrap()), Backend::Cpu)?;
            assert_eq!(
                model.profile().schema.target_scaling == tabrivet::TargetScaling::Robust,
                robust
            );
            assert_eq!(
                model.evaluate(&base.data.validation, 8)?.score(),
                fit["score"]
            );
        }
    }
    let selected = tabrivet::Config::load(&p.join("grid/selected.yaml"))?;
    assert_eq!(
        serde_json::to_value(selected.schema.target_scaling)?,
        board[0]["target_scaling"]
    );
    assert_eq!(selected.training.seed, 42);
    let model = "grid/trial-002/seed-42/best.safetensors";
    reject(
        p,
        &["check", "tables/reg.toml", "--from", model],
        "warm-start schema",
    )?;
    run(
        p,
        &["train", "robust.yaml", "--run", "split", "--max-steps", "7"],
    )?;
    let recipe = p.join("split/config.toml");
    let text = fs::read_to_string(&recipe)?;
    fs::write(
        &recipe,
        text.replace(
            "target_scaling = \"robust\"",
            "target_scaling = \"standard\"",
        ),
    )?;
    reject(p, &["resume", "split"], "config differs")?;
    fs::write(recipe, text)?;
    run(p, &["resume", "split"])?;
    for file in ["latest.safetensors", "best.safetensors"] {
        same_tensors(
            &p.join("split").join(file),
            &p.join("grid/trial-002/seed-42").join(file),
        )?;
    }
    Ok(())
}

#[test]
fn hash_buckets_override_numeric_inference_and_freeze_across_restarts() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let p = dir.path();
    fixture(p)?;
    let initialized = run(
        p,
        &[
            "init",
            "tables/buckets.yaml",
            "--infer",
            "--target",
            "y",
            "--validation",
            "val.csv",
            "--hash-buckets",
            "x=13",
            "--hash-buckets",
            "x2=5",
        ],
    )?;
    assert_eq!(initialized["schema"]["features"], serde_json::json!([]));
    assert_eq!(
        initialized["schema"]["categorical"],
        serde_json::json!(["x", "x2"])
    );
    reject(
        p,
        &[
            "init",
            "dup.yaml",
            "--hash-buckets",
            "x=4",
            "--hash-buckets",
            "x=5",
        ],
        "duplicate hash_buckets",
    )?;
    let mut cfg = tabrivet::Config::load(&p.join("tables/buckets.yaml"))?;
    cfg.training = tabrivet::Config::load(&p.join("tables/reg.toml"))?.training;
    cfg.training.dropout = 0.2;
    cfg.write_new(&p.join("buckets.toml"))?;
    let full = run(p, &["train", "buckets.toml", "--run", "full"])?;
    let paused = run(
        p,
        &["train", "buckets.toml", "--run", "part", "--max-steps", "7"],
    )?;
    assert_eq!(paused["status"], "paused");
    let config = p.join("part/config.toml");
    let before = fs::read_to_string(&config)?;
    fs::write(&config, before.replace("x = 13", "x = 12"))?;
    reject(p, &["resume", "part"], "config differs")?;
    fs::write(&config, before)?;
    let end = run(p, &["resume", "part"])?;
    assert_eq!(full["best"], end["best"]);
    for file in ["best.safetensors", "latest.safetensors"] {
        same_tensors(&p.join("full").join(file), &p.join("part").join(file))?;
    }
    let model = "full/best.safetensors";
    let frozen = run(p, &["check", "buckets.toml", "--from", model])?;
    assert_eq!(frozen["profile"]["schema"], initialized["schema"]);
    cfg.schema.hash_buckets.insert("x".into(), 12);
    cfg.write_new(&p.join("changed.yaml"))?;
    reject(
        p,
        &["check", "changed.yaml", "--from", model],
        "schema or model differs",
    )
}

#[test]
fn piecewise_init_inspection_and_resume_use_the_saved_numeric_layout() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let p = dir.path();
    fixture(p)?;
    let init = run(
        p,
        &[
            "init",
            "tables/ramps.yaml",
            "--infer",
            "--target",
            "y",
            "--validation",
            "val.csv",
            "--piecewise-bins",
            "x=5",
            "--hash-buckets",
            "x2=7",
        ],
    )?;
    assert_eq!(init["schema"]["features"], serde_json::json!(["x"]));
    assert_eq!(init["schema"]["piecewise_bins"]["x"], 5);
    reject(
        p,
        &[
            "init",
            "dup.yaml",
            "--piecewise-bins",
            "x=4",
            "--piecewise-bins",
            "x=5",
        ],
        "duplicate piecewise_bins",
    )?;
    let mut c = tabrivet::Config::load(&p.join("tables/ramps.yaml"))?;
    c.training = tabrivet::Config::load(&p.join("tables/reg.toml"))?.training;
    c.training.dropout = 0.2;
    c.write_new(&p.join("ramps.toml"))?;
    let check = run(p, &["check", "ramps.toml"])?;
    assert_eq!(check["piecewise_spill_bytes"], 0);
    let layout = &check["piecewise_layout"];
    assert_eq!(
        layout["columns"][0],
        serde_json::json!({
            "name":"x", "requested":5, "start":0, "width":5, "missing":5
        })
    );
    let full = run(p, &["train", "ramps.toml", "--run", "all"])?;
    let model = "all/best.safetensors";
    let info = run(p, &["inspect", model])?;
    assert_eq!(info["profile"], check["profile"]);
    assert_eq!(&info["piecewise_layout"], layout);
    let paused = run(
        p,
        &["train", "ramps.toml", "--run", "part", "--max-steps", "7"],
    )?;
    assert_eq!(paused["status"], "paused");
    let saved = p.join("part/config.toml");
    let text = fs::read_to_string(&saved)?;
    fs::write(&saved, text.replace("x = 5", "x = 4"))?;
    reject(p, &["resume", "part"], "config differs")?;
    fs::write(&saved, text)?;
    let continued = run(p, &["resume", "part"])?;
    assert_eq!(continued["best"], full["best"]);
    for file in ["latest.safetensors", "best.safetensors"] {
        same_tensors(&p.join("all").join(file), &p.join("part").join(file))?;
    }
    fs::write(p.join("tables/train.csv"), "x,x2,y\n90,1,2\n95,0,3\n")?;
    let fresh = run(p, &["check", "ramps.toml"])?;
    assert_ne!(
        fresh["profile"]["piecewise_edges"],
        info["profile"]["piecewise_edges"]
    );
    let frozen = run(p, &["check", "ramps.toml", "--from", model])?;
    assert!(frozen.get("piecewise_spill_bytes").is_none());
    assert_eq!(frozen["profile"], info["profile"]);
    run(
        p,
        &["train", "ramps.toml", "--from", model, "--run", "window"],
    )?;
    let adapted = run(p, &["inspect", "window/latest.safetensors"])?;
    assert_eq!(adapted["profile"], info["profile"]);
    Ok(())
}

#[test]
fn paired_feature_search_preserves_roles_and_replays_the_selected_schema() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let p = dir.path();
    fixture(p)?;
    let recipe = p.join("tables/reg.toml");
    let mut base = tabrivet::Config::load(&recipe)?;
    base.schema.features.pop();
    base.schema.categorical = vec!["x2".into()];
    base.schema.hash_buckets.insert("x2".into(), 7);
    base.schema.piecewise_bins.insert("x".into(), 4);
    base.schema.min_frequency = Some(2);
    base.training.epochs = 2;
    let grid = tabrivet::Grid {
        drop_features: Some(vec![vec!["x".into()], vec!["x2".into()], vec![]]),
        seeds: Some(vec![7, 42]),
        ..Default::default()
    };
    let report = tabrivet::tune(&base, &grid, p.join("subsets"))?;
    assert_eq!(report.leaderboard.len(), 3);
    for trial in &report.leaderboard {
        for seed in &trial.runs {
            let model = Predictor::load(&seed.model, Backend::Cpu)?;
            let schema = &model.profile().schema;
            assert_eq!(schema.features.is_empty(), trial.number == 1);
            assert_eq!(
                schema.piecewise_bins.get("x").copied(),
                (trial.number != 1).then_some(4)
            );
            assert_eq!(schema.categorical.is_empty(), trial.number == 2);
            assert_eq!(
                schema.hash_buckets.get("x2").copied(),
                (trial.number != 2).then_some(7)
            );
            assert_eq!(schema.min_frequency, (trial.number != 2).then_some(2));
            assert_eq!(
                model.evaluate(&base.data.validation, 8)?.score(),
                seed.score
            );
        }
    }
    let selected = tabrivet::Config::load(&report.selected_config)?;
    let best = Predictor::load(&report.selected_model, Backend::Cpu)?;
    assert_eq!(selected.schema, best.profile().schema);
    assert_eq!(selected.training.seed, 7);
    let replay = tabrivet::fit(&selected, p.join("refit"))?;
    assert_eq!(
        replay.evaluate(&base.data.validation, 8)?,
        best.evaluate(&base.data.validation, 8)?
    );
    Ok(())
}

#[test]
fn zero_weight_batches_advance_only_the_physical_cursor() -> Result<()> {
    check_zero_weight_batches(1)
}

fn check_zero_weight_batches(shared_members: usize) -> Result<()> {
    let dir = tempfile::tempdir()?;
    let p = dir.path();
    let input = "kind,cost,y\nred,1,1\nred,1,1\nred,0,0\nblue,0,1\nblue,2,0\nblue,2,0\nred,0,0\n";
    fs::write(p.join("train.csv"), input)?;
    fs::write(
        p.join("validation.csv"),
        "kind,y,cost\nred,1,junk\nblue,0,NA\n",
    )?;
    let init = run(
        p,
        &[
            "init",
            "case.yaml",
            "--infer",
            "--target",
            "y",
            "--task",
            "binary",
            "--weight-column",
            "cost",
        ],
    )?;
    assert_eq!(init["schema"]["features"], serde_json::json!([]));
    assert_eq!(init["schema"]["categorical"], serde_json::json!(["kind"]));
    let mut config = tabrivet::Config::load(&p.join("case.yaml"))?;
    config.model.shared_members = shared_members;
    let t = &mut config.training;
    t.epochs = 2;
    t.batch_size = 2;
    t.shuffle_batches = 1;
    t.checkpoint_steps = 1;
    t.warmup_steps = 8;
    t.weight_decay = 0.5;
    t.dropout = 0.25;
    t.class_weights = Some(vec![1., 3.]);
    if shared_members > 1 {
        t.clip_norm = Some(0.05);
    }
    config.write_new(&p.join("weighted.toml"))?;
    let checked = run(p, &["check", "weighted.toml"])?;
    assert_eq!(
        checked["row_weights"]["positive_by_class"],
        serde_json::json!([2, 2])
    );
    let full = run(p, &["train", "weighted.toml", "--run", "full"])?;
    assert_eq!(full["updates"], 4);
    assert_eq!(full["skipped_zero_batches"], 4);
    assert_eq!(full["rows_this_invocation"], 14);
    let log = fs::read_to_string(p.join("full/metrics.jsonl"))?;
    let events = log
        .lines()
        .map(serde_json::from_str::<Value>)
        .collect::<Result<Vec<_>, _>>()?;
    assert_eq!(
        events.iter().filter(|e| e["event"] == "checkpoint").count(),
        4
    );
    assert_eq!(events.iter().filter(|e| e["event"] == "epoch").count(), 2);
    let pause = run(
        p,
        &[
            "train",
            "weighted.toml",
            "--run",
            "part",
            "--max-steps",
            "2",
        ],
    )?;
    assert_eq!(pause["rows_in_epoch"], 6);
    assert_eq!(pause["skipped_zero_batches"], 1);
    assert_eq!(pause["completed_epochs"], 0);
    fs::write(p.join("train.csv"), input.replacen("red,1", "red,2", 1))?;
    reject(p, &["resume", "part"], "changed")?;
    fs::write(p.join("train.csv"), input)?;
    // Recover the first update and consume the empty middle and tail again.
    fs::write(p.join("part/latest.safetensors"), "truncated")?;
    let recovered = run(p, &["resume", "part"])?;
    assert_eq!(recovered["recovered_previous"], true);
    assert_eq!(recovered["rows_this_invocation"], 12);
    for file in ["latest.safetensors", "best.safetensors"] {
        same_tensors(&p.join("full").join(file), &p.join("part").join(file))?;
    }

    // Each active pair is identical, so removing whole zero-mass batches
    // preserves all fitted levels, positive dropout slots and gradients.
    fs::write(
        p.join("train.csv"),
        "kind,y\nred,1\nred,1\nblue,0\nblue,0\n",
    )?;
    config.training.weight_column = None;
    config.write_new(&p.join("control.yaml"))?;
    let control = run(p, &["train", "control.yaml", "--run", "control"])?;
    assert_eq!(control["last"], full["last"]);
    same_tensors(
        &p.join("full/best.safetensors"),
        &p.join("control/best.safetensors"),
    )?;
    fs::write(p.join("train.csv"), "kind,cost,y\nred,0,1\nblue,0,0\n")?;
    reject(
        p,
        &["train", "weighted.toml", "--run", "empty"],
        "positive weight",
    )?;
    assert!(!p.join("empty").exists());
    Ok(())
}

#[test]
fn regularized_updates_resume_with_the_same_masks_and_schedule() -> Result<()> {
    for task in ["binary", "multiclass"] {
        let dir = tempfile::tempdir()?;
        let p = dir.path();
        let mut cfg = tabrivet::Config::load(
            &Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("examples/iris/{task}.toml")),
        )?;
        cfg.training.epochs = 4;
        cfg.training.warmup_steps = 4;
        cfg.training.cosine_steps = 12;
        cfg.training.min_learning_rate = Some(0.0002);
        cfg.training.clip_norm = Some(0.5);
        cfg.training.dropout = 0.2;
        cfg.training.label_smoothing = 0.05;
        cfg.training.class_weights = Some(if task == "binary" {
            vec![1., 4.]
        } else {
            vec![1., 2., 4.]
        });
        cfg.write_new(&p.join("trial.yaml"))?;
        run(p, &["train", "trial.yaml", "--run", "full"])?;
        run(
            p,
            &["train", "trial.yaml", "--run", "part", "--max-steps", "2"],
        )?;
        run(p, &["resume", "part", "--max-steps", "7"])?;
        let result = run(p, &["resume", "part"])?;
        assert_eq!(result["updates"], 24);
        for name in ["latest.safetensors", "best.safetensors"] {
            same_tensors(&p.join("full").join(name), &p.join("part").join(name))?;
        }
        let metrics = run(
            p,
            &[
                "evaluate",
                "part/best.safetensors",
                cfg.data.validation.to_str().unwrap(),
                "--batch-size",
                "16",
            ],
        )?;
        assert_eq!(metrics, result["best"]["metrics"]);
        let rates = fs::read_to_string(p.join("part/metrics.jsonl"))?
            .lines()
            .map(serde_json::from_str::<Value>)
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .filter_map(|e| e["learning_rate"].as_f64())
            .collect::<Vec<_>>();
        assert_eq!(rates[0], cfg.training.learning_rate * 0.5);
        assert_eq!(rates.last().copied(), cfg.training.min_learning_rate);
    }
    Ok(())
}

#[test]
fn history_cli_uses_schema_order_and_blends_unlabeled_batches() -> Result<()> {
    check_history_blend(1)
}

fn check_history_blend(shared_members: usize) -> Result<()> {
    let dir = tempfile::tempdir()?;
    let p = dir.path();
    fs::write(
        p.join("next.yaml"),
        r#"version: 1
data: {train: train.csv, validation: validation.csv}
schema:
  task: multiclass
  target: next
  classes: 3
  categorical: [lag2, lag1]
  features: [x]
training: {epochs: 1, batch_size: 3, threads: 1}
"#,
    )?;
    fs::write(
        p.join("train.csv"),
        "lag1,x,lag2,next\n1,1,0,0\n1,2,0,0\n1,3,1,2\n0,4,1,1\n2,5,2,0\n2,6,2,1\n",
    )?;
    fs::write(
        p.join("validation.csv"),
        "lag2,x,lag1,next\n0,0,1,1\n2,1,1,2\n2,4,2,0\n",
    )?;
    fs::write(p.join("queries.csv"), "x,lag1,lag2\n0,1,0\n1,1,2\n4,2,2\n")?;
    let history = "history.safetensors";
    let report = run(p, &["fit-history", "next.yaml", "-o", history])?;
    check_peak_ram(&report);
    assert_eq!(report["order"], 2);
    assert_eq!(report["source"]["training"]["rows"], 6);
    assert_eq!(
        report["source"]["schema"]["categorical"],
        serde_json::json!(["lag2", "lag1"])
    );
    let mut config = tabrivet::Config::load(&p.join("next.yaml"))?;
    config.model.shared_members = shared_members;
    config.write_new(&p.join("network.yaml"))?;
    let fit = run(p, &["train", "network.yaml", "--run", "net", "--quiet"])?;
    assert_eq!(
        report["source"]["training"]["sha256"],
        fit["inputs"]["train"]["sha256"]
    );
    let net = fit["best_model"].as_str().unwrap();
    let batch = ["--batch-size", "2", "--threads", "2"];
    let score = |file: &str, extra: &[&str]| -> Result<Vec<(usize, [f64; 3])>> {
        let mut cmd = vec!["predict-history", history, "queries.csv", "--strength", "3"];
        cmd.extend(batch);
        cmd.extend(["-o", file]);
        cmd.extend(extra);
        let summary = run(p, &cmd)?;
        check_peak_ram(&summary);
        assert_eq!(summary["rows"], 3);
        assert_eq!(summary["history_content_sha256"], report["content_sha256"]);
        let mut reader = csv::Reader::from_path(p.join(file))?;
        Ok(reader.deserialize().collect::<csv::Result<_>>()?)
    };
    let counts = score("counts.csv", &[])?;
    assert!((counts[0].1[0] - 11. / 15.).abs() < 1e-15);
    assert!((counts[1].1[0] - 5. / 9.).abs() < 1e-15); // unseen pair
    let neural = score("zero.csv", &["--network", net, "--weight", "0"])?;
    let mut args = vec!["predict", net, "queries.csv", "-o", "direct.csv"];
    args.extend(batch);
    run(p, &args)?;
    assert_eq!(
        fs::read(p.join("zero.csv"))?,
        fs::read(p.join("direct.csv"))?
    );
    let mixed = score("blend.csv", &["--network", net])?;
    for i in 0..3 {
        for j in 0..3 {
            let expected = 0.75 * neural[i].1[j] + 0.25 * counts[i].1[j];
            assert!((mixed[i].1[j] - expected).abs() < 1e-14);
        }
        assert_eq!(mixed[i].0, tabrivet::ranking::top_k(&mixed[i].1, 1)?[0]);
    }
    let reversed = fs::read_to_string(p.join("next.yaml"))?.replace("[lag2, lag1]", "[lag1, lag2]");
    fs::write(p.join("reverse.yaml"), reversed)?;
    run(
        p,
        &["fit-history", "reverse.yaml", "-o", "reverse.safetensors"],
    )?;
    reject(
        p,
        &[
            "predict-history",
            "reverse.safetensors",
            "queries.csv",
            "--network",
            net,
            "--strength",
            "3",
            "-o",
            "invalid.csv",
        ],
        "ordered categorical",
    )?;
    assert!(!p.join("invalid.csv").exists());
    Ok(())
}

#[test]
fn neighbor_classifier_reports_the_same_multiclass_scores_it_exports() -> Result<()> {
    use sha2::{Digest, Sha256};
    let dir = tempfile::tempdir()?;
    let p = dir.path();
    let iris = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/iris");
    let recipe = iris.join("multiclass.toml");
    let reference = iris.join("train.csv");
    let val = iris.join("validation.csv");
    let fit = run(
        p,
        &[
            "train",
            recipe.to_str().unwrap(),
            "--run",
            "flowers",
            "--quiet",
        ],
    )?;
    let model = fit["best_model"].as_str().unwrap();
    let mut args = vec![
        "classify-neighbors",
        model,
        val.to_str().unwrap(),
        "--reference",
        reference.to_str().unwrap(),
        "--neighbors",
        "5",
        "--weight",
        "0.4",
        "--batch-size",
        "17",
        "--threads",
        "2",
        "--max-index-mib",
        "1",
        "--compare",
    ];
    let report = run(p, &args)?;
    check_peak_ram(&report);
    assert_eq!(report["index_bytes"], 90 * (32 * 4 + 9));
    assert_eq!(report["index_precision"], "f32");
    assert!(report.get("reference_support").is_none());
    let mut preserve = args.clone();
    preserve.push("--preserve-unrepresented");
    let full = run(p, &preserve)?;
    assert_eq!(
        full["reference_support"],
        serde_json::json!([true, true, true])
    );
    assert_eq!(full["represented_classes"], 3);
    assert_eq!(full["blended"], report["blended"]);
    let partial = fs::read_to_string(&reference)?
        .lines()
        .filter(|line| line.split(',').nth(4) != Some("2"))
        .collect::<Vec<_>>()
        .join("\n");
    fs::write(p.join("partial.csv"), partial)?;
    preserve[4] = "partial.csv";
    let local = run(p, &preserve)?;
    assert_eq!(
        local["reference_support"],
        serde_json::json!([true, true, false])
    );
    assert_eq!(local["represented_classes"], 2);
    assert_eq!(local["network"], report["network"]);
    assert_ne!(local["blended"], report["blended"]);
    let mut compact = args.clone();
    compact.extend(["--index-precision", "int8"]);
    let packed = run(p, &compact)?;
    assert_eq!(packed["index_precision"], "int8");
    assert_eq!(packed["index_bytes"], 90 * (32 + 9));
    assert_eq!(packed["network"], report["network"]);
    assert_eq!(report["searched"], 30);
    assert_eq!(
        report["reference_sha256"],
        hex::encode(Sha256::digest(fs::read(&reference)?))
    );
    assert_eq!(
        report["input_sha256"],
        hex::encode(Sha256::digest(fs::read(&val)?))
    );
    assert_eq!(report["effective_neighbors"], 5);
    let base = run(
        p,
        &[
            "evaluate",
            model,
            val.to_str().unwrap(),
            "--batch-size",
            "17",
            "--detailed",
        ],
    )?;
    for key in ["accuracy", "log_loss", "brier_score"] {
        assert!(
            (report["network"][key].as_f64().unwrap() - base[key].as_f64().unwrap()).abs() < 1e-6
        );
    }
    let mut routed = args.clone();
    routed.extend(["--search-below", "0.5"]);
    let skipped = run(p, &routed)?;
    assert_eq!(skipped["search_below"], 0.5);
    assert!(skipped["searched"].as_u64().unwrap() < 30);
    *routed.last_mut().unwrap() = "0";
    let direct = run(p, &routed)?;
    assert_eq!(direct["searched"], 0);
    assert_eq!(direct["network"], direct["blended"]);
    *routed.last_mut().unwrap() = "1.01";
    reject(p, &routed, "search confidence")?;
    args.pop();
    args.extend(["-o", "flowers.csv"]);
    let saved = run(p, &args)?;
    assert_eq!(
        saved["model_content_sha256"],
        report["model_content_sha256"]
    );
    assert_eq!(saved["rows"], 30);
    reject(p, &args, "exists")?;
    let mut csv = csv::Reader::from_path(p.join("flowers.csv"))?;
    assert!(csv.headers()?.iter().eq([
        "prediction",
        "probability_0",
        "probability_1",
        "probability_2"
    ]));
    let mut predicted = csv.deserialize::<(usize, [f64; 3])>();
    let (mut correct, mut brier, mut loss) = (0, 0., 0.);
    for row in csv::Reader::from_path(&val)?.records() {
        let actual = row?[4].parse::<usize>()?;
        let (best, probs) = predicted.next().unwrap()?;
        assert_eq!(best, tabrivet::ranking::top_k(&probs, 1)?[0]);
        assert!((probs.iter().sum::<f64>() - 1.).abs() < 1e-12);
        correct += u64::from(best == actual);
        loss -= probs[actual].ln();
        for (i, prob) in probs.iter().enumerate() {
            brier += (prob - f64::from(i == actual)).powi(2);
        }
    }
    assert!(predicted.next().is_none());
    assert_eq!(report["blended"]["correct"], correct);
    assert_eq!(
        correct + report["hurt"].as_u64().unwrap(),
        report["network"]["correct"].as_u64().unwrap() + report["helped"].as_u64().unwrap()
    );
    assert!((report["blended"]["brier_score"].as_f64().unwrap() - brier / 30.).abs() < 1e-12);
    assert!((report["blended"]["log_loss"].as_f64().unwrap() - loss / 30.).abs() < 1e-12);
    Ok(())
}

#[test]
fn iris_models_predict_normalized_probabilities_on_unlabeled_rows() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let p = dir.path();
    let iris = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/iris");
    let val = iris.join("validation.csv");
    fs::write(
        p.join("unlabeled.csv"),
        "petal_width,sepal_length,sepal_width,petal_length\n0.3,5,3.3,1\n1.6,6,,6\n",
    )?;
    for (task, k) in [("binary", 2), ("multiclass", 3)] {
        let config = iris.join(format!("{task}.toml"));
        let r = run(
            p,
            &["train", config.to_str().unwrap(), "--run", task, "--quiet"],
        )?;
        assert_eq!(r["status"], "early_stopped");
        let m = r["best_model"].as_str().unwrap();
        let stats = run(p, &["evaluate", m, val.to_str().unwrap()])?;
        assert!(stats["accuracy"].as_f64().unwrap() > 0.8);
        let report = run(p, &["evaluate", m, val.to_str().unwrap(), "--detailed"])?;
        grouped::tabular(p, m, task == "binary")?;
        let review = [
            "evaluate",
            m,
            val.to_str().unwrap(),
            "--review-percent",
            "1,10,100",
        ];
        if task == "binary" {
            let mut ranked = run(p, &review)?;
            let queue = ranked.as_object_mut().unwrap().remove("review").unwrap();
            assert_eq!(ranked, report);
            assert_eq!(queue["rows"], 30);
            assert_eq!(queue["positives"], 10);
            let budgets = &queue["budgets"];
            assert_eq!(budgets[0]["reviewed"], 0);
            assert!(budgets[0]["precision"].is_null());
            assert_eq!(budgets[1]["reviewed"], 3);
            assert_eq!(budgets[2]["min_positives"], 10);
            assert_eq!(budgets[2]["lift"], 1.);
            let plot = [
                "evaluate",
                m,
                val.to_str().unwrap(),
                "--review-chart",
                "queue.svg",
            ];
            let defaults = run(p, &plot)?;
            assert_eq!(defaults["review"]["budgets"][2], budgets[1]);
            let svg = fs::read_to_string(p.join("queue.svg"))?;
            assert!(svg.contains("Top 10%: reviewed 3;"));
            reject(p, &plot, "exists")?;
            assert_eq!(fs::read_to_string(p.join("queue.svg"))?, svg);
            reject(
                p,
                &[
                    "evaluate",
                    m,
                    val.to_str().unwrap(),
                    "--review-percent",
                    "20,10",
                ],
                "increase strictly",
            )?;
        } else {
            reject(p, &review, "binary classifier")?;
        }
        let chart = format!("{task}.svg");
        let plot = [
            "evaluate",
            m,
            val.to_str().unwrap(),
            "--reliability",
            &chart,
        ];
        assert_eq!(run(p, &plot)?, report);
        let svg = fs::read_to_string(p.join(&chart))?;
        assert!(svg.contains("30 rows. Expected calibration error"));
        assert_eq!(
            svg.matches("<title>Band ").count(),
            report["confidence_bins"].as_array().unwrap().len()
        );
        reject(p, &plot, "exists")?;
        assert_eq!(fs::read_to_string(p.join(&chart))?, svg);
        for (key, expected) in stats.as_object().unwrap() {
            assert_eq!(&report[key], expected);
        }
        let matrix: Vec<Vec<u64>> = serde_json::from_value(report["confusion_matrix"].clone())?;
        assert_eq!(matrix.len(), k);
        assert_eq!(matrix.iter().flatten().sum::<u64>(), 30);
        assert_eq!(report["top_k_accuracy"][0]["accuracy"], stats["accuracy"]);
        assert_eq!(report["top_k_accuracy"][k - 1]["hits"], 30);
        for (i, row) in matrix.iter().enumerate() {
            assert_eq!(row.len(), k);
            assert_eq!(report["per_class"][i]["support"], row.iter().sum::<u64>());
            assert_eq!(
                report["per_class"][i]["predicted"],
                matrix.iter().map(|r| r[i]).sum::<u64>()
            );
        }
        assert!(report["brier_score"].as_f64().unwrap() < 0.15);
        for name in ["roc_auc", "average_precision"] {
            if task == "binary" {
                assert!(report[name].as_f64().unwrap() > 0.9);
            } else {
                assert!(report[name].is_null());
            }
        }
        let output = format!("{task}.csv");
        run(p, &["predict", m, "unlabeled.csv", "--output", &output])?;
        let mut csv = csv::Reader::from_path(p.join(output))?;
        assert_eq!(csv.headers()?.len(), k + 1);
        let rows = [
            [Some(5.), Some(3.3), Some(1.), Some(0.3)],
            [Some(6.), None, Some(6.), Some(1.6)],
        ];
        let model = Predictor::load(&p.join(m), Backend::Cpu)?;
        let batch = model.predict_batch(&rows)?;
        assert_eq!(batch.len(), 2);
        let row_views = rows.each_ref().map(|x| tabrivet::Row::new(x, &[]));
        let lists = model.top_classes_batch(&row_views, 2)?;
        let dense = model.transform_batch(&row_views)?;
        assert_eq!(model.top_classes_transformed(&dense, 2)?, lists);
        assert!(model.top_classes_transformed(&dense, 0).is_err());
        assert!(model.top_classes_transformed(&dense, k + 1).is_err());
        let vectors = model.embed_batch(&row_views)?;
        assert_eq!(model.predict_embeddings(&vectors)?, batch);
        assert_eq!(model.top_classes_embeddings(&vectors, 2)?, lists);
        assert!(model.top_classes_embeddings(&vectors, 0).is_err());
        assert!(model.top_classes_embeddings(&vectors, k + 1).is_err());
        let sparse = model.transform_sparse(&row_views, 1024)?;
        let direct = model.top_classes_sparse(&sparse, 2)?;
        assert!(model.top_classes_sparse(&sparse, 0).is_err());
        assert!(model.top_classes_sparse(&sparse, k + 1).is_err());
        let short = format!("{task}-short.csv");
        run(
            p,
            &["predict", m, "unlabeled.csv", "--top-k", "2", "-o", &short],
        )?;
        let mut ranked = csv::Reader::from_path(p.join(short))?;
        assert_eq!(
            ranked.headers()?.iter().collect::<Vec<_>>(),
            [
                "class_rank_1",
                "probability_rank_1",
                "class_rank_2",
                "probability_rank_2"
            ]
        );
        let mut ranked = ranked.records();
        for (i, record) in csv.records().enumerate() {
            let r = record?;
            let probabilities = r
                .iter()
                .skip(1)
                .map(str::parse::<f64>)
                .collect::<Result<Vec<_>, _>>()?;
            assert!(probabilities.iter().all(|p| (0.0..=1.0).contains(p)));
            assert!((probabilities.iter().sum::<f64>() - 1.).abs() < 1e-12);
            let short = ranked.next().unwrap()?;
            let ids = tabrivet::ranking::top_k(&probabilities, 2)?;
            assert_eq!(model.top_classes(row_views[i], 1)?[0].class, ids[0]);
            for (j, &id) in ids.iter().enumerate() {
                assert_eq!(short[2 * j].parse::<usize>()?, id);
                assert_eq!(short[2 * j + 1].parse::<f64>()?, probabilities[id]);
                assert_eq!(lists[i][j].class, id);
                assert_eq!(lists[i][j].probability, probabilities[id]);
                assert_eq!(direct[i][j].class, id);
                assert!((direct[i][j].probability - probabilities[id]).abs() < 1e-5);
            }
            assert_eq!(
                batch[i],
                Prediction::Classification {
                    prediction: r[0].parse()?,
                    probabilities
                }
            );
        }
        assert!(ranked.next().is_none());
        assert!(model.top_classes(row_views[0], 0).is_err());
        reject(
            p,
            &[
                "predict",
                m,
                "unlabeled.csv",
                "--top-k",
                "4",
                "-o",
                "bad.csv",
            ],
            "top-k must be",
        )?;
        assert!(!p.join("bad.csv").exists());
    }
    Ok(())
}

#[test]
fn binary_threshold_uses_whole_ties_and_only_changes_decisions() -> Result<()> {
    use tabrivet::{BinaryThreshold, Row};
    let tmp = tempfile::tempdir()?;
    let p = tmp.path();
    let iris = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/iris");
    run(
        p,
        &[
            "train",
            iris.join("binary.toml").to_str().unwrap(),
            "--run",
            "model",
        ],
    )?;
    let model = "model/best.safetensors";
    let header = "sepal_length,sepal_width,petal_length,petal_width";
    let x = "5,3.3,1,0.3";
    fs::write(
        p.join("choose.csv"),
        format!("{header},virginica\n{x},1\n{x},0\n"),
    )?;
    fs::write(
        p.join("test.csv"),
        format!("{header},virginica\n{x},1\n{x},1\n{x},0\n"),
    )?;
    fs::write(p.join("new.csv"), format!("{header}\n{x}\n{x}\n"))?;
    // All scores are identical. Equal costs must yield no positives.
    let tie = run(p, &["threshold", model, "choose.csv", "-o", "tie.json"])?;
    assert_eq!(tie["selection"]["selected"]["true_positive"], 0);
    assert!(
        BinaryThreshold::load(&p.join("tie.json"))?
            .min_logit()
            .is_none()
    );
    let select = [
        "threshold",
        model,
        "choose.csv",
        "--false-negative-cost",
        "3",
        "-o",
        "rule.json",
    ];
    let result = run(p, &select)?;
    assert_eq!(result["selection"]["selected"]["total_cost"], 1);
    reject(p, &select, "exists")?;
    let rule = BinaryThreshold::load(&p.join("rule.json"))?;
    let predictor = Predictor::load(&p.join(model), Backend::Cpu)?;
    let view = predictor.thresholded(&rule)?;
    let values = [5., 3.3, 1., 0.3].map(Some);
    let row = Row::new(&values, &[]);
    let decision = view.predict(row)?;
    assert_eq!(decision.prediction, 1);
    assert_eq!(view.predict_batch(&[row, row])?, [decision, decision]);
    assert_eq!(
        predictor.predict(&values)?,
        Prediction::Classification {
            prediction: 0,
            probabilities: decision.probabilities.to_vec()
        }
    );
    run(
        p,
        &[
            "predict",
            model,
            "new.csv",
            "--threshold",
            "rule.json",
            "-o",
            "alerts.csv",
        ],
    )?;
    for record in csv::Reader::from_path(p.join("alerts.csv"))?.deserialize::<(usize, f64, f64)>() {
        let (class, a, b) = record?;
        assert_eq!((class, [a, b]), (1, decision.probabilities));
    }
    let report = run(
        p,
        &[
            "evaluate",
            model,
            "test.csv",
            "--threshold",
            "rule.json",
            "--batch-size",
            "1",
        ],
    )?;
    assert_eq!(report["default"]["total_cost"], 6);
    assert_eq!(report["selected"]["true_positive"], 2);
    assert_eq!(report["selected"]["total_cost"], 1);
    assert_eq!(
        report,
        serde_json::to_value(view.evaluate(&p.join("test.csv"), 3)?)?
    );
    fs::copy(p.join("choose.csv"), p.join("copy.csv"))?;
    reject(
        p,
        &["evaluate", model, "copy.csv", "--threshold", "rule.json"],
        "different rows",
    )?;
    reject(
        p,
        &[
            "evaluate",
            "model/latest.safetensors",
            "test.csv",
            "--threshold",
            "rule.json",
        ],
        "different model",
    )?;
    reject(
        p,
        &[
            "predict",
            model,
            "new.csv",
            "--threshold",
            "rule.json",
            "--top-k",
            "1",
            "-o",
            "bad.csv",
        ],
        "cannot be used",
    )?;
    fs::write(p.join("single.csv"), format!("{header},virginica\n{x},0\n"))?;
    reject(
        p,
        &["threshold", model, "single.csv", "-o", "bad.json"],
        "both binary labels",
    )?;
    let mut edited = result["threshold"].clone();
    edited["parameters"]["costs"]["false_negative"] = 2.into();
    fs::write(p.join("bad.json"), serde_json::to_vec(&edited)?)?;
    reject(
        p,
        &["evaluate", model, "test.csv", "--threshold", "bad.json"],
        "checksum",
    )?;
    Ok(())
}

#[test]
fn temperature_softens_a_confident_classifier_and_keeps_its_ranked_ids() -> Result<()> {
    check_temperature("multiclass.toml", 1)
}

fn check_temperature(recipe: &str, version: u32) -> Result<()> {
    use tabrivet::{Row, Temperature};
    let tmp = tempfile::tempdir()?;
    let p = tmp.path();
    let iris = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/iris");
    let cfg = iris.join(recipe);
    run(
        p,
        &["train", cfg.to_str().unwrap(), "--run", "model", "--quiet"],
    )?;
    let model = "model/best.safetensors";
    let header = "sepal_length,sepal_width,petal_length,petal_width";
    let x = "5,3.3,1,0.3";
    // Equal frequencies for a single input favor the softest allowed model.
    fs::write(
        p.join("cal.csv"),
        format!("{header},species\n{x},0\n{x},1\n{x},2\n"),
    )?;
    fs::write(p.join("fresh.csv"), format!("{header},species\n{x},1\n"))?;
    fs::write(p.join("inputs.csv"), format!("{header}\n{x}\n"))?;
    let fit = ["temperature", model, "cal.csv", "-o", "scale.json"];
    let result = run(p, &fit)?;
    check_peak_ram(&result);
    assert_eq!(result["temperature"]["parameters"]["version"], version);
    let stats = &result["fit"];
    assert_eq!(stats["rows"], 3);
    assert!(stats["log_loss_after"].as_f64().unwrap() < stats["log_loss_before"].as_f64().unwrap());
    reject(p, &fit, "exists")?;
    let t = Temperature::load(&p.join("scale.json"))?;
    assert_eq!(t.value(), 4.);
    let classifier = Predictor::load(&p.join(model), Backend::Cpu)?;
    let scaled = classifier.temperature_scaled(&t)?;
    let values = [5., 3.3, 1., 0.3].map(Some);
    let row = Row::new(&values, &[]);
    let original = classifier.top_classes(row, 3)?;
    let total: f64 = original.iter().map(|c| c.probability.sqrt().sqrt()).sum();
    let adjusted = scaled.top_classes(row, 3)?;
    let prediction = scaled.predict(row)?;
    if version == 1 {
        let vectors = classifier.embed_batch(&[row])?;
        assert_eq!(
            scaled.top_classes_embeddings(&vectors, 2)?[0],
            adjusted[..2]
        );
        let from_vectors = scaled.predict_embeddings(&vectors)?;
        let Prediction::Classification {
            probabilities: cached,
            ..
        } = &from_vectors[0]
        else {
            unreachable!()
        };
        for entry in &adjusted {
            assert_eq!(entry.probability, cached[entry.class]);
        }
    } else {
        reject(
            p,
            &[
                "predict",
                model,
                "inputs.csv",
                "--temperature",
                "scale.json",
                "--member",
                "0",
                "-o",
                "bad.csv",
            ],
            "cannot be used",
        )?;
    }
    let dense = classifier.transform_batch(&[row])?;
    assert_eq!(scaled.top_classes_transformed(&dense, 2)?[0], adjusted[..2]);
    let from_dense = scaled.predict_transformed(&dense)?;
    let Prediction::Classification {
        probabilities: fitted,
        ..
    } = &from_dense[0]
    else {
        unreachable!()
    };
    for entry in &adjusted {
        assert_eq!(fitted[entry.class], entry.probability);
    }
    let sparse = classifier.transform_sparse(&[row], 64)?;
    assert_eq!(
        scaled.predict_sparse(&sparse)?,
        std::slice::from_ref(&prediction)
    );
    let compact = scaled.top_classes_sparse(&sparse, 2)?;
    for (a, b) in compact[0].iter().zip(&adjusted) {
        assert_eq!(a.class, b.class);
        assert!((a.probability - b.probability).abs() < 1e-5);
    }
    assert_eq!(
        scaled.predict_batch(&[row])?,
        std::slice::from_ref(&prediction)
    );
    let Prediction::Classification {
        prediction,
        probabilities,
    } = prediction
    else {
        unreachable!()
    };
    assert_eq!(prediction, original[0].class);
    for (old, new) in original.iter().zip(&adjusted) {
        assert_eq!(old.class, new.class);
        assert!((old.probability.sqrt().sqrt() / total - new.probability).abs() < 1e-14);
        assert!((probabilities[new.class] - new.probability).abs() < 1e-5);
    }
    assert_eq!(scaled.top_classes_batch(&[row], 2)?[0], adjusted[..2]);
    run(
        p,
        &[
            "predict",
            model,
            "inputs.csv",
            "--temperature",
            "scale.json",
            "-o",
            "all.csv",
        ],
    )?;
    let mut csv = csv::Reader::from_path(p.join("all.csv"))?;
    let all = csv.deserialize::<Vec<f64>>().next().unwrap()?;
    assert_eq!(all[0], prediction as f64);
    for entry in &adjusted {
        assert_eq!(all[entry.class + 1], entry.probability);
    }
    run(
        p,
        &[
            "predict",
            model,
            "inputs.csv",
            "--temperature",
            "scale.json",
            "--top-k",
            "2",
            "-o",
            "top.csv",
        ],
    )?;
    let mut csv = csv::Reader::from_path(p.join("top.csv"))?;
    let (i, a, j, b) = csv
        .deserialize::<(usize, f64, usize, f64)>()
        .next()
        .unwrap()?;
    assert_eq!([i, j], [adjusted[0].class, adjusted[1].class]);
    assert_eq!([a, b], [adjusted[0].probability, adjusted[1].probability]);
    let report = run(
        p,
        &[
            "evaluate",
            model,
            "fresh.csv",
            "--temperature",
            "scale.json",
            "--detailed",
            "--reliability",
            "scaled.svg",
        ],
    )?;
    assert_eq!(
        fs::read_to_string(p.join("scaled.svg"))?,
        scaled
            .classification_report(&p.join("fresh.csv"), 1)?
            .reliability_svg()?
    );
    let loss = -adjusted
        .iter()
        .find(|c| c.class == 1)
        .unwrap()
        .probability
        .ln();
    assert!((report["log_loss"].as_f64().unwrap() - loss).abs() < 1e-12);
    assert_eq!(
        report["log_loss"],
        scaled.evaluate(&p.join("fresh.csv"), 1)?.score()
    );
    let mut group = [
        "evaluate",
        model,
        "fresh.csv",
        "--temperature",
        "scale.json",
        "--group-by",
        "petal_width",
        "--reliability",
        "grouped.svg",
    ];
    let by_width = run(p, &group)?;
    assert_eq!(by_width["overall"], report);
    assert_eq!(by_width["groups"][0]["group"], "0.3");
    assert_eq!(by_width["groups"][0]["scores"], report);
    assert_eq!(
        fs::read(p.join("scaled.svg"))?,
        fs::read(p.join("grouped.svg"))?
    );
    group[2] = "cal.csv";
    group[8] = "calibration.svg";
    reject(p, &group, "different rows from temperature calibration")?;
    assert!(!p.join("calibration.svg").exists());
    let timed = run(
        p,
        &[
            "benchmark",
            model,
            "inputs.csv",
            "--temperature",
            "scale.json",
            "--passes",
            "5",
        ],
    )?;
    assert_eq!(timed["temperature"], t.value());
    assert_eq!(timed["content_sha256"], classifier.content_sha256());
    assert_eq!(
        timed["temperature_bytes"],
        p.join("scale.json").metadata()?.len()
    );
    assert_eq!(timed["timings"]["batches"], 5);
    check_peak_ram(&timed["timings"]);
    fs::copy(p.join("cal.csv"), p.join("copy.csv"))?;
    reject(
        p,
        &[
            "evaluate",
            model,
            "copy.csv",
            "--temperature",
            "scale.json",
            "--reliability",
            "invalid.svg",
        ],
        "different rows",
    )?;
    assert!(!p.join("invalid.svg").exists());
    reject(
        p,
        &[
            "evaluate",
            "model/latest.safetensors",
            "fresh.csv",
            "--temperature",
            "scale.json",
        ],
        "different model",
    )?;
    reject(
        p,
        &["temperature", model, "fresh.csv", "-o", "new.json"],
        "two distinct labels",
    )?;
    reject(
        p,
        &[
            "temperature",
            "model/latest.safetensors",
            iris.join("validation.csv").to_str().unwrap(),
            "-o",
            "new.json",
        ],
        "separate split",
    )?;
    reject(
        p,
        &[
            "predict",
            model,
            "inputs.csv",
            "--temperature",
            "scale.json",
            "--calibration",
            "set.json",
            "-o",
            "bad.csv",
        ],
        "cannot be used",
    )?;
    let mut edited = result["temperature"].clone();
    edited["parameters"]["temperature"] = 1.5.into();
    fs::write(p.join("bad.json"), serde_json::to_vec(&edited)?)?;
    reject(
        p,
        &["evaluate", model, "fresh.csv", "--temperature", "bad.json"],
        "checksum",
    )?;
    assert!(!p.join("new.json").exists() && !p.join("bad.csv").exists());
    Ok(())
}

#[test]
fn class_sets_include_threshold_ties_and_bind_to_the_selected_model() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let p = tmp.path();
    let iris = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/iris");
    let cfg = iris.join("multiclass.toml");
    run(
        p,
        &["train", cfg.to_str().unwrap(), "--run", "model", "--quiet"],
    )?;
    let model = "model/best.safetensors";
    // The same input with each possible label forces the largest of the
    // three scores at rank 3. The last class is exactly on the boundary.
    let header = "sepal_length,sepal_width,petal_length,petal_width";
    let x = "5,3.3,1,0.3";
    fs::write(
        p.join("cal.csv"),
        format!("{header},species\n{x},1\n{x},2\n{x},0\n"),
    )?;
    let result = run(
        p,
        &[
            "calibrate",
            model,
            "cal.csv",
            "--coverage",
            "75",
            "-o",
            "set.json",
        ],
    )?;
    assert_eq!(result["calibration"]["parameters"]["rank"], 3);
    fs::write(p.join("inputs.csv"), format!("{header}\n{x}\n{x}\n{x}\n"))?;
    run(
        p,
        &[
            "predict",
            model,
            "inputs.csv",
            "--calibration",
            "set.json",
            "--batch-size",
            "2",
            "-o",
            "sets.csv",
        ],
    )?;
    let mut csv = csv::Reader::from_path(p.join("sets.csv"))?;
    let rows = csv.records().collect::<csv::Result<Vec<_>>>()?;
    assert_eq!(rows.len(), 3);
    for row in rows {
        assert_eq!(&row[1], "3");
        assert_eq!(&row[2], "[0,1,2]");
    }
    fs::write(
        p.join("fresh.csv"),
        format!("{header},species\n{x},0\n{x},1\n{x},2\n"),
    )?;
    let report = run(
        p,
        &["evaluate", model, "fresh.csv", "--calibration", "set.json"],
    )?;
    assert_eq!(report["covered"], 3);
    assert_eq!(report["mean_set_size"], 3.);
    reject(
        p,
        &[
            "predict",
            "model/latest.safetensors",
            "inputs.csv",
            "--calibration",
            "set.json",
            "-o",
            "bad.csv",
        ],
        "different model",
    )?;
    assert!(!p.join("bad.csv").exists());
    reject(
        p,
        &[
            "calibrate",
            "model/latest.safetensors",
            iris.join("validation.csv").to_str().unwrap(),
            "-o",
            "bad.json",
        ],
        "separate split",
    )?;
    Ok(())
}

#[test]
fn guided_init_produces_an_editable_and_checked_template() -> Result<()> {
    use std::{io::Write, process::Stdio};
    let dir = tempfile::tempdir()?;
    let p = dir.path();
    fixture(p)?;
    let mut child = Command::new(env!("CARGO_BIN_EXE_tabrivet"))
        .current_dir(p)
        .args([
            "init",
            "custom.toml",
            "--interactive",
            "--huber-cutoff",
            "1.5",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    child
        .stdin
        .take()
        .unwrap()
        .write_all(b"regression\ntables/train.csv\ntables/val.csv\ny\nx\nx2\n")?;
    let o = child.wait_with_output()?;
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let check = run(p, &["check", "custom.toml"])?;
    assert_eq!(check["inputs"]["train"]["rows"], 40);
    assert_eq!(check["profile"]["schema"]["categorical"][0], "x2");
    assert_eq!(check["huber"]["cutoff"], 1.5);
    reject(p, &["init", "custom.toml"], "exists")?;
    run(
        p,
        &["init", "new.toml", "--task", "multiclass", "--classes", "5"],
    )?;
    assert!(fs::read_to_string(p.join("new.toml"))?.contains("classes = 5"));
    Ok(())
}

#[test]
fn infer_inputs_uses_only_the_training_file_and_keeps_codes_as_categories() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let p = dir.path();
    fs::create_dir(p.join("tables"))?;
    let rows = "q,other_target,x,code,city,grade\n01,0,,01,NA,0\n01,1,8.3,02,Lima,2\n";
    fs::write(p.join("tables/train.csv"), rows)?;
    let inferred = run(
        p,
        &[
            "init",
            "tables/inputs.yaml",
            "--infer",
            "--task",
            "ranking",
            "--group",
            "q",
            "--target",
            "grade",
            "--exclude",
            "other_target",
            "--categorical",
            "code",
            "--min-frequency",
            "2",
        ],
    )?;
    let schema = &inferred["schema"];
    assert_eq!(schema["features"], serde_json::json!(["x"]));
    assert_eq!(schema["categorical"], serde_json::json!(["code", "city"]));
    fs::write(
        p.join("tables/validation.csv"),
        "q,x,code,city,grade\n02,2,02,Oslo,1\n",
    )?;
    let checked = run(p, &["check", "tables/inputs.yaml"])?;
    assert_eq!(&checked["profile"]["schema"], schema);
    reject(
        p,
        &[
            "init",
            "tables/bad.yaml",
            "--infer",
            "--target",
            "grade",
            "--exclude",
            "missing",
        ],
        "missing CSV column",
    )?;
    assert!(!p.join("tables/bad.yaml").exists());
    Ok(())
}

#[test]
fn yaml_round_trip_and_strict_errors() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let p = dir.path();
    fixture(p)?;
    run(
        p,
        &[
            "init",
            "tables/experiment.yml",
            "--target",
            "y",
            "--features",
            "x,x2",
            "--validation",
            "val.csv",
        ],
    )?;
    assert_eq!(
        run(p, &["check", "tables/experiment.yml"])?["inputs"]["train"]["rows"],
        40
    );
    let text = fs::read_to_string(p.join("tables/experiment.yml"))?;
    for extra in ["version: 1", "trianing: {}", "schema: {}"] {
        fs::write(p.join("bad.yaml"), format!("{text}\n{extra}\n"))?;
        reject(p, &["check", "bad.yaml"], "invalid YAML")?;
    }
    Ok(())
}

#[test]
fn grouped_restart_ranking_and_personalized_top_k() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let p = dir.path();
    let shelf = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/shelf");
    let config = shelf.join("recommend.yaml");
    let recipe = config.to_str().unwrap();
    let full = run(p, &["train", recipe, "--run", "full"])?;
    assert!(full["best"]["metrics"]["ndcg_at_10"].as_f64().unwrap() > 0.9);
    // Visit lengths vary. Pause at a block boundary, then inside the next block.
    let first = run(p, &["train", recipe, "--run", "split", "--max-steps", "5"])?;
    assert_eq!(first["rows_in_epoch"], 17);
    run(p, &["resume", "split", "--max-steps", "2"])?;
    run(p, &["resume", "split"])?;
    for name in ["latest.safetensors", "best.safetensors"] {
        same_tensors(&p.join("full").join(name), &p.join("split").join(name))?;
    }
    let model = "split/best.safetensors";
    let val = shelf.join("validation.csv");
    let stats = run(
        p,
        &[
            "evaluate",
            model,
            val.to_str().unwrap(),
            "--batch-size",
            "2",
        ],
    )?;
    assert_eq!(stats, full["best"]["metrics"]);
    let candidates = shelf.join("candidates.csv");
    let result = run(
        p,
        &[
            "recommend",
            model,
            candidates.to_str().unwrap(),
            "--group",
            "reader",
            "--item",
            "title",
            "--batch-size",
            "2",
            "--top-k",
            "1",
            "-o",
            "books.csv",
        ],
    )?;
    assert_eq!(result["rows"], 3);
    let csv = fs::read_to_string(p.join("books.csv"))?;
    for line in [
        "Ada,1,Wild Flowers,",
        "Kai,1,City Sketches,",
        "Mei,1,Distant Shores,",
    ] {
        assert!(csv.contains(line), "{csv}");
    }
    let output = run(
        p,
        &[
            "embed",
            model,
            candidates.to_str().unwrap(),
            "-o",
            "vectors.csv",
        ],
    )?;
    assert_eq!(output["dimensions"], 16);
    assert_eq!(output["rows"], 9);
    let predictor = Predictor::load(&p.join(model), Backend::Cpu)?;
    let vector = predictor.embed_mixed(&[], &[Some("Ada"), Some("science"), Some("print")])?;
    let first = csv::Reader::from_path(p.join("vectors.csv"))?
        .records()
        .next()
        .unwrap()?;
    assert_eq!(first.len(), vector.len());
    for (value, column) in vector.iter().zip(&first) {
        assert!((*value - column.parse::<f32>()?).abs() < 1e-5);
    }
    let report = run(
        p,
        &[
            "importance",
            model,
            val.to_str().unwrap(),
            "--batch-size",
            "2",
        ],
    )?;
    assert_eq!(report["baseline"], stats);
    assert_eq!(report["features"].as_array().unwrap().len(), 3);
    assert!(report["features"][0]["loss_increase"].as_f64().unwrap() > 0.);
    let ranked = p.join("more-visits.csv");
    let mut all = fs::read_to_string(&val)?;
    all.push_str("16,Ada,Canvas,art,audio,0\n16,Ada,The Atom,science,print,0\n");
    fs::write(&ranked, all)?;
    let permute = |size: &str| {
        run(
            p,
            &[
                "importance",
                model,
                "more-visits.csv",
                "--batch-size",
                size,
                "--permutations",
                "8",
                "--seed",
                "123",
            ],
        )
    };
    let result = permute("2")?;
    assert_eq!(result, permute("7")?);
    assert_eq!(result["baseline"]["groups"], 4);
    assert_eq!(result["baseline"]["skipped_zero_gain"], 1);
    assert_eq!(result["baseline"]["ndcg_at_10"], stats["ndcg_at_10"]);
    let mut args = vec![
        "importance",
        model,
        "more-visits.csv",
        "--shuffle-group",
        "topic, reader",
    ];
    reject(p, &args, "--permutations")?;
    args.extend([
        "--permutations",
        "8",
        "--seed",
        "123",
        "--shuffle-group",
        "topic",
        "--shuffle-group",
        "format,topic",
        "--batch-size",
        "2",
    ]);
    let grouped = run(p, &args)?;
    *args.last_mut().unwrap() = "7";
    assert_eq!(grouped, run(p, &args)?);
    for key in ["seed", "repeats", "baseline", "rows_seen"] {
        assert_eq!(grouped[key], result[key]);
    }
    assert!(grouped.get("features").is_none());
    let groups = grouped["groups"].as_array().unwrap();
    assert_eq!(groups.len(), 3);
    // A reader never changes within a visit. The pair must have exactly
    // the topic-only effect on every shuffle. Ties retain request order.
    let topic = result["features"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["feature"] == "topic")
        .unwrap();
    let tied = groups
        .iter()
        .filter(|g| g["features"][0] == "topic")
        .collect::<Vec<_>>();
    assert_eq!(tied.len(), 2);
    assert_eq!(tied[0]["features"], serde_json::json!(["topic", "reader"]));
    assert_eq!(tied[1]["features"], serde_json::json!(["topic"]));
    assert_eq!(tied[0]["per_shuffle"], tied[1]["per_shuffle"]);
    assert_eq!(tied[0]["per_shuffle"].as_array().unwrap().len(), 8);
    for effect in tied {
        for key in ["loss_increase", "stddev"] {
            assert_eq!(effect[key], topic[key]);
        }
    }
    for (spec, message) in [
        ("topic,format", "duplicate shuffle group"),
        ("topic,topic", "duplicate input"),
        ("topic,,reader", "unknown shuffle input"),
        ("visit", "unknown shuffle input"),
    ] {
        args[4] = spec;
        reject(p, &args, message)?;
    }
    args[4] = "topic,reader";
    args.extend(["--sample-rows", "5"]);
    reject(p, &args, "cannot split ranking queries")?;
    let plot = [
        "evaluate",
        model,
        "more-visits.csv",
        "--reliability",
        "visits.svg",
    ];
    reject(p, &plot, "requires a binary or multiclass classifier")?;
    let by_visit = ["evaluate", model, "more-visits.csv", "--group-by", "visit"];
    reject(p, &by_visit, "requires a binary or multiclass classifier")?;
    for (flag, value) in [
        ("--top-k", "3"),
        ("--threshold", "rule.json"),
        ("--calibration", "region.json"),
    ] {
        let mut args = plot.to_vec();
        args.extend([flag, value]);
        reject(p, &args, "cannot be used with")?;
        let mut args = by_visit.to_vec();
        args.extend([flag, value]);
        reject(p, &args, "cannot be used with")?;
    }
    assert!(!p.join("visits.svg").exists());
    // A visit straddles several batches, including the trailing zero-gain visit.
    let detail = run(
        p,
        &[
            "evaluate",
            model,
            "more-visits.csv",
            "--detailed",
            "--batch-size",
            "1",
        ],
    )?;
    let custom = run(
        p,
        &[
            "evaluate",
            model,
            "more-visits.csv",
            "--top-k",
            "10,5,3,1",
            "--batch-size",
            "7",
        ],
    )?;
    assert_eq!(detail, custom);
    for (key, value) in result["baseline"].as_object().unwrap() {
        assert_eq!(&detail[key], value);
    }
    assert_eq!(detail["positive_rows"], 6);
    assert_eq!(detail["at_k"][1]["k"], 3);
    assert_eq!(detail["at_k"][1]["hits"], 6);
    assert_eq!(detail["at_k"][3]["returned"], 9);
    assert_eq!(detail["at_k"][3]["recall"], 1.);
    run(
        p,
        &[
            "predict",
            model,
            "more-visits.csv",
            "-o",
            "scores.csv",
            "--batch-size",
            "1",
        ],
    )?;
    let external = run(
        p,
        &[
            "score-ranking",
            "more-visits.csv",
            "--group",
            "visit",
            "--target",
            "relevance",
            "--scores",
            "scores.csv",
        ],
    )?;
    for (key, value) in detail.as_object().unwrap() {
        assert_eq!(&external[key], value);
    }
    assert_eq!(external["at_k"][0]["map"], external["at_k"][0]["hit_rate"]);
    assert!(external["elapsed_seconds"].as_f64().unwrap() > 0.);
    reject(
        p,
        &["evaluate", model, "more-visits.csv", "--top-k", "3,0"],
        "top-k cutoffs",
    )?;
    assert_eq!(result["rows_seen"], 11);
    let effects = result["features"].as_array().unwrap();
    assert!(effects[0]["loss_increase"].as_f64().unwrap() > 0.);
    // Each visit belongs to one reader. Shuffling within visits cannot
    // change this input, even for queries that straddle two CSV batches.
    let reader = effects.iter().find(|f| f["feature"] == "reader").unwrap();
    assert_eq!(reader["loss_increase"], 0.);
    assert_eq!(reader["stddev"], 0.);
    reject(
        p,
        &[
            "importance",
            model,
            "more-visits.csv",
            "--permutations",
            "2",
            "--sample-rows",
            "5",
        ],
        "cannot split ranking queries",
    )?;
    let catalog = shelf.join("catalog.csv");
    let query = shelf.join("query.csv");
    let catalog = catalog.to_str().unwrap();
    let query = query.to_str().unwrap();
    let matches = run(
        p,
        &[
            "neighbors",
            model,
            catalog,
            "--query",
            query,
            "--item",
            "title",
            "--batch-size",
            "2",
            "--top-k",
            "2",
        ],
    )?;
    // Identical embeddings in different batches: earlier CSV row breaks the tie.
    assert_eq!(matches["neighbors"][0]["item"], "Tides");
    assert_eq!(matches["neighbors"][0]["index"], 3);
    assert_eq!(matches["neighbors"][1]["item"], "Flight");
    assert!(matches["neighbors"][1]["cosine"].as_f64().unwrap() > 0.99999);
    let batch = run(
        p,
        &[
            "neighbors-batch",
            model,
            catalog,
            "--query",
            query,
            "--query-id",
            "reader",
            "--item",
            "title",
            "--batch-size",
            "2",
            "--top-k",
            "2",
            "--max-index-mib",
            "1",
            "--threads",
            "4",
            "-o",
            "neighbors.csv",
        ],
    )?;
    assert_eq!(batch["rows"], 2);
    assert_eq!(batch["query_rows"], 1);
    assert_eq!(batch["catalog_rows"], 6);
    assert_eq!(batch["output"], "neighbors.csv");
    assert_eq!(
        batch["model_content_sha256"],
        artifact::inspect(&p.join(model))?.content_sha256
    );
    assert!(batch["elapsed_seconds"].as_f64().unwrap() > 0.);
    check_peak_ram(&batch);
    let mut reader = csv::Reader::from_path(p.join("neighbors.csv"))?;
    for (i, row) in reader.records().enumerate() {
        let row = row?;
        let hit = &matches["neighbors"][i];
        assert_eq!(&row[1], "Ada");
        assert_eq!(row[2].parse::<usize>()?, i + 1);
        assert_eq!(row[3].parse::<usize>()?, hit["index"]);
        assert_eq!(&row[4], hit["item"]);
        assert!((row[5].parse::<f64>()? - hit["cosine"].as_f64().unwrap()).abs() < 1e-6);
    }
    let related = run(
        p,
        &[
            "related",
            model,
            catalog,
            "--item",
            "title",
            "--top-k",
            "1",
            "-o",
            "related.csv",
        ],
    )?;
    check_peak_ram(&related);
    assert_eq!(related["index_bytes"], batch["index_bytes"]);
    assert_eq!(related["rows"], 6);
    let peers = fs::read_to_string(p.join("related.csv"))?;
    assert!(peers.contains("3,Tides,1,4,Flight,"));
    assert!(peers.contains("4,Flight,1,3,Tides,"));
    let compressed = run(
        p,
        &[
            "related",
            model,
            catalog,
            "--item",
            "title",
            "--top-k",
            "1",
            "--index-precision",
            "int8",
            "-o",
            "packed.csv",
        ],
    )?;
    assert_eq!(compressed["index_precision"], "int8");
    assert!(compressed["index_bytes"].as_u64().unwrap() < related["index_bytes"].as_u64().unwrap());
    let peers = fs::read_to_string(p.join("packed.csv"))?;
    assert!(peers.contains("3,Tides,1,4,Flight,"));
    assert!(peers.contains("4,Flight,1,3,Tides,"));
    reject(
        p,
        &[
            "related",
            model,
            catalog,
            "--max-index-mib",
            "0",
            "-o",
            "bad.csv",
        ],
        "positive index budget",
    )?;
    assert!(!p.join("bad.csv").exists());
    reject(
        p,
        &[
            "neighbors",
            model,
            catalog,
            "--query",
            catalog,
            "--item",
            "title",
        ],
        "exactly one query row",
    )?;
    Ok(())
}

#[test]
fn large_query_sampling_replays_across_a_parallel_restart() -> Result<()> {
    use std::fmt::Write;
    let dir = tempfile::tempdir()?;
    let p = dir.path();
    let mut rows = String::from("visit,x,grade\n");
    for (group, size) in [257, 183, 512, 39, 284].into_iter().enumerate() {
        for i in 0..size {
            writeln!(rows, "{group},{},{}", (i * 13) % 73, i % 4)?;
        }
    }
    fs::write(p.join("train.csv"), rows)?;
    fs::write(p.join("validation.csv"), "visit,x,grade\n6,4,1\n6,2,0\n")?;
    fs::write(
        p.join("rank.yaml"),
        r#"version: 1
data: {train: train.csv, validation: validation.csv}
schema: {task: ranking, target: grade, group: visit, features: [x]}
training: {epochs: 3, shuffle_batches: 3, batch_size: 512, threads: 4, dropout: 0.15}
"#,
    )?;
    let check = run(
        p,
        &["check", "rank.yaml", "--preview-query", "2", "--epoch", "2"],
    )?;
    assert_eq!(check["ranking_pairs"]["sampled_queries"], 4);
    let preview = &check["preview"];
    assert_eq!(preview["pairs"].as_array().unwrap().len(), 4096);
    assert_eq!(preview["block_rows"], 257 + 183 + 512);
    let first = preview["first_row"].as_u64().unwrap();
    let size = preview["grades"].as_array().unwrap().len() as u64;
    for pair in preview["pairs"].as_array().unwrap() {
        let [high, low] = [0, 1].map(|i| pair[i].as_u64().unwrap());
        assert!((first..first + size).contains(&high) && (first..first + size).contains(&low));
        assert!((high - first) % 4 > (low - first) % 4);
    }
    assert!(
        !exec(
            p,
            &[
                "check",
                "rank.yaml",
                "--preview-query",
                "1",
                "--preview-batch",
                "1"
            ]
        )?
        .status
        .success()
    );
    run(p, &["train", "rank.yaml", "--run", "full"])?;
    let paused = run(
        p,
        &["train", "rank.yaml", "--run", "split", "--max-steps", "7"],
    )?;
    let prior = run(
        p,
        &["check", "rank.yaml", "--preview-query", "1", "--epoch", "2"],
    )?;
    assert_eq!(
        paused["rows_in_epoch"],
        size + prior["preview"]["grades"].as_array().unwrap().len() as u64
    );
    let completed = run(p, &["resume", "split"])?;
    assert_eq!(completed["updates"], 15);
    for name in ["latest.safetensors", "best.safetensors"] {
        same_tensors(&p.join("full").join(name), &p.join("split").join(name))?;
    }
    let initial = fs::read_to_string(p.join("rank.yaml"))?;
    fs::write(
        p.join("swap.yaml"),
        initial.replace("epochs: 3", "epochs: 3, rank_weighting: ndcg_at_10"),
    )?;
    let swap = run(
        p,
        &["check", "swap.yaml", "--preview-query", "2", "--epoch", "2"],
    )?;
    assert_eq!(check["preview"], swap["preview"]);
    run(p, &["train", "swap.yaml", "--run", "weighted"])?;
    run(
        p,
        &["train", "swap.yaml", "--run", "paused", "--max-steps", "7"],
    )?;
    let recipe = p.join("paused/config.toml");
    let saved = fs::read_to_string(&recipe)?;
    assert!(saved.contains("ndcg_at_10"));
    fs::write(&recipe, saved.replace("ndcg_at_10", "uniform"))?;
    reject(p, &["resume", "paused"], "config differs")?;
    fs::write(&recipe, saved)?;
    assert_eq!(run(p, &["resume", "paused"])?["updates"], 15);
    for name in ["latest.safetensors", "best.safetensors"] {
        same_tensors(&p.join("weighted").join(name), &p.join("paused").join(name))?;
    }
    Ok(())
}

#[test]
fn ranking_shuffles_match_full_raw_rescoring_with_ties_and_missing_values() -> Result<()> {
    use rand::{SeedableRng, seq::SliceRandom};
    use rand_chacha::ChaCha8Rng;
    use std::fmt::Write;
    use tabrivet::PermutationOptions;

    let dir = tempfile::tempdir()?;
    let p = dir.path();
    let csv = p.join("validation.csv");
    let shuffled = p.join("replayed.csv");
    let header = "visit,x,genre,grade\n";
    // In training x has mean zero. An actual zero and a blank therefore
    // differ only by the missing flag. Two unseen levels also encode alike.
    let mut train = header.to_owned();
    for i in 0..12 {
        writeln!(train, "{i:02},-1,art,0\n{i:02},1,math,2\n{i:02},,art,1")?;
    }
    fs::write(p.join("train.csv"), train)?;
    fs::write(
        p.join("rank.yaml"),
        r#"version: 1
data: {train: train.csv, validation: validation.csv}
schema: {task: ranking, target: grade, group: visit, features: [x], categorical: [genre]}
model: {width: 8, blocks: 1}
training: {epochs: 2, batch_size: 8}
"#,
    )?;
    // Give the CSV and query-local scorers identical batch shapes: LibTorch
    // GEMM rounding can break ties differently on a short tile. Native scoring
    // below also exercises unaligned boundaries. Query 1 has all scores
    // tied and unequal grades: it must consume draws even though all sets
    // are constant. The zero-gain query right after it must consume none.
    let size = 19;
    let queries = [
        (size, true),
        (2 * size, true),
        (2 * size, false),
        (size, true),
        (7 * size, true),
        (1, true),
    ];
    let rows = |replay: Option<&[Vec<usize>]>, columns: &[&str]| -> Result<String> {
        let mut text = header.to_owned();
        for (q, (n, active)) in queries.into_iter().enumerate() {
            for i in 0..n {
                let j = replay.map_or(i, |order| order[q][i]);
                let index = |name| if columns.contains(&name) { j } else { i };
                let x = match q {
                    0 | 1 => "0",
                    3 => ["0", ""][index("x") % 2],
                    _ => ["0", "", "0", "0", "-1", "1"][index("x") % 6],
                };
                let genre = match q {
                    1 | 3 => ["poetry", "history"][index("genre") % 2], // both unseen
                    _ => ["art", "art", "poetry", "history", "", "math"][index("genre") % 6],
                };
                let grade = if active { (i + 1) % 4 } else { 0 };
                writeln!(text, "{q},{x},{genre},{grade}")?;
            }
        }
        Ok(text)
    };
    fs::write(&csv, rows(None, &[])?)?;
    let config = tabrivet::Config::load(&p.join("rank.yaml"))?;
    let model = tabrivet::fit(&config, p.join("run"))?;
    let options = PermutationOptions {
        seed: 123,
        repeats: 6,
        sample_rows: None,
    };
    let groups: &[&[&str]] = &[&["x"], &["genre"], &["x", "genre"]];
    let report = model.grouped_permutation_importance(&csv, size, options, groups)?;
    let mut rng = ChaCha8Rng::seed_from_u64(options.seed);
    rng.set_stream(1);
    let mut orders = vec![Vec::new(); options.repeats];
    for (n, active) in queries {
        for round in &mut orders {
            let mut donors: Vec<_> = (0..n).collect();
            if active {
                donors.shuffle(&mut rng);
            }
            round.push(donors);
        }
    }
    let ndcg = |m: &tabrivet::Metrics| match m {
        tabrivet::Metrics::Ranking { ndcg_at_10, .. } => *ndcg_at_10,
        _ => unreachable!(),
    };
    let baseline = model.evaluate(&csv, size)?;
    assert_eq!(report.baseline, baseline);
    assert!(matches!(
        baseline,
        tabrivet::Metrics::Ranking {
            groups: 6,
            skipped_zero_gain: 1,
            ..
        }
    ));
    assert_eq!(report.groups.len(), groups.len());
    for group in &report.groups {
        let columns = group
            .features
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>();
        assert!(group.per_shuffle.windows(2).any(|w| w[0] != w[1]));
        for (order, &delta) in orders.iter().zip(&group.per_shuffle) {
            fs::write(&shuffled, rows(Some(order), &columns)?)?;
            assert_eq!(
                delta,
                ndcg(&baseline) - ndcg(&model.evaluate(&shuffled, size)?)
            );
        }
    }
    #[cfg(not(feature = "torch"))]
    assert_eq!(
        report,
        model
            .with_threads(4)?
            .grouped_permutation_importance(&csv, 128, options, groups)?
    );
    Ok(())
}

#[test]
fn mixed_permutation_matches_swapping_raw_measurements_and_categories_together() -> Result<()> {
    use tabrivet::PermutationOptions;
    let dir = tempfile::tempdir()?;
    let mut config = tabrivet::Config::load("examples/mpg/regression.yaml".as_ref())?;
    config.training.epochs = 2;
    let model = tabrivet::fit(&config, dir.path().join("mpg"))?;
    let csv = dir.path().join("two.csv");
    let swapped = dir.path().join("swapped.csv");
    let header = "mpg,cylinders,displacement,horsepower,weight,acceleration,year,origin\n";
    fs::write(
        &csv,
        format!("{header}12,8,360,180,4100,10,78,1\n39,4,100,,,15,80,new\n"),
    )?;
    fs::write(
        &swapped,
        format!("{header}12,8,360,,,10,78,new\n39,4,100,180,4100,15,80,1\n"),
    )?;
    let options = PermutationOptions {
        repeats: 32,
        seed: 7,
        sample_rows: None,
    };
    let joint = &["horsepower", "origin", "weight"][..];
    let alone = model.grouped_permutation_importance(&csv, 1, options, &[joint])?;
    let report = model.grouped_permutation_importance(
        &csv,
        1,
        options,
        &[&["origin"], joint, &["weight", "horsepower"]],
    )?;
    let effect = &alone.groups[0];
    assert!(report.groups.contains(effect));
    assert_eq!(report.baseline, model.evaluate(&csv, 1)?);
    let delta = model.evaluate(&swapped, 1)?.score() - report.baseline.score();
    assert!(delta.abs() > 1e-4);
    // With a single donor per row these two cars can only stay or swap.
    // Check the complete distribution against the raw CSV swap.
    let p = effect.loss_increase / delta;
    assert!((0.1..0.9).contains(&p));
    assert_eq!(effect.per_shuffle.len(), 32);
    assert!(effect.per_shuffle.iter().all(|&x| x == 0. || x == delta));
    assert!((32. * p - (32. * p).round()).abs() < 1e-9);
    assert!((effect.stddev - delta.abs() * (p * (1. - p)).sqrt()).abs() < 1e-9);
    Ok(())
}

#[test]
fn mixed_batches_keep_csv_order_with_unseen_levels_and_missing_values() -> Result<()> {
    use tabrivet::Row;
    let dir = tempfile::tempdir()?;
    let mut config = tabrivet::Config::load("examples/mpg/regression.yaml".as_ref())?;
    config.training.epochs = 2;
    let model = tabrivet::fit(&config, dir.path().join("mpg"))?;
    #[cfg(not(feature = "torch"))]
    let model = model.with_threads(4)?;
    let cars = [
        Row::new(
            &[
                Some(4.),
                Some(105.),
                None,
                Some(2200.),
                Some(15.),
                Some(80.),
            ],
            &[Some("2")],
        ),
        Row::new(
            &[Some(6.), Some(180.), Some(110.), None, Some(17.), Some(73.)],
            &[None],
        ),
        Row::new(
            &[
                None,
                Some(125.),
                Some(95.),
                Some(2450.),
                Some(16.),
                Some(75.),
            ],
            &[Some("new")],
        ),
    ];
    let rows: Vec<_> = cars.iter().copied().cycle().take(257).collect();
    let preds = model.predict_mixed_batch(&rows)?;
    let hidden = model.embed_batch(&rows)?;
    assert_eq!(hidden.width(), config.model.width);
    assert_eq!((preds.len(), hidden.rows().len()), (257, 257));
    let input = dir.path().join("cars.csv");
    std::fs::write(
        &input,
        "year,weight,origin,cylinders,acceleration,horsepower,displacement\n80,2200,2,4,15,,105\n73,,,6,17,110,180\n75,2450,new,,16,95,125\n",
    )?;
    let out = dir.path().join("predictions.csv");
    model.predict_csv(&input, &out, 2)?;
    let expected = csv::Reader::from_path(out)?
        .deserialize::<(f64,)>()
        .collect::<csv::Result<Vec<_>>>()?;
    let expected_vectors = cars
        .iter()
        .map(|r| model.embed_mixed(r.numeric, r.categorical))
        .collect::<Result<Vec<_>>>()?;
    for (i, (prediction, vector)) in preds.iter().zip(hidden.rows()).enumerate() {
        let Prediction::Regression { prediction } = prediction else {
            panic!("wrong task")
        };
        assert!((prediction - expected[i % 3].0).abs() < 1e-4);
        for (a, b) in vector.iter().zip(&expected_vectors[i % 3]) {
            assert!((a - b).abs() < 1e-5);
        }
    }
    assert!(model.embed_batch(&[]).is_err());
    assert!(
        model
            .predict_mixed_batch(&[cars[0], Row::new(cars[1].numeric, &[])])
            .is_err()
    );
    Ok(())
}

#[test]
fn count_model_resumes_exactly_and_selects_by_deviance() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let p = dir.path();
    fs::write(
        p.join("counts.yaml"),
        "\
version: 1
data: {train: train.csv, validation: validation.csv}
schema: {task: poisson, target: count, features: [x]}
model: {width: 8, blocks: 0}
training: {epochs: 8, batch_size: 128, threads: 2, patience: 0, learning_rate: 0.02}
",
    )?;
    let mut training = String::from("x,count\n");
    training.push_str(&"0,0\n1,6\n".repeat(131));
    fs::write(p.join("train.csv"), training)?;
    fs::write(p.join("validation.csv"), "x,count\n0,0\n1,6\n1,5\n")?;
    let report = run(p, &["train", "counts.yaml", "--run", "full", "--quiet"])?;
    let best = &report["best"]["metrics"];
    assert_eq!(best["kind"], "poisson");
    assert!(best["mean_deviance"].as_f64().unwrap() < 1., "{best}");
    run(
        p,
        &[
            "train",
            "counts.yaml",
            "--run",
            "split",
            "--quiet",
            "--max-steps",
            "5",
        ],
    )?;
    run(p, &["resume", "split", "--quiet"])?;
    for name in ["latest.safetensors", "best.safetensors"] {
        same_tensors(&p.join("full").join(name), &p.join("split").join(name))?;
    }
    let model = "split/best.safetensors";
    run(
        p,
        &[
            "predict",
            model,
            "validation.csv",
            "--threads",
            "2",
            "-o",
            "rates.csv",
        ],
    )?;
    let mut deviance = 0.;
    let mut squared = 0.;
    for (item, y) in csv::Reader::from_path(p.join("rates.csv"))?
        .records()
        .zip([0., 6., 5.])
    {
        let mean: f64 = item?[0].parse()?;
        assert!(mean.is_finite() && mean > 0.);
        squared += (mean - y).powi(2);
        deviance += 2. * (mean - y + if y == 0. { 0. } else { y * (y / mean).ln() });
    }
    assert!((best["mean_deviance"].as_f64().unwrap() - deviance / 3.).abs() < 1e-8);
    assert!((best["rmse"].as_f64().unwrap() - (squared / 3.).sqrt()).abs() < 1e-8);
    Ok(())
}

#[test]
fn paired_quantiles_share_inputs_and_bind_both_models() -> Result<()> {
    use tabrivet::{Calibration, Region, Row};
    let dir = tempfile::tempdir()?;
    let p = dir.path();
    fixture(p)?;
    let config = fs::read_to_string(p.join("tables/reg.toml"))?.replace(
        "features = [\"x\", \"x2\"]",
        "features = [\"x\"]\ncategorical = [\"x2\"]",
    );
    for (name, quantile) in [("low", 0.1), ("high", 0.9)] {
        let file = format!("tables/{name}.toml");
        let text = config.replace(
            "task = \"regression\"",
            &format!("task = \"quantile\"\nquantile = {quantile}"),
        );
        fs::write(p.join(&file), text)?;
        run(p, &["train", &file, "--run", name, "--quiet"])?;
    }
    let (lo, hi) = ("low/best.safetensors", "high/best.safetensors");
    let lower = Predictor::load(&p.join(lo), Backend::Cpu)?;
    let upper = Predictor::load(&p.join(hi), Backend::Cpu)?;
    // A missing number, an unseen category and a reordered CSV header.
    let values = [[Some(2.)], [Some(30.)], [None], [Some(12.)]];
    let categories = [[Some("1")], [Some("2")], [Some("new")], [None]];
    let rows: Vec<_> = values
        .iter()
        .zip(&categories)
        .map(|(x, c)| Row::new(x, c))
        .collect();
    fs::write(
        p.join("cal.csv"),
        "x2,y,x\n1,-100,2\n2,90,30\nnew,30,\n,200,12\n",
    )?;
    fs::write(p.join("raw.csv"), "x,x2\n2,1\n30,2\n,new\n12,\n")?;
    let raw = |model: &Predictor, i: usize| -> Result<f64> {
        let Prediction::Regression { prediction } =
            model.predict_mixed(&values[i], &categories[i])?
        else {
            unreachable!()
        };
        Ok(prediction)
    };
    let mut bands = Vec::new();
    let mut distances = Vec::new();
    for (i, label) in [-100_f64, 90., 30., 200.].into_iter().enumerate() {
        let mut pair = [raw(&lower, i)?, raw(&upper, i)?];
        pair.sort_by(f64::total_cmp);
        distances.push((label - label.clamp(pair[0], pair[1])).abs());
        bands.push(pair);
    }
    distances.sort_by(f64::total_cmp);
    run(
        p,
        &[
            "calibrate",
            lo,
            "cal.csv",
            "--upper-model",
            hi,
            "--coverage",
            "60",
            "--batch-size",
            "3",
            "-o",
            "bands.json",
        ],
    )?;
    let cutoff = Calibration::load(&p.join("bands.json"))?;
    assert!(cutoff.is_paired());
    assert_eq!(cutoff.threshold(), distances[2]);
    assert_eq!(
        cutoff,
        lower.calibrate_quantiles(&upper, &p.join("cal.csv"), 1, 60)?
    );
    let calibrated = lower.calibrated_quantiles(&upper, &cutoff)?;
    let regions = calibrated.predict_mixed_batch(&rows)?;
    run(
        p,
        &[
            "predict",
            lo,
            "raw.csv",
            "--calibration",
            "bands.json",
            "--upper-model",
            hi,
            "--threads",
            "2",
            "-o",
            "out.csv",
        ],
    )?;
    let csv = csv::Reader::from_path(p.join("out.csv"))?
        .deserialize::<[f64; 3]>()
        .collect::<std::result::Result<Vec<_>, _>>()?;
    for (i, &[a, b]) in bands.iter().enumerate() {
        let expected = [a.midpoint(b), a - distances[2], b + distances[2]];
        assert_eq!(csv[i], expected);
        assert_eq!(
            regions[i],
            Region::Interval {
                prediction: expected[0],
                lower: expected[1],
                upper: expected[2]
            }
        );
        assert_eq!(
            regions[i],
            calibrated.predict_mixed(&values[i], &categories[i])?
        );
    }
    fs::write(p.join("fresh.csv"), "x2,y,x\n1,0,2\n2,9000,30\n")?;
    let report = run(
        p,
        &[
            "evaluate",
            lo,
            "fresh.csv",
            "--calibration",
            "bands.json",
            "--upper-model",
            hi,
        ],
    )?;
    assert_eq!(report["rows"], 2);
    let width = (csv[0][2] - csv[0][1] + (csv[1][2] - csv[1][1])) / 2.;
    assert_eq!(report["mean_width"], width);
    assert!(calibrated.evaluate(&p.join("cal.csv"), 1).is_err());
    reject(
        p,
        &["evaluate", lo, "fresh.csv", "--calibration", "bands.json"],
        "upper model required",
    )?;
    reject(
        p,
        &[
            "evaluate",
            lo,
            "fresh.csv",
            "--calibration",
            "bands.json",
            "--upper-model",
            "high/latest.safetensors",
        ],
        "different model",
    )?;
    reject(
        p,
        &[
            "calibrate",
            hi,
            "cal.csv",
            "--upper-model",
            lo,
            "-o",
            "bad.json",
        ],
        "increasing quantile order",
    )?;
    // Only the upper checkpoint remembers its training and validation hashes.
    reject(
        p,
        &[
            "calibrate",
            lo,
            "tables/val.csv",
            "--upper-model",
            "high/latest.safetensors",
            "-o",
            "bad.json",
        ],
        "separate split",
    )?;
    assert!(!p.join("bad.json").exists());
    Ok(())
}

#[test]
fn quantile_coverage_and_pinball_are_in_original_units() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let p = dir.path();
    let mpg = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/mpg");
    let config = mpg.join("quantile.yaml");
    run(p, &["train", config.to_str().unwrap(), "--run", "model"])?;
    let model = Predictor::load(&p.join("model/best.safetensors"), Backend::Cpu)?;
    let val = mpg.join("validation.csv");
    let summary = model.evaluate(&val, 13)?;
    let tabrivet::Metrics::Quantile {
        quantile,
        pinball,
        coverage,
        rows,
    } = summary
    else {
        unreachable!()
    };
    assert_eq!((quantile, rows), (0.9, 58));
    let output = p.join("predictions.csv");
    model.predict_csv(&val, &output, 13)?;
    let mut errors = vec![];
    for (actual, predicted) in csv::Reader::from_path(val)?
        .records()
        .zip(csv::Reader::from_path(output)?.records())
    {
        errors.push(actual?[0].parse::<f32>()? as f64 - predicted?[0].parse::<f64>()?);
    }
    let expected = errors
        .iter()
        .map(|&e| if e > 0. { 0.9 * e } else { -0.1 * e })
        .sum::<f64>()
        / rows as f64;
    assert!((pinball - expected).abs() < 1e-10);
    assert_eq!(
        coverage,
        errors.iter().filter(|&&e| e <= 0.).count() as f64 / rows as f64
    );
    Ok(())
}
