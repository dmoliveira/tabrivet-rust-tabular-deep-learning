use super::{Result, fixture, fs, reject, run, same_tensors};
use serde_json::json;

#[test]
fn encoding_search_reuses_the_draw_and_saves_the_first_seed_of_the_winner() -> Result<()> {
    use tabrivet::{Backend, Config, Predictor};

    let dir = tempfile::tempdir()?;
    let p = dir.path();
    fixture(p)?;
    let recipe = p.join("tables/reg.toml");
    let text = fs::read_to_string(&recipe)?;
    fs::write(
        &recipe,
        text.replace("[training]", "[schema.piecewise_bins]\nx2 = 2\n[training]"),
    )?;
    let args = ["tune", "tables/reg.toml", "--grid", "grid.yaml"];
    let tune = |flags: &[&str]| run(p, &[&args[..], flags].concat());
    let grid = p.join("grid.yaml");
    let spec = "piecewise_bins: [{}, {x: 4}]\nseeds: [7, 42]\nsample: {trials: 1, seed: 13}\n";
    fs::write(&grid, spec)?;
    let plan = tune(&["--dry-run", "--trials", "2"])?;
    assert_eq!(plan["trials"][0]["piecewise_bins"], json!({}));
    assert_eq!(plan["trials"][1]["piecewise_bins"], json!({"x":4}));
    let first = tune(&["--run", "one"])?;
    let pause = tune(&[
        "--trials",
        "2",
        "--extend-from",
        "one",
        "--run",
        "both",
        "--max-fits",
        "1",
    ])?;
    assert_eq!(pause["completed_fits"], 3);
    assert!(!p.join("both/selected.yaml").exists());
    let resume = ["--trials", "2", "--run", "both", "--resume"];
    fs::write(&grid, spec.replace("x: 4", "x: 8"))?;
    reject(p, &[&args[..], &resume].concat(), "tuning plan differs")?;
    fs::write(&grid, spec)?;
    let report = tune(&resume)?;
    let trials = report["leaderboard"].as_array().unwrap();
    assert_eq!(trials.len(), 2);
    let mut scores = vec![];
    for t in trials {
        let number = t["number"].as_u64().unwrap() as usize;
        assert_eq!(
            t["piecewise_bins"],
            plan["trials"][number - 1]["piecewise_bins"]
        );
        if t["number"] == first["leaderboard"][0]["number"] {
            assert_eq!(t["runs"][0]["recovery"], "reused");
            assert_eq!(t["mean_score"], first["leaderboard"][0]["mean_score"]);
        }
        for (i, seed) in [7, 42].iter().enumerate() {
            let fit = &t["runs"][i];
            assert_eq!(fit["seed"], *seed);
            let model = Predictor::load(&p.join(fit["model"].as_str().unwrap()), Backend::Cpu)?;
            assert_eq!(
                json!(model.profile().schema.piecewise_bins),
                t["piecewise_bins"]
            );
        }
        scores.push(t["mean_score"].as_f64().unwrap());
    }
    assert!(scores[0] <= scores[1]);
    let selected = Config::load(&p.join("both/selected.yaml"))?;
    assert_eq!(
        json!(selected.schema.piecewise_bins),
        trials[0]["piecewise_bins"]
    );
    assert_eq!(selected.training.seed, 7);
    assert_eq!(report["selected_model"], trials[0]["runs"][0]["model"]);
    Ok(())
}

#[cfg(not(feature = "torch"))]
#[test]
fn resume_a_paired_member_search_with_a_relocated_grid() -> Result<()> {
    use std::{path::Path, process::Command};
    use tabrivet::{Backend, Config, Predictor};

    let dir = tempfile::tempdir()?;
    let p = dir.path();
    fixture(p)?;
    let drive = p.join("first drive");
    fs::create_dir(&drive)?;
    let spec = "shared_members: [3, 1]\nseeds: [42, 7]\n";
    fs::write(drive.join("grid.yaml"), spec)?;
    let args = ["tune", "tables/reg.toml", "--grid", "@data/grid.yaml"];
    let invoke = |root: &Path, flags: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_tabrivet"))
            .current_dir(p)
            .env("TABRIVET_DATA_ROOT", root)
            .args(args)
            .args(flags)
            .output()
    };
    let pause = invoke(&drive, &["--run", "fits", "--max-fits", "1"])?;
    assert!(pause.status.success(), "{pause:?}");
    let progress: serde_json::Value = serde_json::from_slice(&pause.stdout)?;
    assert_eq!(progress["fits"], 4);
    assert_eq!(progress["next_seed"], 7);

    let moved = p.join("new drive");
    fs::rename(&drive, &moved)?;
    let flags = ["--run", "fits", "--resume"];
    let missing = invoke(&drive, &flags)?;
    assert!(!missing.status.success());
    assert!(String::from_utf8_lossy(&missing.stderr).contains("TABRIVET_DATA_ROOT"));
    let grid = moved.join("grid.yaml");
    fs::write(&grid, spec.replace("[3, 1]", "[3, 2]"))?;
    let changed = invoke(&moved, &flags)?;
    assert!(!changed.status.success());
    assert!(String::from_utf8_lossy(&changed.stderr).contains("tuning plan differs"));
    fs::write(&grid, spec)?;
    let complete = invoke(&moved, &flags)?;
    assert!(complete.status.success(), "{complete:?}");
    let report: serde_json::Value = serde_json::from_slice(&complete.stdout)?;
    let trials = report["leaderboard"].as_array().unwrap();
    assert_eq!(trials.len(), 2);
    let base = Config::load(&p.join("tables/reg.toml"))?;
    for trial in trials {
        let number = trial["number"].as_u64().unwrap();
        for (i, seed) in [42, 7].into_iter().enumerate() {
            let run = &trial["runs"][i];
            assert_eq!(run["seed"], seed);
            if number == 1 && i == 0 {
                assert_eq!(run["recovery"], "reused");
            }
            let file = p.join(run["model"].as_str().unwrap());
            let model = Predictor::load(&file, Backend::Cpu)?;
            let expected = if number == 1 { 3 } else { 1 };
            assert_eq!(model.profile().model.shared_members, expected);
            let metric = model.evaluate(&base.data.validation, 8)?;
            assert_eq!(metric.score(), run["score"]);
        }
    }
    let selected = Config::load(&p.join("fits/selected.yaml"))?;
    assert_eq!(selected.training.seed, 42);
    assert_eq!(json!(selected.model), trials[0]["model"]);
    assert_eq!(report["selected_model"], trials[0]["runs"][0]["model"]);
    Ok(())
}

#[test]
fn planned_budget_matches_exhaustive_trials_and_reuses_no_files() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let p = dir.path();
    fixture(p)?;
    let args = ["tune", "tables/reg.toml", "--grid", "grid.toml"];
    let tune = |name| run(p, &[&args[..], &["--run", name]].concat());
    let grid = p.join("grid.toml");
    let spec = "width = [4, 8]\npatience = [0, 1]\nseeds = [7, 42]\nmin_delta = [1000.0]\n";
    fs::write(&grid, spec)?;
    let all = tune("all")?;
    assert!(all.get("sampling").is_none());
    fs::write(&grid, format!("{spec}[sample]\ntrials = 3\nseed = 29\n"))?;
    let plan = run(p, &[&args[..], &["--dry-run"]].concat())?;
    assert_eq!(plan["total_trials"], 4);
    assert_eq!(plan["fits"], 6);
    assert_eq!(plan["sample"], json!({"seed":29, "trials":3}));
    assert_eq!(fs::read_dir(p)?.count(), 3);
    let sampled = tune("small")?;
    let selected = plan["trials"].as_array().unwrap();
    let ids = selected
        .iter()
        .map(|x| x["number"].as_u64().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(
        sampled["sampling"],
        json!({"total_trials":4,"numbers":ids,"seed":29})
    );
    let kept = all["leaderboard"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|t| ids.contains(&t["number"].as_u64().unwrap()))
        .collect::<Vec<_>>();
    assert_eq!(kept.len(), 3);
    assert_eq!(sampled["leaderboard"].as_array().unwrap().len(), 3);
    for (i, &reference) in kept.iter().enumerate() {
        let t = &sampled["leaderboard"][i];
        let trial = selected
            .iter()
            .find(|v| v["number"] == t["number"])
            .unwrap();
        for k in ["model", "training", "drop_features", "number"] {
            assert_eq!(t[k], trial[k]);
            assert_eq!(t[k], reference[k]);
        }
        assert_eq!(t["mean_score"], reference["mean_score"]);
        for (j, seed) in [7, 42].into_iter().enumerate() {
            let fit = &t["runs"][j];
            let id = t["number"].as_u64().unwrap();
            let file = format!("trial-{id:03}/seed-{seed}/best.safetensors");
            assert_eq!(fit["seed"], seed);
            assert_eq!(fit["metrics"], reference["runs"][j]["metrics"]);
            assert_eq!(
                fit["completed_epochs"],
                if t["training"]["patience"] == 0 { 4 } else { 2 }
            );
            same_tensors(&p.join("all").join(&file), &p.join("small").join(&file))?;
        }
    }
    let winner = &sampled["leaderboard"][0];
    assert_eq!(sampled["selected_model"], winner["runs"][0]["model"]);
    let config = tabrivet::Config::load(&p.join("small/selected.yaml"))?;
    assert_eq!(config.training.seed, 7);
    assert_eq!(json!(config.training), winner["training"]);
    Ok(())
}

#[test]
fn invalid_search_budget_fails_before_an_output_directory_exists() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let p = dir.path();
    fixture(p)?;
    let args = [
        "tune",
        "tables/reg.toml",
        "--grid",
        "search.yaml",
        "--run",
        "result",
    ];
    let sample = |axes: &str, spec: &str| format!("{axes}\nsample: {{{spec}}}\n");
    for (spec, error) in [
        (
            sample("width: [4, 8]", "trials: 0, seed: 42"),
            "sample.trials",
        ),
        (
            sample("width: [4, 8]", "trials: 3, seed: 42"),
            "sample.trials",
        ),
        (
            sample("width: [4, 8]", "trials: 1, seed: 42"),
            "at least two",
        ),
        (sample("width: [4, 8]", "trials: 2"), "invalid YAML"),
        (
            sample("patience: [2, 2]", "trials: 2, seed: 42"),
            "duplicate patience",
        ),
        (
            sample(
                "width: [4, 8]\npatience: [2, 5]\nseeds: [7, 42]\ndrop_features: [[], [y]]",
                "trials: 1, seed: 42",
            ),
            "unique names",
        ),
    ] {
        fs::write(p.join("search.yaml"), spec)?;
        reject(p, &args, error)?;
        assert!(!p.join("result").exists());
    }
    reject(p, &args[..4], "--run")?;
    reject(
        p,
        &[&args[..], &["--dry-run"]].concat(),
        "cannot be used with",
    )?;
    Ok(())
}

#[test]
fn finish_sample_in_three_sessions_without_selecting_on_a_partial_seed_list() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let p = dir.path();
    fixture(p)?;
    fs::write(
        p.join("grid.yaml"),
        "seeds: [7, 42]\nwidth: [4, 8, 16]\nhuber_cutoff: [2]\ndrop_features: [[], [x2]]\nsample: {trials: 3, seed: 29}\n",
    )?;
    let args = ["tune", "tables/reg.toml", "--grid", "grid.yaml"];
    let search = |name, flags: &[&str]| run(p, &[&args[..], &["--run", name], flags].concat());
    let full = search("reference", &[])?;
    let ids = full["sampling"]["numbers"].as_array().unwrap();
    let first = ids[0].as_u64().unwrap();
    let root = p.join("steps");
    let saved = root.join(format!("trial-{first:03}/seed-7"));
    let capture = || -> Result<Vec<Vec<u8>>> {
        [
            "metrics.jsonl",
            "result.json",
            "latest.safetensors",
            "best.safetensors",
        ]
        .iter()
        .map(|file| Ok(fs::read(saved.join(file))?))
        .collect()
    };
    let pause = |done, trial: &serde_json::Value| {
        json!({
            "status":"paused","completed_fits":done,"fits":6,"next_trial":trial,"next_seed":42
        })
    };
    assert_eq!(search("steps", &["--max-fits", "1"])?, pause(1, &ids[0]));
    let before = capture()?;
    assert_eq!(
        search("steps", &["--resume", "--max-fits", "2"])?,
        pause(3, &ids[1])
    );
    for file in ["selected.yaml", "report.json"] {
        assert!(!root.join(file).exists());
    }
    let finished = search("steps", &["--resume", "--max-fits", "3"])?;
    assert_eq!(before, capture()?);
    assert_eq!(finished["sampling"], full["sampling"]);
    assert_eq!(
        finished["selected_model"],
        finished["leaderboard"][0]["runs"][0]["model"]
    );
    assert_eq!(
        fs::read(root.join("selected.yaml"))?,
        fs::read(p.join("reference/selected.yaml"))?
    );
    for (i, expected) in full["leaderboard"].as_array().unwrap().iter().enumerate() {
        let trial = &finished["leaderboard"][i];
        for key in [
            "number",
            "training",
            "buffers",
            "huber",
            "drop_features",
            "mean_score",
            "stddev",
        ] {
            assert_eq!(trial[key], expected[key], "{key}");
        }
        let pos = ids.iter().position(|id| *id == trial["number"]).unwrap();
        for seed in 0..2 {
            let result = &trial["runs"][seed];
            let matched = &expected["runs"][seed];
            for key in ["seed", "metrics", "score", "best_epoch", "completed_epochs"] {
                assert_eq!(result[key], matched[key], "{key}");
            }
            if 2 * pos + seed < 3 {
                assert_eq!(result["recovery"], "reused");
            } else {
                assert!(result.get("recovery").is_none());
            }
            same_tensors(
                &p.join(result["model"].as_str().unwrap()),
                &p.join(matched["model"].as_str().unwrap()),
            )?;
        }
    }
    reject(
        p,
        &[&args[..], &["--run", "steps", "--resume"]].concat(),
        "already complete",
    )?;
    // Loss of the last publication is recoverable even with no fits left.
    fs::remove_file(root.join("report.json"))?;
    let published = search("steps", &["--resume"])?;
    for trial in published["leaderboard"].as_array().unwrap() {
        assert!(
            trial["runs"]
                .as_array()
                .unwrap()
                .iter()
                .all(|fit| fit["recovery"] == "reused")
        );
    }
    Ok(())
}

#[test]
fn recover_mid_epoch_only_for_the_matching_search() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let p = dir.path();
    fixture(p)?;
    fs::write(p.join("grid.yaml"), "seeds: [7, 42, 123]\n")?;
    let args = ["tune", "tables/reg.toml", "--grid", "grid.yaml", "--run"];
    let resume = [&args[..], &["steps", "--resume"]].concat();
    let reference = run(p, &[&args[..], &["reference"]].concat())?;
    run(p, &[&args[..], &["steps", "--max-fits", "2"]].concat())?;
    let seed = "steps/trial-001/seed-42";
    let fit = p.join(seed);
    // Simulate losing the last commit. At update 16 the trainer had
    // completed three epochs plus one of the five batches in epoch four.
    fs::remove_file(fit.join("result.json"))?;
    fs::write(fit.join("latest.safetensors"), b"torn")?;
    let previous = fit.join("previous.safetensors");
    let checkpoint = tabrivet::artifact::inspect(&previous)?
        .header
        .progress
        .unwrap();
    assert_eq!((checkpoint.updates, checkpoint.rows_in_epoch()), (16, 8));
    reject(p, &["resume", seed], "tune --resume")?;
    let log = fs::read(fit.join("metrics.jsonl"))?;
    let backup = fs::read(&previous)?;
    run(
        p,
        &[
            "train",
            "tables/reg.toml",
            "--run",
            "foreign",
            "--max-steps",
            "15",
        ],
    )?;
    fs::copy(p.join("foreign/latest.safetensors"), &previous)?;
    reject(p, &resume, "differs from planned tuning fit")?;
    assert_eq!(log, fs::read(fit.join("metrics.jsonl"))?);
    fs::write(&previous, backup)?;
    let result = run(p, &resume)?;
    let runs = &result["leaderboard"][0]["runs"];
    assert_eq!(runs[0]["recovery"], "reused");
    assert_eq!(runs[1]["recovery"], "resumed");
    assert!(runs[2].get("recovery").is_none());
    assert_eq!(
        runs[1]["metrics"],
        reference["leaderboard"][0]["runs"][1]["metrics"]
    );
    let expected = p.join("reference/trial-001/seed-42");
    for file in ["latest.safetensors", "best.safetensors"] {
        same_tensors(&fit.join(file), &expected.join(file))?;
    }
    let events = fs::read_to_string(fit.join("metrics.jsonl"))?;
    let last: serde_json::Value = serde_json::from_str(events.lines().last().unwrap())?;
    assert_eq!(last["rows_processed"], 32);
    Ok(())
}

#[test]
fn reject_changed_plan_inputs_gaps_and_swapped_models_before_advancing() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let p = dir.path();
    fixture(p)?;
    let grid = p.join("grid.yaml");
    let spec = "seeds: [7, 42, 123]\n";
    fs::write(&grid, spec)?;
    let args = [
        "tune",
        "tables/reg.toml",
        "--grid",
        "grid.yaml",
        "--run",
        "search",
    ];
    let resume = [&args[..], &["--resume"]].concat();
    reject(p, &resume, "search.lock")?;
    reject(p, &[&args[..], &["--max-fits", "0"]].concat(), "positive")?;
    for flags in [&["--resume"][..], &["--max-fits", "1"]] {
        reject(
            p,
            &[&args[..4], &["--dry-run"], flags].concat(),
            "cannot be used with",
        )?;
    }
    assert!(!p.join("search").exists());
    run(p, &[&args[..], &["--max-fits", "2"]].concat())?;
    let root = p.join("search");
    let a = root.join("trial-001/seed-7");
    let b = root.join("trial-001/seed-42");
    let lock = fs::File::options()
        .read(true)
        .write(true)
        .open(root.join("search.lock"))?;
    lock.try_lock()?;
    reject(p, &resume, "already in use")?;
    lock.unlock()?;
    drop(lock);
    fs::write(&grid, "seeds: [42, 7, 123]\n")?;
    reject(p, &resume, "plan differs")?;
    fs::write(&grid, spec)?;
    fs::rename(&a, p.join("moved"))?;
    reject(p, &resume, "prefix")?;
    fs::rename(p.join("moved"), &a)?;
    for (path, bytes, error) in [
        (
            p.join("tables/val.csv"),
            b"changed".to_vec(),
            "validation data changed",
        ),
        (
            a.join("result.json"),
            fs::read(b.join("result.json"))?,
            "checksum mismatch",
        ),
        (
            a.join("result.json"),
            vec![b' '; 4097],
            "oversized tuning result",
        ),
        (
            b.join("best.safetensors"),
            fs::read(a.join("best.safetensors"))?,
            "saved model differs",
        ),
        (
            b.join("config.toml"),
            fs::read(a.join("config.toml"))?,
            "saved fit differs",
        ),
    ] {
        let original = fs::read(&path)?;
        fs::write(&path, bytes)?;
        reject(p, &resume, error)?;
        fs::write(&path, original)?;
    }
    assert!(!root.join("trial-001/seed-123").exists());
    assert!(!root.join("report.json").exists());
    assert!(!root.join("selected.yaml").exists());
    Ok(())
}
