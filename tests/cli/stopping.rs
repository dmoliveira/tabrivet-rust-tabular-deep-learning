use super::{Result, check_peak_ram, fixture, fs, reject, run, same_tensors};

#[test]
fn checkpoint_interval_preserves_selection_and_resumable_state() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let p = dir.path();
    fixture(p)?;
    let recipe = "tables/reg.toml";
    let text =
        fs::read_to_string(p.join(recipe))?.replace("checkpoint_steps = 4", "checkpoint_steps = 0");
    fs::write(p.join(recipe), &text)?;
    let baseline = run(p, &["train", recipe, "--run", "baseline"])?;
    assert_eq!(baseline["saves"]["checkpoints"], 4);
    assert!(!fs::read_to_string(p.join("baseline/config.toml"))?.contains("checkpoint_epochs"));
    for value in [0, 1_000_001] {
        fs::write(
            p.join(recipe),
            format!("{text}\ncheckpoint_epochs = {value}\n"),
        )?;
        reject(p, &["check", recipe], "checkpoint_epochs")?;
    }
    fs::write(p.join(recipe), format!("{text}\ncheckpoint_epochs = 3\n"))?;
    let full = run(p, &["train", recipe, "--run", "full"])?;
    assert_eq!(full["best"], baseline["best"]);
    assert_eq!(full["saves"]["checkpoints"], 2);
    assert!(
        full["saves"]["elapsed_seconds"].as_f64().unwrap()
            <= full["elapsed_seconds"].as_f64().unwrap()
    );
    let prior = run(p, &["inspect", "full/previous.safetensors"])?;
    assert_eq!(prior["progress"]["completed_epochs"], 3);
    same_tensors(
        &p.join("baseline/best.safetensors"),
        &p.join("full/best.safetensors"),
    )?;

    // Five updates per epoch. Both an epoch boundary and a mid-epoch
    // pause must publish the best model even before the first scheduled save.
    for (name, steps) in [("boundary", "5"), ("middle", "7")] {
        let part = run(p, &["train", recipe, "--run", name, "--max-steps", steps])?;
        assert_eq!(part["status"], "paused");
        assert_eq!(part["saves"]["checkpoints"], 1);
        assert_eq!(part["saves"]["exports"], 1);
        assert_eq!(part["best"]["epoch"], 1);
        let saved = run(p, &["inspect", &format!("{name}/latest.safetensors")])?;
        assert_eq!(saved["progress"]["updates"], part["updates"]);
    }
    same_tensors(
        &p.join("boundary/best.safetensors"),
        &p.join("middle/best.safetensors"),
    )?;
    run(p, &["resume", "middle"])?;
    fs::write(p.join("full/latest.safetensors"), "truncated")?;
    let recovered = run(p, &["resume", "full"])?;
    assert_eq!(recovered["recovered_previous"], true);
    assert_eq!(recovered["rows_this_invocation"], 40);
    for file in ["best.safetensors", "latest.safetensors"] {
        same_tensors(&p.join("full").join(file), &p.join("middle").join(file))?;
    }
    Ok(())
}

#[test]
fn step_checkpoints_and_early_stops_commit_a_pending_best() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let p = dir.path();
    fixture(p)?;
    let recipe = "tables/reg.toml";
    let text = fs::read_to_string(p.join(recipe))?;
    // Select epoch 1 and stop at epoch 3. Interval 5 alone would save neither.
    let text = format!(
        "{}\ncheckpoint_epochs = 5\nmin_delta = 1000.0\n",
        text.replace("patience = 0", "patience = 2")
    );
    for (name, step) in [
        ("stop", 0),
        ("boundary", 10),
        ("inside", 8),
        ("coincident", 15),
    ] {
        fs::write(
            p.join(recipe),
            text.replace(
                "checkpoint_steps = 4",
                &format!("checkpoint_steps = {step}"),
            ),
        )?;
        let fit = run(p, &["train", recipe, "--run", name])?;
        assert_eq!(fit["status"], "early_stopped");
        assert_eq!(fit["updates"], 15);
        assert_eq!(fit["best"]["epoch"], 1);
        assert_eq!(fit["saves"]["exports"], 1);
        let earlier = if step < 15 { step } else { 0 };
        assert_eq!(
            fit["saves"]["checkpoints"],
            if earlier == 0 { 1 } else { 2 }
        );
        let prior = run(p, &["inspect", &format!("{name}/previous.safetensors")])?;
        assert_eq!(prior["progress"]["updates"], earlier);
        if step != 0 {
            same_tensors(
                &p.join("stop/best.safetensors"),
                &p.join(name).join("best.safetensors"),
            )?;
        }
    }
    Ok(())
}

#[test]
fn min_delta_keeps_an_earlier_checkpoint_across_pause_and_stop() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let p = dir.path();
    fixture(p)?;
    let recipe = "tables/reg.toml";
    let text = fs::read_to_string(p.join(recipe))?;
    // Force the margin above any possible gain. Five updates per epoch.
    let large = format!("{text}\nmin_delta = 1000.0\n");
    fs::write(p.join(recipe), &large)?;
    let capped = run(p, &["train", recipe, "--run", "all"])?;
    assert_eq!(capped["status"], "completed");
    assert_eq!(capped["completed_epochs"], 4);
    assert_eq!(capped["best"]["epoch"], 1);
    assert!(
        capped["last"]["rmse"].as_f64().unwrap()
            < capped["best"]["metrics"]["rmse"].as_f64().unwrap()
    );

    fs::write(
        p.join(recipe),
        large.replace("patience = 0", "patience = 2"),
    )?;
    let full = run(p, &["train", recipe, "--run", "full"])?;
    assert_eq!(full["status"], "early_stopped");
    assert_eq!(full["completed_epochs"], 3);
    assert_eq!(full["best"], capped["best"]);
    let part = run(p, &["train", recipe, "--run", "part", "--max-steps", "11"])?;
    assert_eq!(part["status"], "paused");
    assert_eq!(part["completed_epochs"], 2);
    let paused = run(p, &["preview-stopping", "part", "--patience", "1,2"])?;
    check_peak_ram(&paused);
    assert_eq!(paused["previews"][0]["metrics"], full["best"]["metrics"]);
    assert_eq!(paused["previews"][0]["completed_epochs"], 2);
    assert_eq!(paused["previews"][1]["required_epoch"], 3);
    let saved = p.join("part/config.toml");
    let frozen = fs::read_to_string(&saved)?;
    assert!(frozen.contains("min_delta = 1000"));
    fs::write(&saved, frozen.replace("min_delta = 1000", "min_delta = 1"))?;
    reject(p, &["resume", "part"], "config differs from checkpoint")?;
    fs::write(&saved, frozen)?;
    let resumed = run(p, &["resume", "part"])?;
    assert_eq!(resumed["status"], full["status"]);
    assert_eq!(resumed["updates"], 15);
    assert_eq!(resumed["recovered_previous"], false);
    for file in ["best.safetensors", "latest.safetensors"] {
        same_tensors(&p.join("full").join(file), &p.join("part").join(file))?;
    }
    let again = run(p, &["resume", "part", "--epochs", "10"])?;
    assert_eq!(again["rows_this_invocation"], 0);
    assert_eq!(again["status"], "early_stopped");
    let preview = run(p, &["preview-stopping", "part"])?;
    assert_eq!(preview["epoch_limit"], 10);
    let chosen = &preview["previews"][0];
    assert_eq!(chosen["min_delta"], 1000.);
    assert_eq!(chosen["patience"], 2);
    assert_eq!(chosen["metrics"], full["best"]["metrics"]);
    assert_eq!(chosen["completed_epochs"], full["completed_epochs"]);
    assert_eq!(chosen["early_stopped"], true);
    Ok(())
}

#[test]
fn min_delta_grid_checks_candidates_and_preserves_zero_identity() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let p = dir.path();
    fixture(p)?;
    let recipe = "tables/reg.toml";
    let grid = "margin.yaml";
    let args = ["tune", recipe, "--grid", grid, "--run", "search"];
    for list in ["[-0.1, 0]", "[0, 0.0]", "[]"] {
        fs::write(p.join(grid), format!("min_delta: {list}\n"))?;
        reject(p, &args, "min_delta")?;
        assert!(!p.join("search").exists());
    }
    let text = fs::read_to_string(p.join(recipe))?;
    for value in ["nan", "inf", "-inf", "-0.01"] {
        fs::write(p.join(recipe), format!("{text}\nmin_delta = {value}\n"))?;
        reject(p, &["check", recipe], "min_delta")?;
    }
    fs::write(p.join(recipe), text)?;
    let original = run(p, &["train", recipe, "--run", "default"])?;
    fs::write(p.join(grid), "min_delta: [1000.0, 0.0]\n")?;
    let report = run(p, &args)?;
    let trials = &report["leaderboard"];
    assert_eq!(trials[0]["number"], 2);
    assert_eq!(
        trials[0]["runs"][0]["best_epoch"],
        original["best"]["epoch"]
    );
    assert!(trials[0]["training"].get("min_delta").is_none());
    assert_eq!(trials[1]["training"]["min_delta"], 1000.);
    assert_eq!(trials[1]["runs"][0]["best_epoch"], 1);
    assert_eq!(trials[1]["runs"][0]["completed_epochs"], 4);
    for file in [
        "best.safetensors",
        "latest.safetensors",
        "previous.safetensors",
    ] {
        same_tensors(
            &p.join("default").join(file),
            &p.join("search/trial-002/seed-42").join(file),
        )?;
    }
    Ok(())
}
