use super::{Command, Path, Result, Value, fixture, fs, same_tensors};

fn invoke(p: &Path, root: Option<&Path>, args: &[&str]) -> Result<Value> {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_tabrivet"));
    cmd.current_dir(p)
        .env_remove("TABRIVET_RUN_ROOT")
        .env("TABRIVET_DATA_ROOT", p.join("tables"))
        .args(args);
    if let Some(path) = root {
        cmd.env("TABRIVET_RUN_ROOT", path);
    }
    let out = cmd.output()?;
    let message = String::from_utf8_lossy(&out.stderr);
    anyhow::ensure!(out.status.success(), "{args:?}: {message}");
    Ok(serde_json::from_slice(&out.stdout)?)
}

const TRAIN: &[&str] = &["train", "@data/reg.toml", "--run"];
const TUNE: &[&str] = &["tune", "tables/reg.toml", "--grid", "grid.yaml", "--run"];

#[test]
fn guarded_paths_require_a_real_root_and_cannot_escape_it() -> Result<()> {
    let d = tempfile::tempdir()?;
    let p = d.path();
    fixture(p)?;
    let missing = p.join("missing");
    let root = p.join("output");
    fs::create_dir(&root)?;
    let start = |base: Option<&Path>, name: &str| invoke(p, base, &[TRAIN, &[name]].concat());
    for base in [
        None,
        Some(missing.as_path()),
        Some(Path::new("output")),
        Some(&p.join("tables/train.csv")),
    ] {
        let error = start(base, "@run/one").unwrap_err().to_string();
        assert!(error.contains("TABRIVET_RUN_ROOT"), "{error}");
    }
    for name in [
        "@run",
        "@run/",
        "@run/../escape",
        "@run/sub/../../escape",
        "@run/C:/escape",
        "@run/bad'name",
    ] {
        let error = start(Some(&root), name).unwrap_err().to_string();
        assert!(error.contains("child path"), "{error}");
    }
    assert_eq!(fs::read_dir(&root)?.count(), 0);
    assert!(!p.join("escape").exists());
    assert!(!p.join("@run").exists());
    assert!(!missing.exists());
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(p.join("tables"), root.join("alias"))?;
        let error = start(Some(&root), "@run/alias/fit")
            .unwrap_err()
            .to_string();
        assert!(error.contains("without symlinks"), "{error}");
        assert!(!p.join("tables/fit").exists());
    }
    // An unusable root must have no effect on existing literal paths.
    start(Some(&missing), "./@run/literal")?;
    assert!(p.join("@run/literal/latest.safetensors").is_file());
    assert!(!missing.exists());
    Ok(())
}

#[test]
fn restore_the_drive_before_resuming_a_paused_fit() -> Result<()> {
    let d = tempfile::tempdir()?;
    let p = d.path();
    fixture(p)?;
    let root = p.join("external drive");
    fs::create_dir(&root)?;
    let cmd = |args: &[&str]| invoke(p, Some(&root), args);
    let full = cmd(&[TRAIN, &["full"]].concat())?;
    let name = "@run/project/fit A";
    let paused = cmd(&[TRAIN, &[name, "--max-steps", "7"]].concat())?;
    assert_eq!(paused["updates"], 7);
    let run = root.join("project/fit A");
    let checkpoint = run.join("latest.safetensors");
    assert_eq!(
        Path::new(paused["checkpoint"].as_str().unwrap()),
        checkpoint
    );
    let saved = fs::read(&checkpoint)?;
    let offline = p.join("offline");
    fs::rename(&root, &offline)?;
    let err = cmd(&["resume", name]).unwrap_err().to_string();
    assert!(
        err.contains("tabrivet resume '@run/project/fit A'") && err.contains("TABRIVET_RUN_ROOT"),
        "{err}"
    );
    assert!(!root.exists() && !p.join("@run").exists());
    fs::rename(offline, &root)?;
    assert!(fs::read(&checkpoint)? == saved);
    let resumed = cmd(&["resume", name])?;
    assert_eq!(resumed["updates"], 20);
    assert_eq!(resumed["rows_this_invocation"], 104);
    assert_eq!(resumed["best"], full["best"]);
    for file in ["latest.safetensors", "best.safetensors"] {
        same_tensors(&p.join("full").join(file), &run.join(file))?;
    }
    Ok(())
}

#[test]
fn tuning_stays_under_the_root_through_import_pause_and_resume() -> Result<()> {
    let d = tempfile::tempdir()?;
    let p = d.path();
    fixture(p)?;
    fs::write(
        p.join("grid.yaml"),
        "width: [4, 8]\nseeds: [7, 42]\nsample: {trials: 1, seed: 123}\n",
    )?;
    let root = p.join("external");
    fs::create_dir(&root)?;
    let tune = |flags: &[&str]| invoke(p, Some(&root), &[TUNE, flags].concat());
    tune(&["small"])?;
    let args = ["@run/study/search", "--trials", "2"];
    let paused = tune(&[&args[..], &["--extend-from", "small", "--max-fits", "1"]].concat())?;
    assert_eq!(paused["completed_fits"], 3);
    let run = root.join("study/search");
    assert!(run.join("search.json").is_file());
    assert!(!run.join("report.json").exists());
    let resume = [&args[..], &["--resume"]].concat();
    let offline = p.join("offline");
    fs::rename(&root, &offline)?;
    let err = tune(&resume).unwrap_err().to_string();
    assert!(err.contains("--run '@run/study/search' --resume"), "{err}");
    assert!(!root.exists());
    fs::rename(offline, &root)?;
    let report = tune(&resume)?;
    for item in report["leaderboard"].as_array().unwrap() {
        for fit in item["runs"].as_array().unwrap() {
            let path = Path::new(fit["model"].as_str().unwrap());
            assert!(path.starts_with(&run) && path.is_file());
        }
    }
    assert!(run.join("report.json").is_file() && run.join("selected.yaml").is_file());
    assert!(!p.join("@run").exists());
    Ok(())
}
