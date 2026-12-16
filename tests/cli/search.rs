use super::{Result, fixture, fs, reject, run, same_tensors};
use serde_json::json;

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
