use super::{Path, Result, Value, fixture, fs, reject, run, same_tensors};
use serde_json::json;

const GRID: &str = "seeds: [7, 42]
width: [4]
patience: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
min_delta: [1000]
sample: {trials: 1, seed: 123}
";
const TUNE: &[&str] = &["tune", "tables/reg.toml", "--grid", "budget.yaml"];

fn small(p: &Path) -> Result<Value> {
    fixture(p)?;
    fs::write(p.join("budget.yaml"), GRID)?;
    let report = run(p, &[TUNE, &["--run", "old"]].concat())?;
    assert_eq!(report["sampling"]["numbers"], json!([11]));
    Ok(report)
}

#[test]
fn grow_twice_with_interleaved_draws_keep_grid_ties_and_resume_without_source() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let p = dir.path();
    let original = small(p)?;
    let tune = |flags: &[&str]| run(p, &[TUNE, flags].concat());
    let four = ["--trials", "4", "--run", "four"];
    let source = p.join("old/trial-011/seed-7");
    let model = fs::read(source.join("best.safetensors"))?;
    let old_receipt = fs::read(source.join("result.json"))?;
    let plan = tune(&["--dry-run", "--trials", "4"])?;
    assert_eq!(plan["fits"], 8);
    assert_eq!(plan["trials"][0]["number"], 1);
    assert_eq!(plan["trials"][3]["number"], 11);
    let pause = tune(&[&four[..], &["--extend-from", "old", "--max-fits", "1"]].concat())?;
    assert_eq!(
        pause,
        json!({"status":"paused","fits":8,"completed_fits":3,"next_trial":1,"next_seed":42})
    );
    let imported = p.join("four/trial-011/seed-7");
    for name in ["report.json", "selected.yaml"] {
        assert!(!p.join("four").join(name).exists());
    }
    for name in [
        "latest.safetensors",
        "previous.safetensors",
        "metrics.jsonl",
        "tuning.json",
    ] {
        assert!(!imported.join(name).exists(), "{name}");
    }
    assert_eq!(fs::read(source.join("result.json"))?, old_receipt);
    assert_ne!(fs::read(imported.join("result.json"))?, old_receipt);
    // A hard link would couple subsequent writes in either search.
    fs::write(source.join("best.safetensors"), "changed after import")?;
    assert_eq!(fs::read(imported.join("best.safetensors"))?, model);
    fs::rename(p.join("old"), p.join("moved"))?;
    let resume = [&four[..], &["--resume"]].concat();
    let receipt = fs::read(imported.join("result.json"))?;
    fs::write(imported.join("result.json"), old_receipt)?;
    reject(p, &[TUNE, &resume].concat(), "checksum mismatch")?;
    assert!(!p.join("four/trial-001/seed-42").exists());
    fs::write(imported.join("result.json"), receipt)?;
    let finished = tune(&resume)?;
    assert_eq!(finished["sampling"]["numbers"], json!([1, 2, 5, 11]));
    assert_eq!(
        finished["leaderboard"][3]["runs"][0]["elapsed_seconds"],
        original["leaderboard"][0]["runs"][0]["elapsed_seconds"]
    );
    assert_eq!(finished["leaderboard"][3]["runs"][0]["recovery"], "reused");
    // All trials select epoch 1. A tie must prefer trial 1, not the
    // earlier-executed imported trial 11. A second expansion interleaves
    // additional numbers 4 and 8 among the four already verified settings.
    assert_eq!(finished["leaderboard"][0]["number"], 1);
    let six = tune(&["--trials", "6", "--run", "six", "--extend-from", "four"])?;
    let reference = tune(&["--trials", "6", "--run", "fresh"])?;
    assert_eq!(six["sampling"], reference["sampling"]);
    assert_eq!(
        six["selected_model"],
        six["leaderboard"][0]["runs"][0]["model"]
    );
    assert_eq!(
        fs::read(p.join("six/selected.yaml"))?,
        fs::read(p.join("fresh/selected.yaml"))?
    );
    for (i, id) in [1, 2, 4, 5, 8, 11].into_iter().enumerate() {
        let trial = &six["leaderboard"][i];
        let expected = &reference["leaderboard"][i];
        assert_eq!(trial["number"], id);
        for key in ["mean_score", "stddev", "buffers", "training"] {
            assert_eq!(trial[key], expected[key]);
        }
        for (j, seed) in [7, 42].into_iter().enumerate() {
            let fit = &trial["runs"][j];
            let twin = &expected["runs"][j];
            for key in ["seed", "metrics", "best_epoch", "completed_epochs"] {
                assert_eq!(fit[key], twin[key]);
            }
            let path = Path::new("six").join(format!("trial-{id:03}/seed-{seed}/best.safetensors"));
            assert_eq!(Path::new(fit["model"].as_str().unwrap()), path);
            same_tensors(&p.join(path), &p.join(twin["model"].as_str().unwrap()))?;
            if matches!(id, 4 | 8) {
                assert!(fit.get("recovery").is_none());
            } else {
                assert_eq!(fit["recovery"], "reused");
            }
        }
    }
    Ok(())
}

#[test]
fn reject_invalid_growth_and_bad_late_source_before_training_any_new_trial() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let p = dir.path();
    let original = small(p)?;
    let flags = ["--extend-from", "old", "--run", "new"];
    let grow = [TUNE, &flags, &["--trials", "4"]].concat();
    let invalid = |why| -> Result<()> {
        reject(p, &grow, why)?;
        assert!(!p.join("new").exists());
        Ok(())
    };
    reject(p, &[TUNE, &flags].concat(), "smaller completed sample")?;
    for opt in ["--resume", "--dry-run"] {
        reject(p, &[&grow[..], &[opt]].concat(), "cannot be used with")?;
    }
    let grid = p.join("budget.yaml");
    for changed in [
        GRID.replace("seed: 123", "seed: 2026"),
        GRID.replace("[7, 42]", "[42, 7]"),
        GRID.replace(", 12]", ", 13]"),
    ] {
        fs::write(&grid, changed)?;
        invalid("plan differs")?;
    }
    fs::write(&grid, GRID.split_once("sample:").unwrap().0)?;
    invalid("requires a sampled grid")?;
    fs::write(grid, GRID)?;
    let report = p.join("old/report.json");
    fs::rename(&report, p.join("saved"))?;
    invalid("completed source search")?;
    fs::rename(p.join("saved"), &report)?;
    let mut changed = original;
    changed["leaderboard"][0]["mean_score"] = 0.into();
    let last = p.join("old/trial-011/seed-42");
    let first = p.join("old/trial-011/seed-7");
    for (file, bytes, message) in [
        (
            report,
            serde_json::to_vec(&changed)?,
            "source leaderboard differs",
        ),
        (
            p.join("tables/val.csv"),
            b"changed".to_vec(),
            "validation data changed",
        ),
        (
            last.join("best.safetensors"),
            fs::read(first.join("best.safetensors"))?,
            "saved model differs",
        ),
        (
            last.join("config.toml"),
            fs::read(first.join("config.toml"))?,
            "saved fit differs",
        ),
        (
            last.join("result.json"),
            fs::read(first.join("result.json"))?,
            "checksum mismatch",
        ),
    ] {
        let saved = fs::read(&file)?;
        fs::write(&file, bytes)?;
        invalid(message)?;
        fs::write(file, saved)?;
    }
    for file in [p.join("old/search.lock"), last.join("run.lock")] {
        let lock = fs::File::options().read(true).write(true).open(file)?;
        lock.try_lock()?;
        invalid("already in use")?;
        lock.unlock()?;
    }
    assert_eq!(fs::read_dir(p)?.count(), 3);
    Ok(())
}

#[test]
fn growing_a_sample_never_writes_in_the_source_tree_or_replaces_an_existing_directory() -> Result<()>
{
    let dir = tempfile::tempdir()?;
    let p = dir.path();
    small(p)?;
    let no = |root, why| {
        reject(
            p,
            &[
                TUNE,
                &["--trials", "2", "--extend-from", "old", "--run", root],
            ]
            .concat(),
            why,
        )
    };
    fs::create_dir(p.join("empty"))?;
    no("empty", "new tuning directory")?;
    assert_eq!(fs::read_dir(p.join("empty"))?.count(), 0);
    no("old", "new tuning directory")?;
    no("old/missing/new", "outside the source")?;
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink("old", p.join("alias"))?;
        no("alias/missing/new", "outside the source")?;
    }
    assert!(!p.join("old/missing").exists());
    Ok(())
}
