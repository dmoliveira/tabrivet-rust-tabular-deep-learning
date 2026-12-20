use super::*;
use std::process::Command;

#[test]
fn a_portable_recipe_can_follow_the_data_between_mounts() -> Result<()> {
    let work = tempfile::tempdir()?;
    let cwd = work.path();
    fs::create_dir(cwd.join("recipes"))?;
    let root = cwd.join("first drive");
    fs::create_dir(&root)?;
    fs::write(root.join("train set.csv"), "x,y\n1,10\n2,20\n3,30\n")?;
    fs::write(cwd.join("recipes/local.csv"), "x,y\n4,40\n5,50\n")?;
    fixture(&cwd.join("model.safetensors"))?;
    let cli = |root: &Path, args: &[&str]| -> Result<()> {
        let output = Command::new(env!("CARGO_BIN_EXE_tabrivet"))
            .current_dir(cwd)
            .env("TABRIVET_DATA_ROOT", root)
            .args(args)
            .output()?;
        anyhow::ensure!(
            output.status.success(),
            "{args:?}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        Ok(())
    };
    for recipe in ["recipes/fit.yaml", "recipes/fit.toml"] {
        cli(
            &root,
            &[
                "init",
                recipe,
                "--infer",
                "--target",
                "y",
                "--train",
                "@data/train set.csv",
                "--validation",
                "local.csv",
            ],
        )?;
        let text = fs::read_to_string(cwd.join(recipe))?;
        assert!(text.contains("@data/train set.csv") && !text.contains("first drive"));
    }
    let moved = cwd.join("new drive");
    fs::rename(&root, &moved)?;
    for recipe in ["recipes/fit.yaml", "recipes/fit.toml"] {
        cli(&moved, &["check", recipe])?;
        let err = cli(&root, &["check", recipe]).unwrap_err();
        assert!(err.to_string().contains("TABRIVET_DATA_ROOT"));
    }
    cli(
        &moved,
        &[
            "predict",
            "model.safetensors",
            "@data/train set.csv",
            "-o",
            "moved.csv",
        ],
    )?;
    cli(
        &root,
        &[
            "predict",
            "model.safetensors",
            "new drive/train set.csv",
            "-o",
            "literal.csv",
        ],
    )?;
    assert_eq!(
        fs::read(cwd.join("moved.csv"))?,
        fs::read(cwd.join("literal.csv"))?
    );
    assert!(tabrivet::config::dataset_path("@data/../local.csv").is_err());
    assert_eq!(
        tabrivet::config::dataset_path("@database/x")?,
        Path::new("@database/x")
    );
    assert!(!root.exists());
    Ok(())
}
