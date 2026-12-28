use super::*;
use std::fs;

#[test]
fn interrupted_publication_after_rotation_keeps_the_last_boundary() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    fs::write(
        root.join("train.csv"),
        "x,y,m\n0,0,1\n1,?,0\n2,1,1\n3,0,1\n",
    )?;
    fs::write(root.join("valid.csv"), "x,y,m\n4,0,1\n5,1,1\n")?;
    let path = root.join("recipe.yaml");
    fs::write(
        &path,
        "version: 1
data: {train: train.csv, validation: valid.csv}
schema: {task: binary, target: y, features: [x]}
targets: [{name: y, mask: m}]
model: {width: 4, blocks: 1}
training: {epochs: 3, batch_size: 1, shuffle_batches: 3, patience: 0}
",
    )?;
    let recipe = Recipe::load(&path)?;
    let dir = root.join("run");
    let full = train_run(&recipe, &root.join("control"), Default::default())?;
    let part = train_run(
        &recipe,
        &dir,
        RunOptions {
            max_batches: Some(5),
            ..Default::default()
        },
    )?;
    let old = fs::read(&part.checkpoint)?;
    let previous = dir.join("previous.safetensors");
    storage::backup(&part.checkpoint, &previous)?;
    let next = fs::read(&full.checkpoint)?;
    let failure: Result<()> = storage::atomic(&part.checkpoint, true, |file| {
        file.write_all(&next[..next.len() / 2])?;
        anyhow::bail!("simulated write interruption")
    });
    assert!(failure.is_err());
    assert!(fs::read(&part.checkpoint)? == old && fs::read(&previous)? == old);
    fs::remove_file(&part.checkpoint)?;
    let end = train_run(
        &recipe,
        &dir,
        RunOptions {
            resume: true,
            ..Default::default()
        },
    )?;
    assert!(end.recovered_previous);
    assert_eq!((end.steps, end.skipped_batches), (9, 3));
    assert_eq!(end.validation, full.validation);
    let digest = |bytes: &[u8]| -> Result<String> {
        let (_, meta) = safetensors::SafeTensors::read_metadata(bytes)?;
        Ok(meta.metadata().as_ref().unwrap()["sha256"].clone())
    };
    assert_eq!(digest(&next)?, digest(&fs::read(&end.checkpoint)?)?);
    Ok(())
}
