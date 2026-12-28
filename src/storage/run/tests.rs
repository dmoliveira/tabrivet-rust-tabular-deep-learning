use super::*;
#[cfg(any(unix, not(feature = "torch")))]
use crate::storage;
#[cfg(unix)]
use std::io::Write;

#[cfg(unix)]
#[test]
fn writer_scope_releases_the_lock_with_an_inherited_descriptor_open() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let run = temp.path().join("run");
    let first = lock(&run, true)?;
    // A dup and a fork inherit the same open file description.
    let inherited = first.0.try_clone()?;
    assert!(lock(&run, false).is_err());
    drop(first);
    let second = lock(&run, false)?;
    drop(inherited);
    assert!(lock(&run, false).is_err());
    drop(second);
    lock(&run, false)?;
    Ok(())
}

#[test]
fn a_lost_parent_is_never_recreated_during_a_search() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let original = temp.path().join("search");
    fs::create_dir(&original)?;
    let guard = Guard::open(temp.path().into())?;
    let error = scoped(guard, Path::new("search"), |search| {
        // Inject a directory identity mismatch even on systems that disallow
        // renaming a directory while its handle is open.
        ACTIVE.with_borrow_mut(|slot| -> Result<()> {
            slot.as_mut().unwrap().branch[0].1 = Handle::from_path(temp.path())?;
            Ok(())
        })?;
        parents(&search.join("trial-001/seed-42"))
    })
    .unwrap_err();
    assert!(format!("{error:#}").contains("run directory changed"));
    assert_eq!(fs::read_dir(original)?.count(), 0);
    assert!(!active());
    Ok(())
}

#[cfg(unix)]
#[test]
fn swapping_the_mount_or_run_during_a_write_blocks_publication() -> Result<()> {
    for swap_root in [true, false] {
        let temp = tempfile::tempdir()?;
        let mount = temp.path().join("drive");
        let run = mount.join("experiment");
        let moved = temp.path().join("original");
        fs::create_dir_all(&run)?;
        let name = "latest.safetensors";
        fs::write(run.join(name), b"committed")?;
        let guard = Guard::open(mount.clone())?;
        let error = scoped(guard, Path::new("experiment"), |dest| {
            storage::atomic(&dest.join(name), true, |file| {
                file.write_all(b"next")?;
                fs::rename(if swap_root { &mount } else { &run }, &moved)?;
                fs::create_dir_all(&run)?;
                fs::write(run.join(name), b"unrelated")?;
                Ok(())
            })
        })
        .unwrap_err();
        let reason = format!("{error:#}");
        assert!(reason.contains("cannot publish") && reason.contains(name));
        assert!(
            reason.contains(if swap_root {
                "TABRIVET_RUN_ROOT changed"
            } else {
                "run directory changed"
            }),
            "{reason}"
        );
        let old = if swap_root {
            moved.join("experiment")
        } else {
            moved
        };
        assert_eq!(fs::read(old.join(name))?, b"committed");
        assert_eq!(fs::read(run.join(name))?, b"unrelated");
        assert_eq!(fs::read_dir(run)?.count(), 1);
    }
    Ok(())
}

#[cfg(not(feature = "torch"))]
#[test]
fn failed_checkpoint_after_serialization_resumes_exactly() -> Result<()> {
    use crate::{Config, artifact, train};

    let temp = tempfile::tempdir()?;
    let dir = temp.path();
    fs::write(
        dir.join("train.csv"),
        "x,y\n1,3\n2,5\n3,7\n4,9\n5,11\n6,13\n",
    )?;
    fs::write(dir.join("valid.csv"), "x,y\n7,15\n8,17\n")?;
    let recipe = dir.join("model.yaml");
    fs::write(
        &recipe,
        "version: 1
data: {train: train.csv, validation: valid.csv}
schema: {task: regression, target: y, features: [x]}
model: {width: 4, blocks: 1}
training: {seed: 17, epochs: 4, batch_size: 2, shuffle_batches: 2, patience: 0}
",
    )?;
    let config = Config::load(&recipe)?;
    let full = train::train(&config, &dir.join("full"), None, Default::default())?;
    let next = artifact::load(&full.checkpoint)?;
    let guard = || Guard::open(dir.into());
    let run = Path::new("part");
    let paused = scoped(guard()?, run, |path| {
        let opts = train::Options {
            max_steps: Some(5),
            ..Default::default()
        };
        train::train(&config, path, None, opts)
    })?;
    assert_eq!(paused.updates, 5);
    let bytes = fs::read(&paused.checkpoint)?;
    let error = scoped(guard()?, run, |path| {
        let latest = path.join("latest.safetensors");
        storage::backup(&latest, &path.join("previous.safetensors"))?;
        artifact::save_with(
            &latest,
            &next.header,
            &next.weights,
            next.optimizer.as_ref(),
            next.best.as_deref(),
            |digest| {
                assert_eq!(digest, next.content_sha256);
                Err(io::Error::new(io::ErrorKind::NotConnected, "lost volume").into())
            },
        )
    })
    .unwrap_err();
    let reason = format!("{error:#}");
    assert!(reason.contains("latest.safetensors") && reason.contains("lost volume"));
    assert!(fs::read(&paused.checkpoint)? == bytes);
    assert!(fs::read(dir.join("part/previous.safetensors"))? == bytes);
    let end = scoped(guard()?, run, |path| {
        train::resume(path, None, Default::default())
    })?;
    assert_eq!(
        (full.updates, end.updates, end.rows_this_invocation),
        (12, 12, 14)
    );
    assert!(!end.recovered_previous);
    for file in ["latest.safetensors", "best.safetensors"] {
        assert_eq!(
            artifact::inspect(&dir.join("full").join(file))?,
            artifact::inspect(&dir.join(run).join(file))?
        );
    }
    Ok(())
}
