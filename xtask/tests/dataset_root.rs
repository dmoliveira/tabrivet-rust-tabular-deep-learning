use anyhow::Result;
use std::{fs, path::Path, process::Command};

#[test]
fn preparation_uses_an_existing_root_or_an_explicit_override() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let volume = temp.path().join("mounted data");
    let absent = temp.path().join("absent");
    fs::create_dir(&volume)?;
    let xtask = |root: &Path| {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_xtask"));
        cmd.env("TABRIVET_DATA_ROOT", root)
            // Stop before extraction, without making any network request.
            .env("ABALONE_ARCHIVE", temp.path().join("absent.zip"));
        cmd
    };
    let printed = xtask(&volume).arg("data-root").output()?;
    assert!(printed.status.success());
    assert_eq!(Path::new(String::from_utf8(printed.stdout)?.trim()), volume);
    for root in [absent.as_path(), Path::new("relative"), Path::new("")] {
        let err = xtask(root).arg("calibration-data").output()?;
        assert!(!err.status.success());
        assert!(String::from_utf8(err.stderr)?.contains("TABRIVET_DATA_ROOT"));
    }
    for (root, directory, expected) in [
        (&volume, None, volume.join("calibration")),
        (
            &volume,
            Some(Path::new("@data/one off")),
            volume.join("one off"),
        ),
        (
            &absent,
            Some(temp.path().join("override").as_path()),
            temp.path().join("override"),
        ),
    ] {
        let err = xtask(root)
            .arg("calibration-data")
            .args(directory)
            .output()?;
        assert!(!err.status.success());
        assert!(String::from_utf8(err.stderr)?.contains("absent.zip"));
        assert!(expected.is_dir());
    }
    assert!(!absent.exists());
    // An explicit output directory and a portable archive can live apart.
    fs::write(volume.join("local copy.zip"), b"bad archive")?;
    let err = xtask(&volume)
        .env("ABALONE_ARCHIVE", "@data/local copy.zip")
        .arg("calibration-data")
        .arg(temp.path().join("explicit"))
        .output()?;
    assert!(!err.status.success());
    assert!(String::from_utf8(err.stderr)?.contains("SHA-256 mismatch"));
    Ok(())
}
