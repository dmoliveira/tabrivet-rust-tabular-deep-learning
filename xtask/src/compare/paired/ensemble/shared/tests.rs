use super::*;

pub(super) fn archive() -> Result<(Study, exports::Reader)> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join(RESULTS);
    ensure!(digest(&dir.join(FILE))? == AUDITED);
    let study: Study = document(dir.join(FILE))?;
    let reader = exports::Reader::open(&dir.join(TRACE), &study.trace_sha256)?;
    Ok((study, reader))
}

#[test]
fn validation_lock_binds_choices_members_and_unselected_epochs() -> Result<()> {
    let (mut study, mut reader) = archive()?;
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("selected.json");
    save(&path, &study.selection())?;
    study.check_lock(Some(tmp.path()))?;
    fs::write(path, b"{}")?;
    assert!(study.check_lock(Some(tmp.path())).is_err());

    study.cases[0].selected.insert("H_vs_I".into(), true);
    assert!(study.check_lock(None).is_err());
    study.cases[0].selected.insert("H_vs_I".into(), false);
    let heads = |s: &mut Study| s.cases[0].members.get_mut("validation").unwrap().swap(1, 2);
    heads(&mut study);
    assert!(study.check_lock(None).is_err());
    assert!(
        study.cases[0]
            .read_split(&mut reader, "validation", None)
            .is_err()
    );
    heads(&mut study);
    study.check_lock(None)?;
    study.cases[0].shared.validation_loss[0] += 0.1;
    study.cases[0].shared.check_selection(None)?;
    assert!(study.check_lock(None).is_err());
    study.cases[0].shared.selected += 1;
    assert!(study.cases[0].shared.check_selection(None).is_err());
    Ok(())
}

#[test]
fn missing_fit_peak_does_not_hide_other_modes_or_become_zero() -> Result<()> {
    let (mut study, _) = archive()?;
    let case = &mut study.cases[0];
    let good = case.costs()?;
    case.independent.fits[1].process.peak_rss_bytes = None;
    let partial = case.costs()?;
    assert_eq!(partial["H"], good["H"]);
    assert_eq!(partial["S"], good["S"]);
    assert_eq!(partial["I"]["fit_wall_ms"], good["I"]["fit_wall_ms"]);
    assert!(partial["I"]["fit_peak_bytes"].is_null());
    assert!(partial["I"]["fit_peak_mib"].is_null());
    Ok(())
}
