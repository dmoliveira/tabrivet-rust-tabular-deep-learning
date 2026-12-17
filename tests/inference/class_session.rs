use super::*;
use serde_json::json;
use tabrivet::{ClassScore, ClassSession, Ensemble};

fn exact(actual: &[ClassScore], expected: &[ClassScore]) {
    assert_eq!(actual.len(), expected.len());
    for (a, b) in actual.iter().zip(expected) {
        assert_eq!(a.class, b.class);
        assert_eq!(a.probability.to_bits(), b.probability.to_bits());
    }
}

// Use the existing packed CSR path as oracle even in a LibTorch build.
pub(super) fn routes(
    mut session: ClassSession<'_>,
    rows: &[Row<'_>],
    dense: &DenseMatrix,
    sparse: &CsrMatrix,
    expected: &[Vec<ClassScore>],
) -> Result<()> {
    let bytes = session.buffer_bytes();
    for (i, &row) in rows.iter().enumerate().rev() {
        exact(session.top_classes(row)?, &expected[i]);
    }
    for route in 0..3 {
        let mut n = 0;
        let check = |i, top: &[ClassScore]| {
            assert_eq!(i, n);
            exact(top, &expected[n]);
            n += 1;
            Ok(())
        };
        match route {
            0 => session.for_each(rows, check)?,
            1 => session.for_each_transformed(dense, check)?,
            _ => session.for_each_sparse(sparse, check)?,
        }
        assert_eq!(n, rows.len());
    }
    assert_eq!(bytes, session.buffer_bytes());
    Ok(())
}

#[test]
fn mixed_ramps_hashes_and_missing_channels_reset_after_errors() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let paths = ["a", "b", "c"].map(|s| dir.path().join(s));
    let mut header = piecewise::mixed();
    header["profile"]["schema"]["task"] = json!("binary");
    for (path, scale) in paths.iter().zip([0.5, -0.25, 1.]) {
        let weights = (1..=24).map(|n| n as f32 * scale / 32.).collect();
        write_fixture(path, &header.to_string(), weights, None)?;
    }
    let rows = [
        Row::new(&[Some(3.), Some(1.), Some(4.)], &[Some("ab")]),
        Row::new(&[None, Some(3.), Some(-5.)], &[Some("foo")]),
        Row::new(&[Some(8.), None, None], &[Some("hello")]),
        Row::new(&[Some(10.), Some(3.), None], &[None]),
        Row::new(&[Some(-1.), Some(3.), Some(7.)], &[Some("foo")]),
    ];
    let mean = Ensemble::load(&paths)?;
    let model = &mean.resident_members().unwrap()[0];
    let dense = model.transform_batch(&rows)?;
    let sparse = model.transform_sparse(&rows, 512)?;
    assert!(sparse.row(4)?.is_empty());
    for k in [1, 2] {
        routes(
            model.class_session(k)?,
            &rows,
            &dense,
            &sparse,
            &model.top_classes_sparse(&sparse, k)?,
        )?;
        routes(
            mean.class_session(k)?,
            &rows,
            &dense,
            &sparse,
            &mean.top_classes_sparse(&sparse, k)?,
        )?;
    }
    for k in [0, 3, usize::MAX] {
        assert!(model.class_session(k).is_err());
        assert!(mean.class_session(k).is_err());
    }
    assert!(Ensemble::stream(&paths)?.class_session(1).is_err());
    let mut s = mean.class_session(2)?;
    let expected = mean.top_classes_sparse(&sparse, 2)?;
    let invalid = Row::new(rows[0].numeric, &[Some("bad\nkey")]);
    let mut seen = vec![];
    let err = s
        .for_each(&[rows[0], invalid, rows[2]], |i, _| {
            seen.push(i);
            Ok(())
        })
        .unwrap_err();
    assert!(err.to_string().contains("row 2"));
    assert_eq!(seen, [0]);
    let err = s
        .for_each_sparse(&sparse, |i, top| {
            exact(top, &expected[i]);
            seen.push(i);
            anyhow::ensure!(i < 1, "consumer stopped");
            Ok(())
        })
        .unwrap_err();
    assert_eq!(err.to_string(), "consumer stopped");
    assert_eq!(seen, [0, 0, 1]);
    let wrong = DenseMatrix::from_flat(1, vec![0.])?;
    assert!(s.for_each_transformed(&wrong, |_, _| panic!()).is_err());
    assert!(
        s.for_each_sparse(&wrong.to_sparse(64)?, |_, _| panic!())
            .is_err()
    );
    assert!(
        s.for_each_embedding(&model.embed_sparse(&sparse)?, |_, _| panic!())
            .is_err()
    );
    assert!(s.for_each(&[], |_, _| panic!()).is_err());
    assert!(s.for_each(&vec![rows[0]; 65_537], |_, _| panic!()).is_err());
    assert!(s.top_classes(Row::default()).is_err());
    exact(s.top_classes(rows[4])?, &expected[4]);
    Ok(())
}

#[test]
fn calibrated_head_and_raw_visitors_share_the_packed_result() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("binary");
    binary_fixture(&path)?;
    let model = Predictor::load(&path, Backend::Cpu)?;
    let cal = dir.path().join("cal.csv");
    fs::write(&cal, "x,y\n2,0\n4,1\n6,0\n")?;
    let (t, _) = model.fit_temperature(&cal, 1)?;
    assert_ne!(t.value(), 1.);
    let scaled = model.temperature_scaled(&t)?;
    let xs = [[Some(3.)], [None], [Some(6.)]];
    let rows = xs.each_ref().map(|x| Row::new(x, &[]));
    let dense = model.transform_batch(&rows)?;
    let sparse = model.transform_sparse(&rows, 512)?;
    let embeddings = model.embed_sparse(&sparse)?;
    for k in [1, 2] {
        let expected = scaled.top_classes_sparse(&sparse, k)?;
        let mut session = model.temperature_scaled(&t)?.class_session(k)?;
        let mut seen = 0;
        session.for_each_embedding(&embeddings, |i, top| {
            assert_eq!(i, seen);
            exact(top, &expected[i]);
            seen += 1;
            Ok(())
        })?;
        assert_eq!(seen, rows.len());
        let wrong = DenseMatrix::from_flat(1, vec![0.])?;
        assert!(session.for_each_embedding(&wrong, |_, _| panic!()).is_err());
        routes(session, &rows, &dense, &sparse, &expected)?;
    }
    Ok(())
}

#[test]
fn failed_second_member_does_not_leak_its_partial_sum() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let paths = ["good", "overflow"].map(|name| dir.path().join(name));
    let header = r#"{"version":1,"profile":{"schema":{"task":"binary","target":"y","features":["x"]},"model":{"width":2,"blocks":1},"columns":[{"mean":0.0,"std":1.0}],"target":{"mean":0.0,"std":1.0}},"progress":null}"#;
    for (path, scale) in paths.iter().zip([0.1, f32::MAX]) {
        write_fixture(path, header, vec![scale, 0., 0., 0.], None)?;
    }
    let mean = Ensemble::load(&paths)?;
    let ok = Row::new(&[Some(0.)], &[]);
    let bad = Row::new(&[Some(2.)], &[]);
    let mut session = mean.class_session(2)?;
    let mut delivered = 0;
    let err = session
        .for_each(&[ok, bad, ok], |_, _| {
            delivered += 1;
            Ok(())
        })
        .unwrap_err();
    assert_eq!(delivered, 1);
    assert!(err.to_string().contains("member 2"));
    let model = &mean.resident_members().unwrap()[0];
    let expected = mean.top_classes_sparse(&model.transform_sparse(&[ok], 64)?, 2)?;
    exact(session.top_classes(ok)?, &expected[0]);
    Ok(())
}

#[test]
fn wide_vocabulary_streams_csr_past_dense_limit_with_fixed_capacity() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("wide");
    let levels: std::collections::BTreeMap<_, _> =
        (0..512).map(|i| (format!("key{i:03}"), i + 2)).collect();
    let header = json!({"version":1, "profile":{
        "schema":{"task":"binary","target":"y","features":[],"categorical":["key"]},
        "model":{"width":2,"blocks":1},"columns":[],
        "vocabularies":[{"levels":levels,"width":514}],
        "target":{"mean":0.0,"std":1.0}},"progress":null});
    let mut weights = vec![0.; 514 * 2];
    weights[0] = 2.;
    weights[513] = -2.;
    write_fixture(&path, &header.to_string(), weights, None)?;
    let model = Predictor::load(&path, Backend::Cpu)?;
    let cases = [
        Row::new(&[], &[Some("key511")]),
        Row::new(&[], &[Some("unknown")]),
        Row::new(&[], &[None]),
    ];
    let expected = model.top_classes_sparse(&model.transform_sparse(&cases, 128)?, 2)?;
    assert_ne!(expected[0], expected[1]);
    assert_ne!(expected[1], expected[2]);
    let mut session = model.class_session(2)?;
    let bytes = session.buffer_bytes();
    assert!(bytes < 514 * size_of::<f32>());
    for (i, row) in cases.iter().enumerate() {
        exact(session.top_classes(*row)?, &expected[i]);
    }
    let rows: Vec<_> = cases.into_iter().cycle().take(32_768).collect();
    assert!(session.for_each(&rows, |_, _| panic!()).is_err());
    let sparse = model.transform_sparse(&rows, 1 << 20)?;
    let mut n = 0;
    session.for_each_sparse(&sparse, |i, top| {
        assert_eq!(n, i);
        exact(top, &expected[i % 3]);
        n += 1;
        Ok(())
    })?;
    assert_eq!(n, rows.len());
    assert_eq!(bytes, session.buffer_bytes());
    Ok(())
}

#[test]
fn maximum_class_count_preserves_logit_order_for_underflow_and_ties() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("many");
    let mut z = [-1001.; 256];
    z[255] = -1000.;
    z[254] = f32::MIN_POSITIVE;
    z[253] = 0.;
    ensemble::constant(&path, "multiclass", &z)?;
    let model = Ensemble::load(&[path])?;
    let row = Row::new(&[None], &[]);
    let mut session = model.class_session(256)?;
    let list = session.top_classes(row)?;
    assert_eq!(
        list.iter().map(|s| s.class).collect::<Vec<_>>(),
        [254, 253, 255]
            .into_iter()
            .chain(0..253)
            .collect::<Vec<_>>()
    );
    assert_eq!(list[0].probability, 0.5);
    assert_eq!(list[1].probability, 0.5);
    assert!(list[2..].iter().all(|s| s.probability.to_bits() == 0));
    Ok(())
}
