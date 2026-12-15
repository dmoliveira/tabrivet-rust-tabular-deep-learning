use super::*;
use crate::matrix::CsrMatrix;
use std::fs;

fn fixture(architecture: Architecture) -> Result<(Classifier, [String; 2], [String; 2])> {
    let shape = Shape {
        features: 2,
        classes: 2,
        architecture,
    };
    let weights = (0..shape.parameter_count()?)
        .map(|i| (i as f32 - 2.) / 8.)
        .collect();
    Ok((
        Classifier::from_parameters(shape, weights)?,
        ["β".into(), "a\"b".into()],
        ["yes".into(), "no".into()],
    ))
}

#[test]
fn round_trip_preserves_inference_order_and_identity() -> Result<()> {
    let x = CsrMatrix::from_sorted_rows(2, [vec![(1, 0.75)], vec![]])?;
    for architecture in [Architecture::Logistic, Architecture::Relu { hidden: 3 }] {
        let dir = tempfile::tempdir()?;
        let (model, mut features, mut labels) = fixture(architecture)?;
        let save =
            |name: &str, f: &[String], l: &[String]| model.save(&dir.path().join(name), f, l);
        let path = dir.path().join("model");
        let id = save("model", &features, &labels)?;
        let size = fs::metadata(&path)?.len() as usize;
        assert!(Classifier::load(&path, size - 1).is_err());
        let loaded = Classifier::load(&path, size)?;
        assert_eq!(loaded.content_sha256, id);
        assert_eq!(loaded.features, features);
        assert_eq!(loaded.labels, labels);
        assert_eq!(loaded.model.shape(), model.shape());
        assert_eq!(loaded.model.parameters(), model.parameters());
        assert_eq!(
            loaded.model.predict_proba(&x, 1024)?.as_flat(),
            model.predict_proba(&x, 1024)?.as_flat()
        );
        assert_eq!(save("copy", &features, &labels)?, id);
        features.reverse();
        assert_ne!(save("features", &features, &labels)?, id);
        features.reverse();
        labels.reverse();
        assert_ne!(save("labels", &features, &labels)?, id);
        assert!(save("model", &features, &labels).is_err());
        assert_eq!(Classifier::load(&path, size)?.content_sha256, id);
    }
    Ok(())
}

#[test]
fn separated_duplicates_after_a_sorted_prefix_are_rejected() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("model");
    let shape = Shape {
        features: 4,
        classes: 2,
        architecture: Architecture::Logistic,
    };
    let model = Classifier::from_parameters(shape, vec![0.; shape.parameter_count()?])?;
    let labels = ["first".into(), "second".into()];
    let mut features = ["alpha", "beta", "γ", "alpha"].map(str::to_owned);
    let error = model.save(&path, &features, &labels).unwrap_err();
    assert!(error.to_string().contains("duplicate feature"));
    features[3] = "delta".into();
    model.save(&path, &features, &labels)?;
    assert_eq!(Classifier::load(&path, MAX_FILE)?.features, features);
    Ok(())
}

#[test]
fn invalid_inputs_leave_no_file() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("model");
    let (mut model, features, labels) = fixture(Architecture::Logistic)?;
    assert!(model.save(&path, &features[..1], &labels).is_err());
    assert!(model.save(&path, &features, &labels[..1]).is_err());
    for bad in ["", " x", "x\nx", "x", &"é".repeat(129)] {
        let names = ["x".into(), bad.into()];
        assert!(model.save(&path, &names, &labels).is_err());
        assert!(model.save(&path, &features, &names).is_err());
    }
    model.weights[0] = f32::INFINITY;
    assert!(model.save(&path, &features, &labels).is_err());
    assert_eq!(fs::read_dir(dir.path())?.count(), 0);
    Ok(())
}

#[test]
fn rejects_damage_in_header_mappings_or_payload() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("model");
    let (model, features, labels) = fixture(Architecture::Logistic)?;
    model.save(&path, &features, &labels)?;
    let bytes = fs::read(&path)?;
    let label = bytes.windows(3).position(|s| s == b"yes").unwrap();
    for offset in [label, bytes.len() - 4] {
        let mut bad = bytes.clone();
        bad[offset] ^= 1;
        fs::write(&path, bad)?;
        assert!(
            Classifier::load(&path, MAX_FILE)
                .unwrap_err()
                .to_string()
                .contains("checksum")
        );
    }
    fs::write(&path, &bytes[..bytes.len() - 1])?;
    assert!(Classifier::load(&path, MAX_FILE).is_err());
    fs::write(&path, (MAX_HEADER + 1).to_le_bytes())?;
    assert!(Classifier::load(&path, MAX_FILE).is_err());
    Ok(())
}

#[test]
fn valid_checksum_does_not_bypass_validation() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("model");
    let mut h = Header {
        version: 1,
        inputs: 2,
        hidden: 0,
        classes: 2,
        features: ["a", "b"],
        labels: ["x", "y"],
    };
    let load = |header: &Header<[&str; 2]>, dtype, shape, value: f32| -> Result<_> {
        let text = serde_json::to_string(header)?;
        let raw = value.to_le_bytes().repeat(6);
        let info = HashMap::from([("sha256".into(), digest(&text, &raw)), (KEY.into(), text)]);
        let view = TensorView::new(dtype, shape, &raw)?;
        fs::write(
            &path,
            tensor::serialize([("parameters", view)], Some(info))?,
        )?;
        Classifier::load(&path, MAX_FILE)
    };
    load(&h, Dtype::F32, vec![6], 0.)?;
    assert!(load(&h, Dtype::F32, vec![6], f32::NAN).is_err());
    assert!(load(&h, Dtype::U32, vec![6], 0.).is_err());
    assert!(load(&h, Dtype::F32, vec![2, 3], 0.).is_err());
    h.hidden = usize::MAX;
    assert!(load(&h, Dtype::F32, vec![6], 0.).is_err());
    h.hidden = 0;
    h.inputs = 1;
    h.classes = 3; // same parameter count, wrong mappings
    assert!(load(&h, Dtype::F32, vec![6], 0.).is_err());
    h.inputs = 2;
    h.classes = 2;
    h.labels = ["x", "x"];
    assert!(load(&h, Dtype::F32, vec![6], 0.).is_err());
    Ok(())
}
