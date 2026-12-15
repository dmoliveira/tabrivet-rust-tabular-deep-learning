use super::*;
use crate::matrix::classifier::Classifier;
use std::fs;
use tempfile::{TempDir, tempdir};

const YAML: &str = "\
version: 1
data: {train: train.csv, validation: valid.csv}
text: text
target: label
labels: [negative, positive]
";

fn fixture() -> Result<(TempDir, Config)> {
    let dir = tempdir()?;
    let path = dir.path().join("config.yaml");
    fs::write(&path, YAML)?;
    fs::write(
        dir.path().join("train.csv"),
        "text,label,id\nbad,negative,1\ngood,positive,2\n",
    )?;
    fs::write(
        dir.path().join("valid.csv"),
        "label,text\npositive,novel\npositive,good\n",
    )?;
    Ok((dir, Config::load(&path)?))
}

#[test]
fn rejects_raw_change_even_when_text_labels_and_row_count_match() -> Result<()> {
    let (_dir, config) = fixture()?;
    let (vocab, first) = config.vocabulary()?;
    fs::write(
        &config.data.train,
        "text,label,id\nbad,negative,1\ngood,positive,3\n",
    )?;
    let error = config
        .training(&vocab, &first)
        .err()
        .context("accepted changed CSV")?;
    assert!(error.to_string().contains("changed"));
    Ok(())
}

#[test]
fn check_and_saved_model_share_training_only_columns() -> Result<()> {
    let (dir, config) = fixture()?;
    let check = config.check()?;
    assert_eq!((check.terms, check.words, check.term_bytes), (2, 2, 7));
    assert_eq!(check.parameters, 6);
    assert_eq!(check.train.class_counts, [1, 1]);
    assert_eq!(check.validation.class_counts, [0, 2]);
    assert_eq!(check.validation.empty_rows, 1);
    assert_eq!(check.validation.csr.nonzero, 1);
    assert!(
        check.best_epoch.is_none() && check.history.is_empty() && check.content_sha256.is_none()
    );

    let output = dir.path().join("classifier.safetensors");
    let report = config.train(&output)?;
    assert_eq!(report.fit_bytes, check.fit_bytes);
    assert_eq!(report.history.len(), 8);
    let best = report
        .history
        .iter()
        .min_by(|a, b| a.validation_loss.total_cmp(&b.validation_loss));
    assert_eq!(report.best_epoch, best.map(|e| e.epoch));
    let model = Classifier::load(&output, 1 << 20)?;
    assert_eq!(model.features, ["bad", "good"]);
    assert_eq!(model.labels, config.labels);
    assert_eq!(report.content_sha256, Some(model.content_sha256));
    assert!(config.train(&output).is_err());
    Ok(())
}

#[test]
fn inspect_reports_the_extractor_needed_by_retained_columns() -> Result<()> {
    let (dir, mut config) = fixture()?;
    config.features = TextFeatures::WordsAndTrigrams;
    config.hidden = 7;
    let output = dir.path().join("triples.safetensors");
    let report = config.train(&output)?;
    let info = crate::text::inspect(&output)?;
    assert_eq!(info.features, TextFeatures::WordsAndTrigrams);
    assert_eq!(
        (info.terms, info.words, info.trigrams, info.term_bytes),
        (9, 2, 7, 35)
    );
    assert_eq!(info.architecture, Architecture::Relu { hidden: 7 });
    assert_eq!(info.embedding_width, 7);
    assert_eq!(info.parameters, (9 + 1) * 7 + (7 + 1) * 2);
    assert_eq!(report.content_sha256, Some(info.content_sha256));

    // Only a shared triple survives: never infer the extractor from whole words.
    config.min_df = 2;
    fs::write(
        &config.data.train,
        "text,label\ncat,negative\ncar,positive\n",
    )?;
    let output = dir.path().join("shared.safetensors");
    config.train(&output)?;
    let info = crate::text::inspect(&output)?;
    assert_eq!((info.words, info.trigrams), (0, 1));
    assert_eq!(info.features, TextFeatures::WordsAndTrigrams);
    Ok(())
}

#[test]
fn repeated_words_and_validation_documents_do_not_raise_training_df() -> Result<()> {
    let (_dir, mut config) = fixture()?;
    config.min_df = 2;
    fs::write(
        &config.data.train,
        "text,label\nshared bad,negative\nshared good good,positive\n",
    )?;
    let report = config.check()?;
    assert_eq!(report.terms, 1);
    assert_eq!(report.train.csr.nonzero, 2);
    assert_eq!(report.validation.empty_rows, 2);
    Ok(())
}

#[test]
fn preflight_rejects_large_relu_before_allocating_weights() -> Result<()> {
    use std::fmt::Write;
    let (_dir, mut config) = fixture()?;
    config.hidden = 1024;
    let mut csv = String::from("text,label\nseed,negative\n");
    // 22,000 columns x 1,024 units x three f32 buffers exceeds 256 MiB.
    for row in 0..110 {
        for i in 0..200 {
            write!(&mut csv, "t{} ", row * 200 + i)?;
        }
        csv.push_str(",positive\n");
    }
    fs::write(&config.data.train, csv)?;
    assert!(
        config
            .check()
            .unwrap_err()
            .to_string()
            .contains("fit requires")
    );
    Ok(())
}

#[test]
fn exact_labels_coverage_and_distinct_content() -> Result<()> {
    let (_dir, config) = fixture()?;
    fs::copy(&config.data.train, &config.data.validation)?;
    assert!(
        config
            .check()
            .unwrap_err()
            .to_string()
            .contains("identical")
    );
    fs::write(&config.data.validation, "text,label\nbad, negative\n")?;
    let error = config.check().unwrap_err();
    assert!(format!("{error:#}").contains("unknown target label"));
    fs::write(&config.data.train, "text,label\nbad,negative\n")?;
    let error = config.check().unwrap_err();
    assert!(format!("{error:#}").contains("every label"));
    Ok(())
}

#[test]
fn strict_settings_and_architecture_defaults() -> Result<()> {
    let (dir, mut config) = fixture()?;
    assert_eq!(config.classifier()?.learning_rate, 0.10);
    let path = dir.path().join("config.toml");
    fs::write(
        &path,
        r#"
version = 1
text = "text"
target = "label"
labels = ["negative", "positive"]
features = "words_and_trigrams"
hidden = 32
[data]
train = "train.csv"
validation = "valid.csv"
"#,
    )?;
    let relu = Config::load(&path)?;
    assert_eq!(relu.classifier()?.learning_rate, 0.03);
    let report = relu.check()?;
    assert_eq!((report.words, report.trigrams), (2, 7));
    assert_eq!(report.parameters, 10 * 32 + 33 * 2);
    for invalid in ["negative", " positive", "", "a\nb"] {
        config.labels[1] = invalid.into();
        assert!(config.classifier().is_err());
    }
    let path = dir.path().join("config.yaml");
    for field in [
        "typo: 1",
        "epochs: 0",
        "min_df: 0",
        "learning_rate: -1",
        "active_inputs: 0",
        "hidden: 1025",
    ] {
        fs::write(&path, format!("{YAML}{field}\n"))?;
        assert!(Config::load(&path).is_err(), "{field}");
    }
    Ok(())
}
